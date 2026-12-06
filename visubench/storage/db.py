"""SQLite repository for runs, counterfactual task pairs, eval cache, and outcomes."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from visubench.config import DB_PATH
from visubench.schemas import (
    BenchmarkRunSummary,
    CounterfactualTaskPair,
    PairEvalOutcome,
)


class VisuBenchStore:
    """Lightweight SQLite store for full pipeline reproducibility and caching."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    requested_tasks INTEGER NOT NULL,
                    generated_attempts INTEGER NOT NULL,
                    verified_tasks INTEGER NOT NULL,
                    rejected_tasks INTEGER NOT NULL,
                    verification_pass_rate REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS task_pairs (
                    task_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    question_type TEXT NOT NULL,
                    mutation_strategy TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    base_image_path TEXT NOT NULL,
                    cf_image_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS eval_outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    bucket TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    UNIQUE(run_id, task_id, model_id)
                );

                CREATE TABLE IF NOT EXISTS model_cache (
                    cache_key TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    raw_response TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def save_run(self, summary: BenchmarkRunSummary) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, name, seed, requested_tasks, generated_attempts,
                    verified_tasks, rejected_tasks, verification_pass_rate,
                    created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    name = excluded.name,
                    seed = excluded.seed,
                    requested_tasks = excluded.requested_tasks,
                    generated_attempts = excluded.generated_attempts,
                    verified_tasks = excluded.verified_tasks,
                    rejected_tasks = excluded.rejected_tasks,
                    verification_pass_rate = excluded.verification_pass_rate,
                    created_at = excluded.created_at,
                    payload_json = excluded.payload_json
                """,
                (
                    summary.run_id,
                    summary.name,
                    summary.seed,
                    summary.requested_tasks,
                    summary.generated_attempts,
                    summary.verified_tasks,
                    summary.rejected_tasks,
                    summary.verification_pass_rate,
                    summary.created_at,
                    summary.model_dump_json(),
                ),
            )

    def get_run(self, run_id: str) -> BenchmarkRunSummary | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return BenchmarkRunSummary.model_validate_json(row["payload_json"])

    def list_runs(self) -> list[BenchmarkRunSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM runs ORDER BY created_at DESC"
            ).fetchall()
        return [BenchmarkRunSummary.model_validate_json(r["payload_json"]) for r in rows]

    def save_task_pair(self, pair: CounterfactualTaskPair) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO task_pairs (
                    task_id, run_id, seed, question_type, mutation_strategy,
                    verification_status, base_image_path, cf_image_path,
                    created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pair.task_id,
                    pair.run_id,
                    pair.seed,
                    pair.question.question_type.value,
                    pair.mutation.strategy.value,
                    pair.verification.status.value,
                    pair.base_image_path,
                    pair.cf_image_path,
                    pair.created_at,
                    pair.model_dump_json(),
                ),
            )

    def get_task_pairs(
        self,
        run_id: str,
        only_verified: bool = False,
    ) -> list[CounterfactualTaskPair]:
        query = "SELECT payload_json FROM task_pairs WHERE run_id = ?"
        params: list[str] = [run_id]
        if only_verified:
            query += " AND verification_status = 'passed'"
        query += " ORDER BY task_id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [CounterfactualTaskPair.model_validate_json(r["payload_json"]) for r in rows]

    def get_task_pair(self, task_id: str) -> CounterfactualTaskPair | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM task_pairs WHERE task_id = ?", (task_id,)
            ).fetchone()
        if row is None:
            return None
        return CounterfactualTaskPair.model_validate_json(row["payload_json"])

    def save_eval_outcome(self, run_id: str, outcome: PairEvalOutcome) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO eval_outcomes (
                    run_id, task_id, model_id, bucket, payload_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    outcome.task_id,
                    outcome.model_id,
                    outcome.bucket.value,
                    outcome.model_dump_json(),
                ),
            )

    def get_eval_outcomes(
        self,
        run_id: str,
        model_id: str | None = None,
    ) -> list[PairEvalOutcome]:
        query = "SELECT payload_json FROM eval_outcomes WHERE run_id = ?"
        params: list[str] = [run_id]
        if model_id is not None:
            query += " AND model_id = ?"
            params.append(model_id)
        query += " ORDER BY task_id ASC, model_id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [PairEvalOutcome.model_validate_json(r["payload_json"]) for r in rows]

    @staticmethod
    def build_cache_key(model_id: str, image_path: Path, prompt: str) -> str:
        img_hash = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
        return hashlib.sha256(f"{model_id}|{img_hash}|{prompt}".encode("utf-8")).hexdigest()

    def get_cached_response(self, cache_key: str) -> tuple[str, float] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT raw_response, latency_ms FROM model_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return str(row["raw_response"]), float(row["latency_ms"])

    def save_cached_response(
        self,
        cache_key: str,
        model_id: str,
        raw_response: str,
        latency_ms: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_cache (
                    cache_key, model_id, raw_response, latency_ms
                ) VALUES (?, ?, ?, ?)
                """,
                (cache_key, model_id, raw_response, latency_ms),
            )

    def export_verified_jsonl(self, run_id: str, output_path: Path) -> Path:
        """Export verified counterfactual pairs and verification proofs as JSONL."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pairs = self.get_task_pairs(run_id=run_id, only_verified=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for p in pairs:
                record = {
                    "task_id": p.task_id,
                    "run_id": p.run_id,
                    "seed": p.seed,
                    "question_type": p.question.question_type.value,
                    "question_prompt": p.question.prompt,
                    "choices": p.question.choices,
                    "base_image_path": p.base_image_path,
                    "cf_image_path": p.cf_image_path,
                    "base_ground_truth": p.base_ground_truth,
                    "cf_ground_truth": p.cf_ground_truth,
                    "mutation": p.mutation.model_dump(),
                    "verification": {
                        "status": p.verification.status.value,
                        "independently_derived_base_answer": p.verification.independently_derived_base_answer,
                        "independently_derived_cf_answer": p.verification.independently_derived_cf_answer,
                        "detected_mutated_category": p.verification.detected_mutated_category,
                        "height_deltas_px": p.verification.height_deltas_px,
                        "proof_image_path": p.verification.proof_image_path,
                    },
                }
                fh.write(json.dumps(record) + "\n")
        return output_path

