"""Automated tests for answer normalization, counterfactual metrics, and end-to-end pipeline."""

from __future__ import annotations

from pathlib import Path

from visubench.evaluator.normalizer import normalize_and_score
from visubench.pipeline import run_benchmark_evaluation, run_benchmark_generation
from visubench.storage.db import VisuBenchStore


def test_answer_normalizer_handles_json_fenced_and_prose() -> None:
    choices = ["North", "South", "East", "West"]

    r1 = normalize_and_score('{"answer": "North", "reasoning": "Tallest bar"}', choices, "North")
    assert r1.normalized_answer == "North"
    assert r1.parse_method == "json_exact"
    assert r1.is_correct

    r2 = normalize_and_score('```json\n{"answer": "east"}\n```', choices, "East")
    assert r2.normalized_answer == "East"
    assert r2.is_correct

    r3 = normalize_and_score("Looking at the bars, the winner is South.", choices, "South")
    assert r3.normalized_answer == "South"
    assert r3.is_correct

    r4 = normalize_and_score("I cannot tell from the chart.", choices, "West")
    assert r4.normalized_answer is None
    assert r4.parse_method == "unparseable"
    assert not r4.is_correct


def test_end_to_end_20_plus_tasks_generation_verification_and_metrics(tmp_path: Path) -> None:
    store = VisuBenchStore(db_path=tmp_path / "test_visubench.db")
    images_root = tmp_path / "images"

    summary, pairs = run_benchmark_generation(
        num_tasks=21,
        seed=42,
        name="Pytest 21-Task Suite",
        store=store,
        images_root=images_root,
    )
    assert summary.verified_tasks == 21
    assert summary.rejected_tasks == 0
    assert summary.verification_pass_rate == 1.0
    assert len(pairs) == 21

    # Verify JSONL export works
    export_file = store.export_verified_jsonl(summary.run_id, tmp_path / "verified.jsonl")
    assert export_file.exists()
    lines = export_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 21

    # Run mock multi-model evaluation
    eval_summary, outcomes = run_benchmark_evaluation(
        run_id=summary.run_id,
        model_ids=["mock-vlm-strong", "mock-vlm-prior-biased", "mock-vlm-fragile"],
        store=store,
    )
    assert len(outcomes) == 21 * 3
    assert len(eval_summary.metrics) == 3

    by_id = {m.model_id: m for m in eval_summary.metrics}
    strong = by_id["mock-vlm-strong"]
    biased = by_id["mock-vlm-prior-biased"]
    fragile = by_id["mock-vlm-fragile"]

    # Sanity check diagnostic separation between simulated model profiles
    assert strong.pairwise_consistency > biased.pairwise_consistency
    assert biased.visual_blindness_rate > strong.visual_blindness_rate
    assert strong.base_accuracy > fragile.base_accuracy

    # Consistency + Blindness + Fragile + TotalFailure buckets must partition all pairs
    for m in eval_summary.metrics:
        assert (
            m.robust_pass_count
            + m.visual_blindness_count
            + m.fragile_count
            + m.total_failure_count
            == m.total_pairs
        )
        assert len(m.by_question_type) == 3
        assert len(m.weakness_findings) >= 1

