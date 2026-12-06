"""FastAPI REST API exposing the VisuBench AI bar-chart factory, verifier, and evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, HTMLResponse
from pydantic import BaseModel, Field

from visubench.analytics.report import (
    generate_benchmark_report_html,
    generate_benchmark_report_markdown,
)
from visubench.config import DATA_DIR
from visubench.evaluator.adapters import (
    DEFAULT_GEMINI_MODEL,
    MockVLMAdapter,
    ModelAPIError,
    create_adapter,
    is_gemini_api_key_configured,
    list_available_adapters,
    test_gemini_connection,
)
from visubench.pipeline import (
    run_benchmark_evaluation,
    run_benchmark_generation,
    run_corrupt_task_verification_demo,
)
from visubench.schemas import EvaluationMode, QuestionType
from visubench.storage.db import VisuBenchStore

app = FastAPI(
    title="VisuBench AI API",
    version="0.2.0",
    description="Counterfactual Visual Reasoning Benchmark Platform with Independent OpenCV Verification & Gemini Integration",
)

store = VisuBenchStore()


class GenerateRunRequest(BaseModel):
    num_tasks: int = Field(default=24, ge=3, le=100)
    seed: int = Field(default=42)
    name: Optional[str] = None
    question_types: Optional[list[QuestionType]] = None


class EvaluateRunRequest(BaseModel):
    model_ids: list[str] = Field(
        default_factory=lambda: [
            "mock-vlm-strong",
            "mock-vlm-prior-biased",
            "mock-vlm-fragile",
        ]
    )
    provider: Optional[str] = None
    base_url: Optional[str] = None
    max_pairs: Optional[int] = Field(default=None, ge=1, le=100)
    use_cache: bool = True


class GeminiConnectionTestRequest(BaseModel):
    model_id: str = Field(default=DEFAULT_GEMINI_MODEL)


class CorruptDemoRequest(BaseModel):
    corruption_mode: str = Field(
        default="wrong_label",
        pattern="^(wrong_label|two_bars_mutated|visual_occlusion)$",
    )
    seed: int = 999


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "visubench-ai",
        "phase": "2-gemini-multimodal-integration",
        "gemini_api_key_configured": is_gemini_api_key_configured(),
    }


@app.get("/api/models")
def get_models() -> dict:
    return {
        "gemini_api_key_configured": is_gemini_api_key_configured(),
        "models": list_available_adapters(),
    }


@app.post("/api/models/gemini/test")
def api_test_gemini_connection(req: GeminiConnectionTestRequest) -> dict:
    result = test_gemini_connection(model_id=req.model_id)
    return result.model_dump()


@app.get("/api/runs")
def list_runs() -> dict:
    runs = store.list_runs()
    return {"runs": [r.model_dump() for r in runs]}


@app.post("/api/runs/generate")
def generate_run(req: GenerateRunRequest) -> dict:
    summary, pairs = run_benchmark_generation(
        num_tasks=req.num_tasks,
        seed=req.seed,
        name=req.name,
        question_types=req.question_types,
        store=store,
    )
    return {
        "run": summary.model_dump(),
        "task_count": len(pairs),
    }


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    summary = store.get_run(run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return summary.model_dump()


@app.get("/api/runs/{run_id}/tasks")
def get_run_tasks(run_id: str, only_verified: bool = False) -> dict:
    if store.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    pairs = store.get_task_pairs(run_id=run_id, only_verified=only_verified)
    return {"run_id": run_id, "count": len(pairs), "tasks": [p.model_dump() for p in pairs]}


@app.post("/api/runs/{run_id}/evaluate")
def evaluate_run(run_id: str, req: EvaluateRunRequest) -> dict:
    if store.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    adapters = [
        create_adapter(
            model_id=mid,
            provider="mock" if mid in MockVLMAdapter.PROFILES else req.provider,
            base_url=req.base_url,
        )
        for mid in req.model_ids
    ]
    try:
        summary, outcomes = run_benchmark_evaluation(
            run_id=run_id,
            adapters=adapters,
            store=store,
            use_cache=req.use_cache,
            max_pairs=req.max_pairs,
        )
    except ModelAPIError as exc:
        status_code = exc.status_code if exc.status_code in (400, 401, 403, 404, 429) else 502
        raise HTTPException(
            status_code=status_code,
            detail={"error_type": exc.error_type, "message": str(exc)},
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "run": summary.model_dump(),
        "evaluated_pairs": len(outcomes),
    }


@app.get("/api/runs/{run_id}/outcomes")
def get_run_outcomes(run_id: str, model_id: Optional[str] = None) -> dict:
    if store.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    outcomes = store.get_eval_outcomes(run_id=run_id, model_id=model_id)
    return {
        "run_id": run_id,
        "count": len(outcomes),
        "outcomes": [o.model_dump() for o in outcomes],
    }


@app.get("/api/runs/{run_id}/export")
def export_run_jsonl(run_id: str):
    if store.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    export_path = DATA_DIR / "exports" / f"{run_id}_verified.jsonl"
    store.export_verified_jsonl(run_id=run_id, output_path=export_path)
    return FileResponse(
        path=str(export_path),
        media_type="application/x-ndjson",
        filename=export_path.name,
    )


@app.get("/api/runs/{run_id}/report")
def export_run_report(
    run_id: str,
    mode: EvaluationMode = Query(default=EvaluationMode.REAL),
    format: str = Query(default="markdown", pattern="^(markdown|html)$"),
    model_id: Optional[str] = None,
):
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    pairs = store.get_task_pairs(run_id=run_id, only_verified=True)
    outcomes = store.get_eval_outcomes(run_id=run_id)
    try:
        if format == "html":
            content = generate_benchmark_report_html(
                run=run,
                pairs=pairs,
                outcomes=outcomes,
                evaluation_mode=mode,
                model_id=model_id,
            )
            return HTMLResponse(
                content=content,
                headers={
                    "Content-Disposition": f'attachment; filename="{run_id}_{mode.value}_report.html"'
                },
            )
        content = generate_benchmark_report_markdown(
            run=run,
            pairs=pairs,
            outcomes=outcomes,
            evaluation_mode=mode,
            model_id=model_id,
        )
        return PlainTextResponse(
            content=content,
            media_type="text/markdown",
            headers={
                "Content-Disposition": f'attachment; filename="{run_id}_{mode.value}_report.md"'
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/verify/corrupt-demo")
def corrupt_demo(req: CorruptDemoRequest) -> dict:
    return run_corrupt_task_verification_demo(
        seed=req.seed,
        corruption_mode=req.corruption_mode,
    )

