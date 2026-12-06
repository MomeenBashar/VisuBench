"""Automated tests for failure diagnostics, exportable reports, and REAL/MOCK report isolation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

import visubench.api.main as api_main
from visubench.analytics.diagnostics import (
    build_failure_evidence,
    build_hardest_pass_evidence,
)
from visubench.analytics.report import (
    generate_benchmark_report_html,
    generate_benchmark_report_markdown,
)
from visubench.evaluator.adapters import GeminiAdapter
from visubench.pipeline import (
    run_benchmark_evaluation,
    run_benchmark_generation,
    run_corrupt_task_verification_demo,
)
from visubench.schemas import EvaluationMode
from visubench.storage.db import VisuBenchStore


class _FakeModels:
    def __init__(self, fn) -> None:
        self._fn = fn

    def generate_content(self, *, model: str, contents, config=None):
        return self._fn(contents)


def test_real_vs_mock_report_separation_and_failure_evidence(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTestReportDummyKey123456")
    store = VisuBenchStore(db_path=tmp_path / "report_test.db")
    monkeypatch.setattr(api_main, "store", store)
    monkeypatch.setattr(api_main, "DATA_DIR", tmp_path)

    run, pairs = run_benchmark_generation(
        num_tasks=6,
        seed=51,
        name="Report QA Suite",
        store=store,
        images_root=tmp_path / "images",
    )

    # Simulate a REAL model with 1 intentional visual-blindness failure on pair 1
    first_pair = pairs[0]
    first_cf_bytes = Path(first_pair.cf_image_path).read_bytes()
    gt_by_bytes: dict[bytes, str] = {}
    for p in pairs:
        gt_by_bytes[Path(p.base_image_path).read_bytes()] = p.base_ground_truth
        gt_by_bytes[Path(p.cf_image_path).read_bytes()] = p.cf_ground_truth

    def _fake_infer(contents):
        img_bytes = contents[0].inline_data.data
        if img_bytes == first_cf_bytes:
            # Repeat Base GT on CF -> Visual Blindness failure
            ans = first_pair.base_ground_truth
            return SimpleNamespace(text=f'{{"answer": "{ans}", "reasoning": "Stuck on base bar."}}')
        ans = gt_by_bytes[img_bytes]
        return SimpleNamespace(text=f'{{"answer": "{ans}", "reasoning": "Tallest/shortest visual match."}}')

    adapter = GeminiAdapter(model_id="gemini-3.5-flash-lite")
    monkeypatch.setattr(adapter, "_build_client", lambda: SimpleNamespace(models=_FakeModels(_fake_infer)))

    # Evaluate REAL model AND MOCK model in the same run
    run, _ = run_benchmark_evaluation(run_id=run.run_id, adapters=[adapter], store=store)
    run, _ = run_benchmark_evaluation(
        run_id=run.run_id,
        model_ids=["mock-vlm-prior-biased"],
        store=store,
    )
    outcomes = store.get_eval_outcomes(run.run_id)

    # Failure evidence check
    failures = build_failure_evidence(outcomes=outcomes, pairs=pairs, model_id="gemini-3.5-flash-lite")
    assert len(failures) == 1
    assert failures[0].task_id == first_pair.task_id
    assert failures[0].bucket == "visual_blindness"
    assert "Visual Blindness" in failures[0].diagnosis

    hardest_passes = build_hardest_pass_evidence(
        outcomes=outcomes, pairs=pairs, model_id="gemini-3.5-flash-lite", limit=2
    )
    assert len(hardest_passes) == 2

    # REAL Markdown report MUST contain Gemini & ALL required sections, and ZERO mock models!
    md_real = generate_benchmark_report_markdown(
        run=run, pairs=pairs, outcomes=outcomes, evaluation_mode=EvaluationMode.REAL
    )
    for required_heading in [
        "Evaluation Configuration",
        "Base Acc",
        "CF Acc",
        "Pairwise Consistency",
        "Visual Blindness",
        "Performance by Question Type",
        "Perturbation Vulnerability",
        "Individual Failure Examples",
    ]:
        assert required_heading in md_real, f"Missing section: {required_heading}"
    assert "gemini-3.5-flash-lite" in md_real
    assert "mock-vlm-prior-biased" not in md_real

    # REAL HTML report embeds OpenCV proof PNG as base64 data URI and excludes mock models
    html_real = generate_benchmark_report_html(
        run=run, pairs=pairs, outcomes=outcomes, evaluation_mode=EvaluationMode.REAL
    )
    assert "data:image/png;base64," in html_real
    assert "gemini-3.5-flash-lite" in html_real
    assert "mock-vlm-prior-biased" not in html_real

    # MOCK report excludes REAL model
    md_mock = generate_benchmark_report_markdown(
        run=run, pairs=pairs, outcomes=outcomes, evaluation_mode=EvaluationMode.MOCK
    )
    assert "mock-vlm-prior-biased" in md_mock
    assert "gemini-3.5-flash-lite" not in md_mock

    # FastAPI report endpoints
    client = TestClient(api_main.app)
    r_md = client.get(f"/api/runs/{run.run_id}/report?mode=real&format=markdown")
    assert r_md.status_code == 200
    assert "gemini-3.5-flash-lite" in r_md.text
    assert "mock-vlm-prior-biased" not in r_md.text

    r_html = client.get(f"/api/runs/{run.run_id}/report?mode=real&format=html")
    assert r_html.status_code == 200
    assert "data:image/png;base64," in r_html.text

    # Dataset JSONL export + all 3 corruption scenarios
    r_exp = client.get(f"/api/runs/{run.run_id}/export")
    assert r_exp.status_code == 200
    assert len(r_exp.text.strip().splitlines()) == 6

    for mode in ("wrong_label", "two_bars_mutated", "visual_occlusion"):
        res = run_corrupt_task_verification_demo(seed=777, corruption_mode=mode, images_root=tmp_path / "images")
        assert res["report"]["passed"] is False

