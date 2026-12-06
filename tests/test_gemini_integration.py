"""Automated tests for Phase 2 Gemini integration (official Google GenAI SDK)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import visubench.api.main as api_main
from visubench.evaluator.adapters import (
    DEFAULT_GEMINI_MODEL,
    GeminiAdapter,
    ModelAPIError,
    is_gemini_api_key_configured,
    sanitize_error_message,
    test_gemini_connection as check_gemini_connection,
)
from visubench.pipeline import run_benchmark_evaluation, run_benchmark_generation
from visubench.schemas import EvaluationMode
from visubench.storage.db import VisuBenchStore


class _FakeGenAIModels:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict] = []

    def generate_content(self, *, model: str, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._handler(model, contents, config, len(self.calls))


class _FakeGenAIClient:
    def __init__(self, api_key: str, handler) -> None:
        self.api_key = api_key
        self.models = _FakeGenAIModels(handler)


def test_error_sanitizer_redacts_api_keys() -> None:
    leaked = (
        "Error calling https://example.com?key=AIzaSySecretKey1234567890 "
        "with token AIzaSyAnotherFakeKey99999 and AQ.Ab8RN6FakeVertexExpressKey12345"
    )
    cleaned = sanitize_error_message(leaked)
    assert "AIzaSy" not in cleaned
    assert "AQ.Ab8RN6" not in cleaned
    assert "SecretKey" not in cleaned
    assert "[REDACTED]" in cleaned


def test_missing_gemini_api_key_handled_gracefully(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert not is_gemini_api_key_configured()

    res = check_gemini_connection(DEFAULT_GEMINI_MODEL)
    assert res.ok is False
    assert res.error_type == "missing_credentials"
    assert "GEMINI_API_KEY" in res.message

    # FastAPI connection test endpoint also succeeds cleanly with ok=False
    client = TestClient(api_main.app)
    resp = client.post("/api/models/gemini/test", json={"model_id": DEFAULT_GEMINI_MODEL})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False
    assert body["error_type"] == "missing_credentials"


def test_gemini_connection_test_success_via_sdk(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTestDummyKeyForUnitTest12345")
    assert is_gemini_api_key_configured()

    fake_client = _FakeGenAIClient(
        api_key="AIzaSyTestDummyKeyForUnitTest12345",
        handler=lambda model, contents, config, n: SimpleNamespace(text='{"status": "ok"}'),
    )
    adapter = GeminiAdapter(model_id="gemini-2.5-flash")
    monkeypatch.setattr(adapter, "_build_client", lambda: fake_client)

    res = adapter.test_connection()
    assert res.ok is True
    assert res.provider == "gemini"
    assert res.model_id == "gemini-2.5-flash"
    assert "AIzaSy" not in res.message
    assert len(fake_client.models.calls) == 1


def test_gemini_multimodal_small_batch_then_full_batch_with_cache_and_mode_separation(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTestDummyKeyForUnitTest99999")
    store = VisuBenchStore(db_path=tmp_path / "phase2.db")
    summary, pairs = run_benchmark_generation(
        num_tasks=6,
        seed=88,
        name="Phase 2 Gemini Test Suite",
        store=store,
        images_root=tmp_path / "images",
    )
    assert summary.verified_tasks == 6

    # Map image bytes -> verified ground truth so fake Gemini returns realistic JSON answers
    gt_by_bytes: dict[bytes, str] = {}
    for p in pairs:
        gt_by_bytes[Path(p.base_image_path).read_bytes()] = p.verification.independently_derived_base_answer or p.base_ground_truth
        gt_by_bytes[Path(p.cf_image_path).read_bytes()] = p.verification.independently_derived_cf_answer or p.cf_ground_truth

    def _handler(model, contents, config, call_num):
        # Verify official multimodal payload: [Part(inline_data PNG bytes), prompt text]
        assert isinstance(contents, list) and len(contents) == 2
        img_part, prompt_text = contents
        assert isinstance(prompt_text, str) and "Valid answers:" in prompt_text
        inline = img_part.inline_data
        assert inline is not None and inline.mime_type == "image/png"
        ans = gt_by_bytes[inline.data]
        return SimpleNamespace(text=f'{{"answer": "{ans}", "reasoning": "Visually compared bar heights."}}')

    fake_client = _FakeGenAIClient(api_key="dummy", handler=_handler)
    adapter = GeminiAdapter(model_id="gemini-2.5-flash")
    monkeypatch.setattr(adapter, "_build_client", lambda: fake_client)

    # 1) Small smoke batch: 3 pairs (6 images)
    s_small, outcomes_small = run_benchmark_evaluation(
        run_id=summary.run_id,
        adapters=[adapter],
        store=store,
        use_cache=True,
        max_pairs=3,
    )
    assert len(outcomes_small) == 3
    assert len(fake_client.models.calls) == 6  # 3 base + 3 cf
    m_small = s_small.metrics[0]
    assert m_small.model_id == "gemini-2.5-flash"
    assert m_small.evaluation_mode == EvaluationMode.REAL
    assert m_small.total_pairs == 3
    assert m_small.pairwise_consistency == 1.0
    assert m_small.cache_hits == 0

    # 2) Full batch: all 6 pairs -> first 3 pairs (6 images) MUST hit SQLite cache!
    s_full, outcomes_full = run_benchmark_evaluation(
        run_id=summary.run_id,
        adapters=[adapter],
        store=store,
        use_cache=True,
        max_pairs=None,
    )
    assert len(outcomes_full) == 6
    assert len(fake_client.models.calls) == 12  # Only 6 new image calls for pairs 4..6!
    m_full = s_full.metrics[0]
    assert m_full.total_pairs == 6
    assert m_full.cache_hits == 6
    assert m_full.evaluation_mode == EvaluationMode.REAL
    assert m_full.evaluated_at

    # 3) Also run a MOCK model on the same run and confirm strict REAL vs MOCK distinction
    s_both, _ = run_benchmark_evaluation(
        run_id=summary.run_id,
        model_ids=["mock-vlm-strong"],
        store=store,
    )
    modes = {m.model_id: m.evaluation_mode for m in s_both.metrics}
    assert modes["gemini-2.5-flash"] == EvaluationMode.REAL
    assert modes["mock-vlm-strong"] == EvaluationMode.MOCK


def test_gemini_rate_limit_retries_and_graceful_error(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFakeRateLimitKey123456789")
    store = VisuBenchStore(db_path=tmp_path / "ratelimit.db")
    summary, _ = run_benchmark_generation(
        num_tasks=3,
        seed=91,
        store=store,
        images_root=tmp_path / "images",
    )

    def _raise_429(model, contents, config, call_num):
        raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded for AIzaSyFakeRateLimitKey123456789")

    fake_client = _FakeGenAIClient(api_key="dummy", handler=_raise_429)
    adapter = GeminiAdapter(
        model_id="gemini-2.5-flash",
        max_rate_limit_retries=1,
        retry_base_delay_s=0.01,
    )
    monkeypatch.setattr(adapter, "_build_client", lambda: fake_client)

    try:
        run_benchmark_evaluation(
            run_id=summary.run_id,
            adapters=[adapter],
            store=store,
            use_cache=False,
            max_pairs=1,
        )
        assert False, "Expected ModelAPIError on 429 rate limit"
    except ModelAPIError as err:
        assert err.error_type == "rate_limit"
        assert err.status_code == 429
        assert "AIzaSy" not in str(err)
        assert len(fake_client.models.calls) == 2  # 1 initial + 1 retry


def test_streamlit_phase2_ui_renders_cleanly_with_gemini_controls(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception, f"Streamlit Overview exception: {at.exception}"

    # Navigate to Run Evaluation page and verify Gemini + Mock controls
    nav = [r for r in at.radio if r.label == "Navigation"][0]
    nav.set_value("Run Evaluation").run()
    assert not at.exception

    btn_labels = [b.label for b in at.button]
    assert "Test Gemini Connection" in btn_labels
    assert "Run Real Gemini Evaluation" in btn_labels
    assert "Run Mock Evaluation" in btn_labels

    radio_labels = [r.label for r in at.radio]
    assert any("Evaluation Batch Size" in lbl for lbl in radio_labels)

    # Trigger "Test Gemini Connection" button without key -> clean graceful error, no crash
    test_btn = [b for b in at.button if b.label == "Test Gemini Connection"][0]
    test_btn.click().run()
    assert not at.exception

    # Navigate to AI Performance and verify REAL vs SIMULATED source filter exists
    nav = [r for r in at.radio if r.label == "Navigation"][0]
    nav.set_value("AI Performance").run()
    assert not at.exception
    perf_radios = [r.label for r in at.radio]
    assert any("Evaluation Source Filter" in lbl for lbl in perf_radios)

