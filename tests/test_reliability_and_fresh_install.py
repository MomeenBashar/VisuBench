"""Automated tests for fresh-install behavior, input validation, cache safety, and secrets."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

import app.streamlit_app as st_app_mod
from visubench.config import get_secret
from visubench.evaluator.adapters import GeminiAdapter, is_gemini_api_key_configured
from visubench.evaluator.runner import evaluate_pair_for_model
from visubench.pipeline import run_benchmark_evaluation, run_benchmark_generation
from visubench.schemas import BenchmarkRunSummary, QuestionType
from visubench.storage.db import VisuBenchStore


def test_input_validation_guards(tmp_path: Path) -> None:
    store = VisuBenchStore(db_path=tmp_path / "val.db")
    with pytest.raises(ValueError, match="num_tasks"):
        run_benchmark_generation(num_tasks=0, store=store, images_root=tmp_path / "img")

    with pytest.raises(ValueError, match="max_pairs"):
        run_benchmark_evaluation(run_id="nonexistent", max_pairs=0, store=store)


def test_duplicate_suite_names_do_not_collide() -> None:
    r1 = BenchmarkRunSummary(
        run_id="run_42_aaaaaa",
        name="Duplicate Suite",
        seed=42,
        requested_tasks=12,
        generated_attempts=12,
        verified_tasks=12,
        rejected_tasks=0,
        verification_pass_rate=1.0,
        created_at="2026-12-06T10:00:00+00:00",
    )
    r2 = r1.model_copy(update={"run_id": "run_42_bbbbbb"})
    opts = st_app_mod._build_unique_run_options([r1, r2], is_expert=False)
    assert len(opts) == 2
    assert set(opts.values()) == {"run_42_aaaaaa", "run_42_bbbbbb"}


def test_malformed_unparseable_response_is_not_cached(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFakeCacheSafetyKey123456")
    store = VisuBenchStore(db_path=tmp_path / "cache_guard.db")
    run, pairs = run_benchmark_generation(
        num_tasks=1,
        seed=15,
        store=store,
        images_root=tmp_path / "images",
    )
    pair = pairs[0]
    call_count = {"n": 0}

    def _malformed_then_valid(*, model, contents, config=None):
        call_count["n"] += 1
        if call_count["n"] <= 2:
            return SimpleNamespace(text="Sorry, I cannot read this chart right now.")
        img_bytes = contents[0].inline_data.data
        ans = (
            pair.base_ground_truth
            if img_bytes == Path(pair.base_image_path).read_bytes()
            else pair.cf_ground_truth
        )
        return SimpleNamespace(text=f'{{"answer": "{ans}", "reasoning": "Clear bar height."}}')

    adapter = GeminiAdapter(model_id="gemini-3.5-flash-lite")
    monkeypatch.setattr(
        adapter,
        "_build_client",
        lambda: SimpleNamespace(models=SimpleNamespace(generate_content=_malformed_then_valid)),
    )

    # First run returns malformed responses -> must NOT poison SQLite cache
    out_bad = evaluate_pair_for_model(adapter, pair, store=store, use_cache=True)
    assert out_bad.base_prediction.parse_method == "unparseable"
    assert not out_bad.base_prediction.is_correct

    # Second run must call SDK again (not replay malformed cached response) and succeed
    out_good = evaluate_pair_for_model(adapter, pair, store=store, use_cache=True)
    assert call_count["n"] == 4
    assert out_good.base_prediction.is_correct
    assert out_good.cf_prediction.is_correct
    assert not out_good.base_prediction.from_cache

    # Third run MUST hit SQLite cache cleanly now that valid answers were stored
    out_cached = evaluate_pair_for_model(adapter, pair, store=store, use_cache=True)
    assert call_count["n"] == 4
    assert out_cached.base_prediction.from_cache
    assert out_cached.cf_prediction.from_cache


def test_streamlit_secrets_fallback_without_env_var(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fake_st = SimpleNamespace(secrets={"GEMINI_API_KEY": "AIzaSyFakeStreamlitCloudSecret123"})
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)

    assert get_secret("GEMINI_API_KEY") == "AIzaSyFakeStreamlitCloudSecret123"
    assert is_gemini_api_key_configured() is True


def test_category_filtered_evaluation_only_scores_selected_type(tmp_path: Path) -> None:
    store = VisuBenchStore(db_path=tmp_path / "catfilter.db")
    run, _ = run_benchmark_generation(
        num_tasks=6,
        seed=21,
        store=store,
        images_root=tmp_path / "images",
    )
    summary, evaluated = run_benchmark_evaluation(
        run_id=run.run_id,
        model_ids=["mock-vlm-strong"],
        store=store,
        question_types=[QuestionType.MAXIMUM],
    )
    assert len(evaluated) == 2
    assert all(o.question_type == QuestionType.MAXIMUM for o in evaluated)
    assert summary.metrics[0].total_pairs == 2


def test_fresh_install_empty_database_all_pages_and_starter_suite(
    monkeypatch, tmp_path: Path
) -> None:
    """Verify a fresh Streamlit Cloud install with zero DB files renders cleanly across all 6 pages."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fresh_db = tmp_path / "fresh_visubench.db"
    fresh_store = VisuBenchStore(db_path=fresh_db)

    # Patch VisuBenchStore default path via visubench.storage.db.DB_PATH and clear cache_resource
    import visubench.config as cfg_mod
    import visubench.storage.db as db_mod
    import visubench.pipeline as pipe_mod

    monkeypatch.setattr(cfg_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cfg_mod, "DB_PATH", fresh_db)
    monkeypatch.setattr(cfg_mod, "IMAGES_DIR", tmp_path / "images")
    monkeypatch.setattr(db_mod, "DB_PATH", fresh_db)
    monkeypatch.setattr(pipe_mod, "IMAGES_DIR", tmp_path / "images")

    import streamlit as st

    st.cache_resource.clear()
    try:
        app_path = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run()
        assert not at.exception, f"Fresh install Overview crashed: {at.exception}"
        assert any("Fresh Workspace Detected" in m.value for m in at.markdown)

        # All 6 pages must render cleanly on an empty database
        for page in (
            "Overview",
            "Run Evaluation",
            "Visual Verification",
            "AI Performance",
            "Discover AI Weaknesses",
            "About VisuBench",
        ):
            nav = [r for r in at.radio if r.label == "Navigation"][0]
            nav.set_value(page).run()
            assert not at.exception, f"Fresh install crashed on '{page}': {at.exception}"

        # Return to Overview and click "Create 12-Pair Starter Suite"
        nav = [r for r in at.radio if r.label == "Navigation"][0]
        nav.set_value("Overview").run()
        starter_btn = [b for b in at.button if b.label == "Create 12-Pair Starter Suite"][0]
        starter_btn.click().run()
        assert not at.exception, f"Starter suite creation failed: {at.exception}"

        runs = fresh_store.list_runs()
        assert len(runs) == 1
        assert runs[0].verified_tasks == 12
    finally:
        st.cache_resource.clear()

