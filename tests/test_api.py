"""Automated tests for the FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import visubench.api.main as api_main
from visubench.storage.db import VisuBenchStore


def test_fastapi_generate_evaluate_and_corrupt_demo(tmp_path: Path, monkeypatch) -> None:
    test_store = VisuBenchStore(db_path=tmp_path / "api_test.db")
    monkeypatch.setattr(api_main, "store", test_store)
    monkeypatch.setattr(api_main, "DATA_DIR", tmp_path)

    client = TestClient(api_main.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    assert len(r_models.json()["models"]) >= 3

    r_gen = client.post(
        "/api/runs/generate",
        json={"num_tasks": 6, "seed": 101, "name": "API Smoke Run"},
    )
    assert r_gen.status_code == 200
    run_id = r_gen.json()["run"]["run_id"]
    assert r_gen.json()["run"]["verified_tasks"] == 6

    r_eval = client.post(
        f"/api/runs/{run_id}/evaluate",
        json={"model_ids": ["mock-vlm-strong", "mock-vlm-prior-biased"]},
    )
    assert r_eval.status_code == 200
    assert len(r_eval.json()["run"]["metrics"]) == 2

    r_tasks = client.get(f"/api/runs/{run_id}/tasks?only_verified=true")
    assert r_tasks.status_code == 200
    assert r_tasks.json()["count"] == 6

    r_export = client.get(f"/api/runs/{run_id}/export")
    assert r_export.status_code == 200
    assert len(r_export.text.strip().splitlines()) == 6

    r_corrupt = client.post(
        "/api/verify/corrupt-demo",
        json={"corruption_mode": "wrong_label", "seed": 555},
    )
    assert r_corrupt.status_code == 200
    assert r_corrupt.json()["report"]["passed"] is False

