"""Comprehensive UI QA tests for the redesigned 6-section Simple/Expert Streamlit Workbench."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")

ALL_PAGES = [
    "Overview",
    "Run Evaluation",
    "Visual Verification",
    "AI Performance",
    "Discover AI Weaknesses",
    "About VisuBench",
]


def test_all_six_sections_render_in_simple_and_expert_modes(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception

    # Default should be Simple Mode + Overview with hero headline
    mode_radio = [r for r in at.radio if r.label == "Experience Mode"][0]
    assert mode_radio.value == "Simple Mode"
    assert any("Does AI really understand what it sees?" in m.value for m in at.markdown)

    # Walk all 6 pages in Simple Mode, then Expert Mode
    for mode in ("Simple Mode", "Expert Mode"):
        mode_radio = [r for r in at.radio if r.label == "Experience Mode"][0]
        mode_radio.set_value(mode).run()
        assert not at.exception

        for page in ALL_PAGES:
            nav = [r for r in at.radio if r.label == "Navigation"][0]
            nav.set_value(page).run()
            assert not at.exception, f"Exception on {page} in {mode}: {at.exception}"


def test_visual_verification_three_images_and_all_three_corruption_scenarios(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    nav = [r for r in at.radio if r.label == "Navigation"][0]
    nav.set_value("Visual Verification").run()
    assert not at.exception

    # Confirm the plain-English explanation and 3-image headers appear
    md_blob = "\n".join(m.value for m in at.markdown)
    assert "independently examines the rendered images" in md_blob
    assert "1. Original Image" in md_blob
    assert "2. Modified Image" in md_blob
    assert "3. Highlighted Visual Differences" in md_blob

    # Trigger all 3 corruption scenarios and verify clean REJECT on each
    for scenario in ("wrong_label", "two_bars_mutated", "visual_occlusion"):
        flaw_radio = [r for r in at.radio if "Select a flaw to inject" in r.label][0]
        flaw_radio.set_value(scenario).run()
        assert not at.exception

        btn = [b for b in at.button if b.label == "Inject Flaw & Test Verifier"][0]
        btn.click().run()
        assert not at.exception, f"Corruption '{scenario}' raised exception: {at.exception}"
        assert any("Caught & Rejected:" in e.value for e in at.error), f"Missing rejection for {scenario}"


def test_ai_performance_plain_labels_real_only_default_and_weakness_page(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    # Select the 24-pair benchmark suite (seed=42) via sidebar Challenge Suite dropdown
    suite_sb = [sb for sb in at.selectbox if sb.label == "Challenge Suite"][0]
    seed42_opt = [o for o in suite_sb.options if "seed=42" in o or "run_42_" in o][0]
    suite_sb.select(seed42_opt).run()
    assert not at.exception

    # Check AI Performance human-friendly labels & Real AI Only default
    nav = [r for r in at.radio if r.label == "Navigation"][0]
    nav.set_value("AI Performance").run()
    assert not at.exception

    md_blob = "\n".join(m.value for m in at.markdown)
    for label in [
        "Original Image Understanding",
        "Changed Image Understanding",
        "Both Images Correct",
        "Missed Visual Changes",
    ]:
        assert label in md_blob, f"Missing friendly label '{label}'"

    src_radio = [r for r in at.radio if r.label == "Evaluation Source Filter"][0]
    assert src_radio.value == "Real AI Models Only"
    lb_df = at.dataframe[0].value
    assert list(lb_df["Model"]) == ["gemini-3.5-flash-lite"]
    assert int(lb_df["Pairs"].iloc[0]) == 24

    # Check Discover AI Weaknesses for both real model (0 failures) and mock-vlm-prior-biased (failures)
    nav = [r for r in at.radio if r.label == "Navigation"][0]
    nav.set_value("Discover AI Weaknesses").run()
    assert not at.exception
    assert any("No visual failures recorded" in s.value for s in at.success)

    model_sb = [sb for sb in at.selectbox if sb.label == "Select Model to Inspect"][0]
    biased_opt = [o for o in model_sb.options if "mock-vlm-prior-biased" in o][0]
    model_sb.select(biased_opt).run()
    assert not at.exception
    assert any("Visual Evidence of Model Failures" in m.value for m in at.markdown)

