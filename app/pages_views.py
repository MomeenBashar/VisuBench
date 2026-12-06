"""Six clean, responsive, restrained page views for the VisuBench AI platform."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from app.ui_theme import pill_html, render_empty_state, render_page_header, render_stat_card
from visubench.analytics.diagnostics import (
    DiagnosticCaseEvidence,
    build_failure_evidence,
    build_hardest_pass_evidence,
)
from visubench.analytics.report import (
    generate_benchmark_report_html,
    generate_benchmark_report_markdown,
)
from visubench.evaluator.adapters import (
    SUPPORTED_GEMINI_MODELS,
    GeminiAdapter,
    ModelAPIError,
    create_adapter,
    is_gemini_api_key_configured,
    test_gemini_connection,
)
from visubench.pipeline import (
    run_benchmark_evaluation,
    run_benchmark_generation,
    run_corrupt_task_verification_demo,
)
from visubench.schemas import (
    BenchmarkRunSummary,
    CounterfactualTaskPair,
    EvaluationMode,
    ModelMetricsSummary,
    PairEvalOutcome,
    QuestionType,
)
from visubench.storage.db import VisuBenchStore

FRIENDLY_QTYPE: dict[str, str] = {
    "maximum": "Highest Value",
    "minimum": "Lowest Value",
    "comparison": "Direct Comparison",
}

FRIENDLY_QTYPE_INV: dict[str, QuestionType] = {
    "Highest Value": QuestionType.MAXIMUM,
    "Lowest Value": QuestionType.MINIMUM,
    "Direct Comparison": QuestionType.COMPARISON,
}

_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9._:/-]{3,80}$")


def _format_utc(ts: str) -> str:
    if not ts:
        return "—"
    return ts.replace("T", " ")[:16] + " UTC"


def _mode_badge_text(mode: EvaluationMode) -> str:
    return "Real API" if mode == EvaluationMode.REAL else "Simulated (Mock)"


def _plain_english_failure(ev: DiagnosticCaseEvidence) -> str:
    if ev.bucket == "visual_blindness":
        if ev.base_correct:
            return (
                f"The model answered the original image correctly ({ev.base_pred}), but when "
                f"'{ev.mutated_category}' changed height and shifted the true answer to {ev.cf_gt}, "
                f"it repeated its old answer ({ev.cf_pred}) instead of noticing the visual change."
            )
        return (
            f"The model misread the original image (answered {ev.base_pred} instead of {ev.base_gt}) "
            f"and repeated the exact same answer ({ev.cf_pred}) after '{ev.mutated_category}' changed."
        )
    if ev.bucket == "fragile":
        if ev.base_correct:
            return (
                f"The model answered the original image accurately ({ev.base_pred}) and changed its answer, "
                f"but selected {ev.cf_pred} instead of the true answer {ev.cf_gt} on the modified image."
            )
        return (
            f"The model misread the original image (answered {ev.base_pred} instead of {ev.base_gt}), "
            f"even though it answered the modified image correctly ({ev.cf_pred})."
        )
    if ev.bucket == "total_failure":
        return (
            f"The model answered both images incorrectly: {ev.base_pred} (expected {ev.base_gt}) on the "
            f"original image and {ev.cf_pred} (expected {ev.cf_gt}) on the modified image."
        )
    return (
        f"The model answered the original image correctly ({ev.base_pred}) and cleanly updated its answer "
        f"to {ev.cf_pred} after '{ev.mutated_category}' changed height."
    )


def _navigate_to(page_name: str) -> None:
    st.session_state["_pending_nav_page"] = page_name
    st.rerun()


# ---------------------------------------------------------------------------
# 1. OVERVIEW PAGE
# ---------------------------------------------------------------------------
def render_overview(
    store: VisuBenchStore,
    run: BenchmarkRunSummary | None,
    pairs: list[CounterfactualTaskPair],
    is_expert: bool,
) -> None:
    st.markdown(
        """
        <div class="vb-hero">
            <div class="vb-eyebrow">Automated Visual Reasoning Benchmark</div>
            <h1 class="vb-hero-title">Does AI really understand what it sees?</h1>
            <p class="vb-hero-sub">
                VisuBench creates visual challenges, independently verifies their answers,
                and reveals how accurately AI models understand images.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.2, 1.5, 3.3])
    with cta1:
        if st.button("Start Evaluation →", type="primary", width="stretch"):
            _navigate_to("Run Evaluation")
    with cta2:
        if st.button("Inspect Visual Verification", width="stretch"):
            _navigate_to("Visual Verification")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # First-run onboarding when starting from a fresh / empty database (e.g., Streamlit Cloud)
    if run is None:
        render_empty_state(
            "Welcome to VisuBench AI — Fresh Workspace Detected",
            "No benchmark suite exists in local storage yet. Generate a verified 12-pair starter suite "
            "below in seconds, or open Run Evaluation to customize categories and suite size.",
        )
        fc1, fc2, _ = st.columns([1.6, 1.4, 3.0])
        with fc1:
            if st.button("Create 12-Pair Starter Suite", type="primary", width="stretch"):
                with st.spinner("Generating and independently verifying 12 visual challenge pairs..."):
                    starter, _ = run_benchmark_generation(
                        num_tasks=12,
                        seed=42,
                        name="Starter Visual Benchmark (seed=42)",
                        store=store,
                    )
                    st.session_state["active_run_id"] = starter.run_id
                st.success(
                    f"Created and verified {starter.verified_tasks} of {starter.requested_tasks} starter pairs."
                )
                st.rerun()
        with fc2:
            if st.button("Customize Suite Settings", width="stretch"):
                _navigate_to("Run Evaluation")
        st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
    else:
        real_metrics = [m for m in run.metrics if m.evaluation_mode == EvaluationMode.REAL]
        mock_metrics = [m for m in run.metrics if m.evaluation_mode == EvaluationMode.MOCK]
        latest_real = max(real_metrics, key=lambda m: m.evaluated_at) if real_metrics else None

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            render_stat_card(
                "Verified Challenges",
                f"{run.verified_tasks}",
                f"{run.verified_tasks} of {run.requested_tasks} pairs verified",
            )
        with s2:
            render_stat_card(
                "Real AI Models Evaluated",
                f"{len(real_metrics)}",
                latest_real.model_id if latest_real else "Ready to evaluate Gemini",
            )
        with s3:
            render_stat_card(
                "Verification Success Rate",
                f"{run.verification_pass_rate:.0%}",
                f"{run.rejected_tasks} rejected by visual verifier",
            )
        with s4:
            if latest_real:
                render_stat_card(
                    "Latest Real AI Score",
                    f"{latest_real.pairwise_consistency:.0%}",
                    f"Both images correct ({latest_real.total_pairs} pairs)",
                )
            else:
                render_stat_card(
                    "Latest Real AI Score",
                    "—",
                    "Run Gemini to record a score",
                )

        st.markdown("<div style='height:1.05rem;'></div>", unsafe_allow_html=True)

    # Four-step visual workflow (always visible so first-time visitors grasp the platform in 30s)
    st.markdown("### How VisuBench Works")
    st1, st2, st3, st4 = st.columns(4)
    steps = [
        (
            "01 · CREATE",
            "Create Visual Pairs",
            "Generate an original chart and a modified version where exactly one visual detail changes.",
        ),
        (
            "02 · VERIFY",
            "Independently Verify",
            "Inspect the rendered pixels directly to confirm the edit happened and the answers are accurate.",
        ),
        (
            "03 · EVALUATE",
            "Test AI Models",
            "Ask multimodal AI models the exact same question on both the original and modified images.",
        ),
        (
            "04 · ANALYZE",
            "Reveal Blind Spots",
            "Measure whether the AI noticed the visual change or repeated a prior guess, backed by visual proof.",
        ),
    ]
    for col, (num, title, desc) in zip((st1, st2, st3, st4), steps):
        with col:
            st.markdown(
                f"""
                <div class="vb-step">
                    <div class="vb-step-num">{num}</div>
                    <div class="vb-step-title">{title}</div>
                    <p class="vb-step-desc">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if run is None:
        return

    real_metrics = [m for m in run.metrics if m.evaluation_mode == EvaluationMode.REAL]
    mock_metrics = [m for m in run.metrics if m.evaluation_mode == EvaluationMode.MOCK]
    latest_real = max(real_metrics, key=lambda m: m.evaluated_at) if real_metrics else None

    st.markdown("<div style='height:1.05rem;'></div>", unsafe_allow_html=True)
    st.markdown("### Latest Evaluation Summary")

    if latest_real:
        badge = pill_html("REAL API", "real")
        st.markdown(
            f"""
            <div class="vb-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
                    <div>
                        <strong style="font-size:1.02rem;color:#0F172A;">{html.escape(latest_real.model_id)}</strong>
                        &nbsp;{badge}
                    </div>
                    <span style="font-size:0.83rem;color:#64748B;">
                        Evaluated {_format_utc(latest_real.evaluated_at)} &middot; {latest_real.total_pairs} verified pairs
                    </span>
                </div>
                <p style="margin:0;color:#334155;font-size:0.93rem;">
                    <strong>Original Image Understanding:</strong> {latest_real.base_accuracy:.1%} &nbsp;&middot;&nbsp;
                    <strong>Changed Image Understanding:</strong> {latest_real.cf_accuracy:.1%} &nbsp;&middot;&nbsp;
                    <strong>Both Images Correct:</strong> {latest_real.pairwise_consistency:.1%} &nbsp;&middot;&nbsp;
                    <strong>Missed Visual Changes:</strong> {latest_real.visual_blindness_rate:.1%}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2, _ = st.columns([1.3, 1.5, 3.2])
        with b1:
            if st.button("View AI Performance", width="stretch"):
                _navigate_to("AI Performance")
        with b2:
            if st.button("Discover AI Weaknesses", width="stretch"):
                _navigate_to("Discover AI Weaknesses")
    else:
        render_empty_state(
            "No Real AI Model Evaluated Yet",
            "This suite has verified visual pairs ready for testing. Open Run Evaluation to test Google Gemini "
            "or run clearly labeled offline simulated baselines.",
        )

    if mock_metrics:
        st.caption(
            f"{len(mock_metrics)} simulated baseline profile(s) are also stored on this suite for contrast "
            "and remain strictly separated from Real API results."
        )

    if is_expert:
        with st.expander("Expert Telemetry — Active Suite & Storage Metadata"):
            st.json(
                {
                    "run_id": run.run_id,
                    "seed": run.seed,
                    "verified_tasks": run.verified_tasks,
                    "rejected_tasks": run.rejected_tasks,
                    "real_models": [m.model_id for m in real_metrics],
                    "mock_models": [m.model_id for m in mock_metrics],
                    "created_at": run.created_at,
                    "sqlite_db": str(store.db_path),
                }
            )


# ---------------------------------------------------------------------------
# 2. RUN EVALUATION PAGE
# ---------------------------------------------------------------------------
def render_run_evaluation(
    store: VisuBenchStore,
    run: BenchmarkRunSummary | None,
    pairs: list[CounterfactualTaskPair],
    is_expert: bool,
) -> None:
    render_page_header(
        title="Run Evaluation",
        description="Select a real multimodal AI model, choose your batch size and categories, and evaluate against independently verified visual pairs.",
        eyebrow="Evaluation Workflow",
    )

    gemini_ready = is_gemini_api_key_configured()
    status_pill = (
        pill_html("Gemini API Ready", "pass")
        if gemini_ready
        else pill_html("API Key Not Configured", "reject")
    )

    st.markdown(
        f"""
        <div class="vb-card" style="padding:1rem 1.25rem;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                <div>
                    <strong style="color:#0F172A;">Real Multimodal AI Evaluation (Google Gemini)</strong>
                    <div style="font-size:0.85rem;color:#64748B;margin-top:2px;">
                        Evaluates original and modified chart images via the official Google GenAI SDK and caches valid responses in SQLite.
                    </div>
                </div>
                <div>{status_pill}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not gemini_ready:
        st.warning(
            "GEMINI_API_KEY is not configured. Add it to your local `.env` file, export it in your shell, "
            "or set `GEMINI_API_KEY` in Streamlit Secrets to run real Gemini evaluations."
        )

    if run is None:
        render_empty_state(
            "Create a Verified Challenge Suite First",
            "No benchmark suite is loaded yet. Use the Create a New Verified Challenge Suite panel below to generate verified pairs before running an evaluation.",
        )

    c_left, c_right = st.columns([1.2, 1.0], gap="large")

    with c_left:
        model_choices = list(SUPPORTED_GEMINI_MODELS)
        if is_expert:
            model_choices.append("Custom model ID...")

        picked_option = st.selectbox(
            "1. Select Real AI Model",
            options=model_choices,
            index=0,
            help="Evaluates live via the official Google GenAI SDK.",
        )

        selected_gemini_model = picked_option
        model_id_valid = True
        if picked_option == "Custom model ID...":
            custom_raw = st.text_input(
                "Custom Gemini Model ID",
                value="gemini-3.5-flash",
                help="Enter any multimodal Gemini model ID supported by your API key.",
            ).strip()
            selected_gemini_model = custom_raw
            if not _MODEL_ID_RE.match(custom_raw):
                model_id_valid = False
                st.error("Enter a valid model identifier (letters, digits, '.', '-', '_').")

        available_qtypes = (
            sorted({p.question.question_type.value for p in pairs if p.verification.passed})
            if pairs
            else ["maximum", "minimum", "comparison"]
        )
        friendly_avail = [FRIENDLY_QTYPE[q] for q in available_qtypes if q in FRIENDLY_QTYPE]
        selected_categories = st.multiselect(
            "2. Challenge Categories",
            options=friendly_avail,
            default=friendly_avail,
            help="Choose which verified question categories to evaluate.",
        )

    with c_right:
        verified_total = len([p for p in pairs if p.verification.passed])
        batch_choice = st.radio(
            "Evaluation Batch Size",
            options=["small_3", "full"],
            format_func=lambda x: (
                "Quick Test — 3 pairs (6 images)"
                if x == "small_3"
                else f"Full Benchmark — All {verified_total} verified pairs ({verified_total * 2} images)"
            ),
            index=0,
        )

        if is_expert:
            use_cache = st.checkbox(
                "Use SQLite response cache",
                value=True,
                help="Reuses cached valid responses from earlier runs so previously evaluated images are not re-billed.",
            )
        else:
            use_cache = True
            st.caption("Previously evaluated images are reused automatically from local cache to save time and API quota.")

    b_run, b_test, _ = st.columns([1.4, 1.1, 1.5])
    with b_test:
        if st.button("Test Gemini Connection", width="stretch", disabled=(not model_id_valid)):
            with st.spinner(f"Testing connection to `{selected_gemini_model}`..."):
                st.session_state["gemini_conn_test"] = test_gemini_connection(
                    selected_gemini_model
                ).model_dump()

    with b_run:
        run_disabled = (
            run is None
            or not gemini_ready
            or not selected_categories
            or not model_id_valid
        )
        if st.button("Run Real Gemini Evaluation", type="primary", width="stretch", disabled=run_disabled):
            assert run is not None
            selected_qtypes = [FRIENDLY_QTYPE_INV[lbl] for lbl in selected_categories]
            max_pairs_arg = 3 if batch_choice == "small_3" else None
            progress_bar = st.progress(0.0, text="Starting Gemini evaluation...")

            def _on_prog(done: int, total: int, mid: str, tid: str) -> None:
                progress_bar.progress(
                    min(1.0, done / max(total, 1)),
                    text=f"Evaluating {mid}: pair {done} of {total}",
                )

            try:
                adapter = GeminiAdapter(model_id=selected_gemini_model)
                _, evaluated = run_benchmark_evaluation(
                    run_id=run.run_id,
                    adapters=[adapter],
                    store=store,
                    use_cache=use_cache,
                    max_pairs=max_pairs_arg,
                    question_types=selected_qtypes,
                    progress_callback=_on_prog,
                )
                progress_bar.empty()
                cache_hits = sum(
                    int(o.base_prediction.from_cache) + int(o.cf_prediction.from_cache)
                    for o in evaluated
                )
                both_ok = sum(
                    1 for o in evaluated if o.base_prediction.is_correct and o.cf_prediction.is_correct
                )
                st.session_state["last_eval_notice"] = {
                    "model_id": selected_gemini_model,
                    "mode": "REAL API",
                    "pairs": len(evaluated),
                    "both_ok": both_ok,
                    "cache_hits": cache_hits,
                }
                st.rerun()
            except ModelAPIError as exc:
                progress_bar.empty()
                st.error(f"Gemini API error ({exc.error_type}): {exc}")
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Evaluation failed: {exc}")

    conn_res = st.session_state.get("gemini_conn_test")
    if conn_res is not None:
        if conn_res["ok"]:
            st.success(f"Connection verified: `{conn_res['model_id']}` responded in {conn_res['latency_ms']:.0f} ms.")
        else:
            st.error(f"Connection failed ({conn_res.get('error_type', 'error')}): {conn_res['message']}")

    last_notice = st.session_state.get("last_eval_notice")
    if last_notice is not None:
        st.success(
            f"Completed **{last_notice['mode']}** evaluation of `{last_notice['model_id']}` across "
            f"**{last_notice['pairs']}** verified pairs — Both Images Correct on "
            f"**{last_notice['both_ok']} / {last_notice['pairs']}** pairs "
            f"({last_notice['cache_hits']} cached image call(s) reused)."
        )
        n1, n2, _ = st.columns([1.3, 1.5, 3.2])
        with n1:
            if st.button("See AI Performance →", width="stretch"):
                _navigate_to("AI Performance")
        with n2:
            if st.button("Inspect Weaknesses →", width="stretch"):
                _navigate_to("Discover AI Weaknesses")

    if run is not None and run.metrics:
        st.markdown("#### Already Evaluated on Active Suite")
        eval_rows = [
            {
                "Model": m.model_id,
                "Mode": _mode_badge_text(m.evaluation_mode),
                "Pairs": m.total_pairs,
                "Both Images Correct (%)": round(m.pairwise_consistency * 100, 1),
                "Missed Visual Changes (%)": round(m.visual_blindness_rate * 100, 1),
                "Evaluated": _format_utc(m.evaluated_at),
            }
            for m in sorted(
                run.metrics,
                key=lambda x: (0 if x.evaluation_mode == EvaluationMode.REAL else 1, -x.pairwise_consistency),
            )
        ]
        st.dataframe(pd.DataFrame(eval_rows), width="stretch", hide_index=True)

    st.divider()

    with st.expander("Create a New Verified Challenge Suite", expanded=(run is None)):
        g1, g2 = st.columns(2)
        with g1:
            gen_count = st.slider("Number of visual pairs", min_value=6, max_value=48, value=24, step=3)
            gen_cats = st.multiselect(
                "Challenge Categories",
                options=list(FRIENDLY_QTYPE_INV.keys()),
                default=list(FRIENDLY_QTYPE_INV.keys()),
                key="gen_cats_select",
            )
        with g2:
            gen_seed = st.number_input("Reproducibility Seed", min_value=1, max_value=99999, value=42, step=1)
            gen_name = st.text_input("Suite Name", value=f"Visual Challenge Suite (seed={gen_seed})").strip()

        if st.button("Generate & Independently Verify Suite", width="stretch"):
            if not gen_cats:
                st.error("Select at least one challenge category.")
            elif not gen_name:
                st.error("Enter a non-empty suite name.")
            else:
                with st.spinner(f"Creating and visually verifying {gen_count} challenge pairs..."):
                    new_summary, _ = run_benchmark_generation(
                        num_tasks=int(gen_count),
                        seed=int(gen_seed),
                        name=gen_name,
                        question_types=[FRIENDLY_QTYPE_INV[c] for c in gen_cats],
                        store=store,
                    )
                    st.session_state["active_run_id"] = new_summary.run_id
                st.success(
                    f"Created suite `{new_summary.run_id}`: {new_summary.verified_tasks}/{new_summary.requested_tasks} pairs passed visual verification."
                )
                st.rerun()

    with st.expander("Simulated Baseline Profiles (Offline Only — Always Labeled MOCK)", expanded=is_expert):
        st.caption(
            "Offline simulated profiles demonstrate visual blindness without using API quota. "
            "Simulated results are always labeled Simulated (Mock) and never mixed silently with Real API evaluations."
        )
        mock_models = st.multiselect(
            "Select Simulated Profiles",
            options=["mock-vlm-strong", "mock-vlm-prior-biased", "mock-vlm-fragile"],
            default=["mock-vlm-strong", "mock-vlm-prior-biased", "mock-vlm-fragile"],
        )
        if st.button("Run Mock Evaluation", width="stretch", disabled=(run is None)):
            assert run is not None
            if not mock_models:
                st.error("Select at least one simulated profile.")
            else:
                adapters = [create_adapter(mid, provider="mock") for mid in mock_models]
                with st.spinner("Running simulated baseline profiles..."):
                    run_benchmark_evaluation(run_id=run.run_id, adapters=adapters, store=store)
                st.success("Simulated baseline evaluation complete (labeled Simulated / Mock).")
                st.rerun()


# ---------------------------------------------------------------------------
# 3. VISUAL VERIFICATION PAGE (SIGNATURE FEATURE)
# ---------------------------------------------------------------------------
def render_visual_verification(
    run: BenchmarkRunSummary | None,
    pairs: list[CounterfactualTaskPair],
    outcomes: list[PairEvalOutcome],
    is_expert: bool,
) -> None:
    render_page_header(
        title="Visual Verification",
        description=(
            "Our verification system independently examines the rendered images to ensure "
            "that the visual change actually happened and that the expected answer is correct."
        ),
        eyebrow="Independent Pixel Verification",
    )

    if run is None or not pairs:
        render_empty_state(
            "No Verified Challenges Available",
            "Generate a verified challenge suite first to inspect side-by-side original, modified, and pixel-difference proofs.",
        )
        if st.button("Go to Run Evaluation", type="primary"):
            _navigate_to("Run Evaluation")
        return

    fc1, fc2 = st.columns([1.0, 2.2])
    with fc1:
        cat_filter = st.selectbox(
            "Challenge Category",
            options=["All Categories", "Highest Value", "Lowest Value", "Direct Comparison"],
        )

    filtered = [
        p
        for p in pairs
        if cat_filter == "All Categories"
        or FRIENDLY_QTYPE.get(p.question.question_type.value) == cat_filter
    ]
    if not filtered:
        st.info("No challenges match the selected category filter.")
        return

    pair_map = {}
    for idx, p in enumerate(filtered, 1):
        status_word = "PASS" if p.verification.passed else "REJECT"
        cat_lbl = FRIENDLY_QTYPE.get(p.question.question_type.value, p.question.question_type.value)
        label = (
            f"Challenge #{idx:02d} · {cat_lbl} · {p.base_ground_truth} → {p.cf_ground_truth} · {status_word}"
            if not is_expert
            else f"{p.task_id} | {cat_lbl} | {p.base_ground_truth} → {p.cf_ground_truth} | {status_word}"
        )
        pair_map[label] = p

    with fc2:
        chosen_label = st.selectbox(
            f"Select Visual Challenge ({len(filtered)} available)",
            options=list(pair_map.keys()),
        )

    pair = pair_map[chosen_label]
    ver = pair.verification

    status_pill = pill_html("PASS", "pass") if ver.passed else pill_html("REJECT", "reject")
    cat_pill = pill_html(FRIENDLY_QTYPE.get(pair.question.question_type.value, pair.question.question_type.value), "indigo")
    px_delta = ver.height_deltas_px.get(pair.mutation.mutated_category)
    delta_note = f" ({px_delta:+d} px measured in image)" if (is_expert and px_delta is not None) else ""

    st.markdown(
        f"""
        <div class="vb-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:0.65rem;">
                <div>{status_pill} &nbsp;{cat_pill}</div>
                <span style="font-size:0.84rem;color:#64748B;">
                    Single visual edit: <strong>{html.escape(pair.mutation.mutated_category)}</strong>
                    ({pair.mutation.old_value:.0f} &rarr; {pair.mutation.new_value:.0f}){html.escape(delta_note)}
                </span>
            </div>
            <p style="font-size:0.98rem;color:#0F172A;margin:0 0 0.75rem 0;">
                <strong>Question:</strong> {html.escape(pair.question.prompt)}
            </p>
            <div style="display:flex;gap:1.25rem;flex-wrap:wrap;font-size:0.90rem;">
                <div><strong>Original Correct Answer:</strong> {pill_html(pair.base_ground_truth, "neutral")}</div>
                <div><strong>Modified Correct Answer:</strong> {pill_html(pair.cf_ground_truth, "indigo")}</div>
                <div><strong>Independently Confirmed:</strong> {pill_html(f"{ver.independently_derived_base_answer or 'N/A'} → {ver.independently_derived_cf_answer or 'N/A'}", "pass" if ver.passed else "reject")}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_orig, col_mod = st.columns(2, gap="medium")
    with col_orig:
        st.markdown(
            f"""
            <div class="vb-img-head">
                <span class="vb-img-title">1. Original Image</span>
                {pill_html(f"Answer: {pair.base_ground_truth}", "neutral")}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if Path(pair.base_image_path).exists():
            st.image(pair.base_image_path, width="stretch")
        else:
            st.error("Original image file not found on disk.")

    with col_mod:
        st.markdown(
            f"""
            <div class="vb-img-head">
                <span class="vb-img-title">2. Modified Image</span>
                {pill_html(f"Answer: {pair.cf_ground_truth}", "indigo")}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if Path(pair.cf_image_path).exists():
            st.image(pair.cf_image_path, width="stretch")
        else:
            st.error("Modified image file not found on disk.")

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="vb-img-head">
            <span class="vb-img-title">3. Highlighted Visual Differences (Independent Pixel Verification Proof)</span>
            {pill_html(f"Isolated Change: {ver.detected_mutated_category or 'None'}", "pass" if ver.single_bar_mutation_verified else "reject")}
        </div>
        """,
        unsafe_allow_html=True,
    )
    if ver.proof_image_path and Path(ver.proof_image_path).exists():
        st.image(ver.proof_image_path, width="stretch")
    else:
        st.info("Verification proof image unavailable for this item.")

    pair_outcomes = [o for o in outcomes if o.task_id == pair.task_id]
    if pair_outcomes:
        st.markdown("#### Model Answers on This Challenge")
        rows = []
        for o in sorted(
            pair_outcomes,
            key=lambda x: (0 if x.evaluation_mode == EvaluationMode.REAL else 1, x.model_id),
        ):
            outcome_txt = {
                "robust_pass": "Both Correct",
                "visual_blindness": "Missed Visual Change",
                "fragile": "Inconsistent",
                "total_failure": "Both Incorrect",
            }.get(o.bucket.value, o.bucket.value)
            row = {
                "Model": o.model_id,
                "Mode": _mode_badge_text(o.evaluation_mode),
                "Original Answer": f"{o.base_prediction.normalized_answer or 'Unreadable'} ({'Pass' if o.base_prediction.is_correct else 'Fail'})",
                "Modified Answer": f"{o.cf_prediction.normalized_answer or 'Unreadable'} ({'Pass' if o.cf_prediction.is_correct else 'Fail'})",
                "Outcome": outcome_txt,
            }
            if is_expert:
                row["Parse Method"] = o.base_prediction.parse_method
                row["Cached"] = (
                    "Mock"
                    if o.evaluation_mode == EvaluationMode.MOCK
                    else f"{int(o.base_prediction.from_cache) + int(o.cf_prediction.from_cache)}/2"
                )
                row["Evaluated (UTC)"] = _format_utc(o.evaluated_at)
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if is_expert:
        with st.expander("Expert Mode — Independent OpenCV Verification Audit Log", expanded=True):
            st.markdown("**Verification Gate Checks (Pixel-Only, Isolated from Generator)**")
            check_df = pd.DataFrame(
                [
                    {"Check": c.name, "Status": "PASS" if c.passed else "REJECT", "Detail": c.detail}
                    for c in ver.checks
                ]
            )
            st.dataframe(check_df, width="stretch", hide_index=True)

            if ver.base_bars and ver.cf_bars:
                st.markdown("**Independently Measured Pixel Bar Heights**")
                px_df = pd.DataFrame(
                    [
                        {
                            "Category": b.category,
                            "Original Height (px)": b.height_px,
                            "Modified Height (px)": c.height_px,
                            "Delta (px)": c.height_px - b.height_px,
                            "Baseline Y": b.bottom_y,
                        }
                        for b, c in zip(ver.base_bars, ver.cf_bars)
                    ]
                )
                st.dataframe(px_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("### Adversarial Verification Gate Test")
    st.caption(
        "Intentionally inject a flaw into a challenge to confirm that our independent pixel verifier rejects corrupted tasks automatically."
    )

    sc1, sc2 = st.columns([2.2, 1.0])
    with sc1:
        c_mode = st.radio(
            "Select a flaw to inject",
            options=["wrong_label", "two_bars_mutated", "visual_occlusion"],
            format_func=lambda x: {
                "wrong_label": "1. Wrong Answer Label — images are valid, but claimed answers are swapped",
                "two_bars_mutated": "2. Multiple Bars Changed — violates the single-change visual rule",
                "visual_occlusion": "3. Damaged / Occluded Chart — part of the modified image is erased",
            }[x],
        )
    with sc2:
        c_seed = st.number_input("Test Seed", min_value=1, max_value=99999, value=999) if is_expert else 999
        st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
        if st.button("Inject Flaw & Test Verifier", type="primary", width="stretch"):
            with st.spinner("Running independent pixel verifier on corrupted challenge..."):
                st.session_state["corrupt_demo_result"] = run_corrupt_task_verification_demo(
                    seed=int(c_seed), corruption_mode=c_mode
                )

    res = st.session_state.get("corrupt_demo_result")
    if res is not None:
        rep = res["report"]
        rej_badge = pill_html("REJECT", "reject") if not rep["passed"] else pill_html("UNEXPECTED PASS", "mock")
        st.markdown(
            f"""
            <div class="vb-card" style="border-left:4px solid #DC2626;">
                <div style="margin-bottom:8px;">{rej_badge} &nbsp;<strong>Scenario:</strong> <code>{html.escape(res['corruption_mode'])}</code></div>
                <p style="margin:0;font-size:0.92rem;">
                    <strong>Claimed Answers:</strong> {html.escape(res['claimed_base_answer'])} &rarr; {html.escape(res['claimed_cf_answer'])}
                    &nbsp;&middot;&nbsp;
                    <strong>Independently Derived from Pixels:</strong>
                    {html.escape(rep['independently_derived_base_answer'] or 'Rejected at geometry check')} &rarr;
                    {html.escape(rep['independently_derived_cf_answer'] or 'Rejected at geometry check')}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for reason in rep["rejection_reasons"]:
            st.error(f"Caught & Rejected: {reason}")

        if rep.get("proof_image_path") and Path(rep["proof_image_path"]).exists():
            st.image(rep["proof_image_path"], width="stretch")
        else:
            ic1, ic2 = st.columns(2)
            if Path(res["base_image_path"]).exists():
                ic1.image(res["base_image_path"], caption="Original Image", width="stretch")
            if Path(res["cf_image_path"]).exists():
                ic2.image(res["cf_image_path"], caption="Damaged Modified Image", width="stretch")

        if is_expert:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Check": c["name"], "Status": "PASS" if c["passed"] else "REJECT", "Detail": c["detail"]}
                        for c in rep["checks"]
                    ]
                ),
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# 4. AI PERFORMANCE PAGE
# ---------------------------------------------------------------------------
def render_ai_performance(
    run: BenchmarkRunSummary | None,
    pairs: list[CounterfactualTaskPair],
    outcomes: list[PairEvalOutcome],
    is_expert: bool,
) -> None:
    render_page_header(
        title="AI Performance",
        description="Compare how accurately AI models read original charts, respond to visual edits, and avoid repeating guesses.",
        eyebrow="Model Comparison & Metrics",
    )

    if run is None or not run.metrics:
        render_empty_state(
            "No Evaluation Results Yet",
            "Run a real Gemini evaluation or offline simulated baseline on the active suite to view model comparisons and downloadable reports.",
        )
        if st.button("Go to Run Evaluation", type="primary"):
            _navigate_to("Run Evaluation")
        return

    real_metrics = [m for m in run.metrics if m.evaluation_mode == EvaluationMode.REAL]
    mock_metrics = [m for m in run.metrics if m.evaluation_mode == EvaluationMode.MOCK]

    m1, m2, m3, m4 = st.columns(4)
    explainers = [
        ("Original Image Understanding", "How often the model answers correctly on the original chart.", "Base Accuracy"),
        ("Changed Image Understanding", "How often the model answers correctly after one bar changes.", "Counterfactual Accuracy"),
        ("Both Images Correct", "How often the model gets BOTH the original and modified image right.", "Pairwise Consistency"),
        ("Missed Visual Changes", "How often the model repeats its old answer after the truth flipped.", "Visual Blindness"),
    ]
    for col, (title, desc, tech) in zip((m1, m2, m3, m4), explainers):
        tech_note = f"<div style='font-size:0.74rem;color:#4F46E5;margin-top:4px;font-weight:600;'>Technical: {tech}</div>" if is_expert else ""
        with col:
            st.markdown(
                f"""
                <div class="vb-metric-info">
                    <div class="vb-metric-info-title">{title}</div>
                    <p class="vb-metric-info-sub">{desc}</p>
                    {tech_note}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    default_idx = 0 if real_metrics else 1
    source_view = st.radio(
        "Evaluation Source Filter",
        options=[
            "Real AI Models Only",
            "Simulated Baselines Only",
            "Compare Both (Clearly Labeled)",
        ],
        index=default_idx,
        horizontal=True,
    )

    if source_view == "Real AI Models Only":
        visible = real_metrics
    elif source_view == "Simulated Baselines Only":
        visible = mock_metrics
    else:
        visible = run.metrics

    if source_view == "Compare Both (Clearly Labeled)" and real_metrics and mock_metrics:
        st.info(
            "Comparing Real API results alongside Simulated (Mock) offline baselines. "
            "Every row and chart bar is explicitly labeled."
        )
    elif source_view == "Simulated Baselines Only":
        st.caption("Showing simulated offline baselines only. Select Real AI Models Only to view live Gemini evaluations.")

    if not visible:
        render_empty_state(
            "No Real AI Evaluations Recorded on This Suite",
            "Open Run Evaluation to test Google Gemini on these verified visual pairs.",
        )
        if st.button("Evaluate Gemini Now", type="primary"):
            _navigate_to("Run Evaluation")
        return

    sorted_metrics = sorted(visible, key=lambda x: x.pairwise_consistency, reverse=True)
    show_prefix = source_view == "Compare Both (Clearly Labeled)"

    table_rows = []
    for m in sorted_metrics:
        row: dict = {
            "Model": m.model_id,
            "Mode": _mode_badge_text(m.evaluation_mode),
            "Evaluated": _format_utc(m.evaluated_at),
            "Pairs": m.total_pairs,
            "Original Image Understanding (%)": round(m.base_accuracy * 100, 1),
            "Changed Image Understanding (%)": round(m.cf_accuracy * 100, 1),
            "Both Images Correct (%)": round(m.pairwise_consistency * 100, 1),
            "Missed Visual Changes (%)": round(m.visual_blindness_rate * 100, 1),
        }
        if is_expert:
            row["Provider"] = m.provider
            row["Accuracy Drop (pp)"] = round(m.accuracy_drop * 100, 1)
            row["Cond. Blindness (%)"] = round(m.conditional_blindness_rate * 100, 1)
            row["Fragile (%)"] = round(m.fragile_rate * 100, 1)
            row["Cache Hits"] = m.cache_hits
            row["Avg Latency (ms)"] = m.avg_latency_ms
        table_rows.append(row)

    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    def _lbl(m: ModelMetricsSummary) -> str:
        if not show_prefix:
            return m.model_id
        return f"[Real] {m.model_id}" if m.evaluation_mode == EvaluationMode.REAL else f"[Mock] {m.model_id}"

    if is_expert:
        ch1, ch2 = st.columns(2, gap="medium")
    else:
        ch1 = st.container()
        ch2 = None

    with ch1:
        st.markdown("#### Visual Understanding vs. Missed Visual Changes (%)")
        chart_df = pd.DataFrame(
            [
                {
                    "Model": _lbl(m),
                    "Original Image Understanding (%)": round(m.base_accuracy * 100, 1),
                    "Both Images Correct (%)": round(m.pairwise_consistency * 100, 1),
                    "Missed Visual Changes (%)": round(m.visual_blindness_rate * 100, 1),
                }
                for m in sorted_metrics
            ]
        ).set_index("Model")
        st.bar_chart(chart_df, stack=False)

    if is_expert and ch2 is not None:
        with ch2:
            st.markdown("#### Pair Outcome Breakdown (Counts)")
            bucket_df = pd.DataFrame(
                [
                    {
                        "Model": _lbl(m),
                        "Both Correct": m.robust_pass_count,
                        "Missed Visual Change": m.visual_blindness_count,
                        "Inconsistent": m.fragile_count,
                        "Both Wrong": m.total_failure_count,
                    }
                    for m in sorted_metrics
                ]
            ).set_index("Model")
            st.bar_chart(bucket_df, stack=True)

    st.divider()
    st.markdown("#### Performance by Challenge Category")
    q_labels = {f"{_mode_badge_text(m.evaluation_mode)} · {m.model_id} ({m.total_pairs} pairs)": m for m in sorted_metrics}
    chosen_q_lbl = st.selectbox("Select model for category breakdown", options=list(q_labels.keys()))
    chosen_m = q_labels[chosen_q_lbl]

    q_df = pd.DataFrame(
        [
            {
                "Challenge Category": FRIENDLY_QTYPE.get(r.key, r.key),
                "Pairs": r.total_pairs,
                "Original Image Understanding (%)": round(r.base_accuracy * 100, 1),
                "Changed Image Understanding (%)": round(r.cf_accuracy * 100, 1),
                "Both Images Correct (%)": round(r.pairwise_consistency * 100, 1),
                "Missed Visual Changes (%)": round(r.visual_blindness_rate * 100, 1),
            }
            for r in chosen_m.by_question_type
        ]
    )
    qc1, qc2 = st.columns([1.25, 1.0], gap="medium")
    with qc1:
        st.dataframe(q_df, width="stretch", hide_index=True)
    with qc2:
        if not q_df.empty:
            st.bar_chart(
                q_df.set_index("Challenge Category")[
                    ["Both Images Correct (%)", "Missed Visual Changes (%)"]
                ],
                stack=False,
            )

    st.divider()
    st.markdown("#### Export Benchmark Report")
    st.caption(
        "Download a standalone HTML report (with embedded OpenCV visual proofs) or Markdown report. "
        "Real API reports strictly exclude all simulated baselines."
    )
    verified_pairs = [p for p in pairs if p.verification.passed]
    d_cols = st.columns(4 if (is_expert and mock_metrics and real_metrics) else 2)
    if real_metrics:
        real_html = generate_benchmark_report_html(run, verified_pairs, outcomes, evaluation_mode=EvaluationMode.REAL)
        real_md = generate_benchmark_report_markdown(run, verified_pairs, outcomes, evaluation_mode=EvaluationMode.REAL)
        d_cols[0].download_button(
            label="Download Real AI Report (HTML)",
            data=real_html.encode("utf-8"),
            file_name=f"{run.run_id}_real_report.html",
            mime="text/html",
            width="stretch",
        )
        d_cols[1].download_button(
            label="Download Real AI Report (Markdown)",
            data=real_md.encode("utf-8"),
            file_name=f"{run.run_id}_real_report.md",
            mime="text/markdown",
            width="stretch",
        )
    if mock_metrics and (is_expert or not real_metrics):
        mock_html = generate_benchmark_report_html(run, verified_pairs, outcomes, evaluation_mode=EvaluationMode.MOCK)
        mock_md = generate_benchmark_report_markdown(run, verified_pairs, outcomes, evaluation_mode=EvaluationMode.MOCK)
        idx_h = 2 if (is_expert and real_metrics) else 0
        idx_m = 3 if (is_expert and real_metrics) else 1
        d_cols[idx_h].download_button(
            label="Download Simulated Report (HTML)",
            data=mock_html.encode("utf-8"),
            file_name=f"{run.run_id}_mock_report.html",
            mime="text/html",
            width="stretch",
        )
        d_cols[idx_m].download_button(
            label="Download Simulated Report (Markdown)",
            data=mock_md.encode("utf-8"),
            file_name=f"{run.run_id}_mock_report.md",
            mime="text/markdown",
            width="stretch",
        )


# ---------------------------------------------------------------------------
# 5. DISCOVER AI WEAKNESSES PAGE
# ---------------------------------------------------------------------------
def render_discover_weaknesses(
    run: BenchmarkRunSummary | None,
    pairs: list[CounterfactualTaskPair],
    outcomes: list[PairEvalOutcome],
    is_expert: bool,
) -> None:
    render_page_header(
        title="Discover AI Weaknesses",
        description="Inspect visual evidence of where an AI model missed a visual change—or audit its tightest verified successes.",
        eyebrow="Evidence-Based Diagnostics",
    )

    if run is None or not run.metrics:
        render_empty_state(
            "No Evaluated Models to Diagnose",
            "Run an evaluation first so VisuBench can surface concrete visual failure or success evidence.",
        )
        if st.button("Go to Run Evaluation", type="primary"):
            _navigate_to("Run Evaluation")
        return

    ordered = sorted(
        run.metrics,
        key=lambda x: (0 if x.evaluation_mode == EvaluationMode.REAL else 1, -x.pairwise_consistency),
    )
    model_labels = {
        f"{_mode_badge_text(m.evaluation_mode)} · {m.model_id} ({m.total_pairs} pairs)": m
        for m in ordered
    }
    selected_lbl = st.selectbox("Select Model to Inspect", options=list(model_labels.keys()))
    m = model_labels[selected_lbl]

    mode_pill = pill_html("REAL API", "real") if m.evaluation_mode == EvaluationMode.REAL else pill_html("SIMULATED (MOCK)", "mock")
    st.markdown(
        f"""
        <div class="vb-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
                <div><strong style="font-size:1.02rem;">{html.escape(m.model_id)}</strong> &nbsp;{mode_pill}</div>
                <span style="font-size:0.83rem;color:#64748B;">Evaluated {_format_utc(m.evaluated_at)} &middot; {m.total_pairs} pairs</span>
            </div>
            <div style="font-size:0.91rem;color:#334155;">
                <strong>Both Images Correct:</strong> {m.pairwise_consistency:.1%} &nbsp;&middot;&nbsp;
                <strong>Missed Visual Changes:</strong> {m.visual_blindness_rate:.1%} &nbsp;&middot;&nbsp;
                <strong>Original Image Understanding:</strong> {m.base_accuracy:.1%} &nbsp;&middot;&nbsp;
                <strong>Changed Image Understanding:</strong> {m.cf_accuracy:.1%}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Key Diagnostic Takeaways")
    for finding in m.weakness_findings:
        st.info(finding)

    verified_pairs = [p for p in pairs if p.verification.passed]
    failures = build_failure_evidence(outcomes=outcomes, pairs=verified_pairs, model_id=m.model_id)

    st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)

    if failures:
        st.markdown(f"#### Visual Evidence of Model Failures ({len(failures)} recorded)")
        for idx, ev in enumerate(failures[:6], 1):
            cat_lbl = FRIENDLY_QTYPE.get(ev.question_type, ev.question_type)
            bucket_lbl = {
                "visual_blindness": "Missed Visual Change",
                "fragile": "Inconsistent Answer",
                "total_failure": "Missed Both Images",
            }.get(ev.bucket, ev.bucket)

            with st.expander(
                f"Example #{idx} · {bucket_lbl} · {cat_lbl} (Expected: {ev.base_gt} → {ev.cf_gt} | AI: {ev.base_pred} → {ev.cf_pred})",
                expanded=(idx == 1),
            ):
                st.error(_plain_english_failure(ev))
                st.markdown(f"**Question:** {ev.prompt}")

                ic1, ic2 = st.columns(2, gap="medium")
                with ic1:
                    st.markdown(
                        f"**Original Image** — Expected: `{ev.base_gt}` · AI: `{ev.base_pred}` "
                        f"({'Pass' if ev.base_correct else 'Fail'})"
                    )
                    if Path(ev.base_image_path).exists():
                        st.image(ev.base_image_path, width="stretch")
                with ic2:
                    st.markdown(
                        f"**Modified Image** — Expected: `{ev.cf_gt}` · AI: `{ev.cf_pred}` "
                        f"({'Pass' if ev.cf_correct else 'Fail'})"
                    )
                    if Path(ev.cf_image_path).exists():
                        st.image(ev.cf_image_path, width="stretch")

                if is_expert:
                    px_delta = f"{ev.pixel_delta_px:+d}px" if ev.pixel_delta_px is not None else "N/A"
                    st.caption(
                        f"Expert detail: task=`{ev.task_id}` | mutation=`{ev.mutation_strategy}` | "
                        f"bar=`{ev.mutated_category}` ({px_delta}) | base_reasoning=\"{ev.base_reasoning}\" | "
                        f"cf_reasoning=\"{ev.cf_reasoning}\""
                    )
                    if ev.proof_image_path and Path(ev.proof_image_path).exists():
                        st.image(ev.proof_image_path, caption="OpenCV Verification Proof", width="stretch")

        if len(failures) > 6:
            st.caption(
                f"Showing the first 6 of {len(failures)} recorded failures. Download the full report on AI Performance to review every case."
            )
    else:
        st.success(
            f"No visual failures recorded for `{m.model_id}` across all {m.total_pairs} verified challenges "
            f"(100% Both Images Correct, 0% Missed Visual Changes)."
        )
        hardest = build_hardest_pass_evidence(
            outcomes=outcomes, pairs=verified_pairs, model_id=m.model_id, limit=3
        )
        if hardest:
            st.markdown("#### Verified Successful Examples (Closest Visual Margins)")
            st.caption(
                "Since this model had zero failures, here are the most visually challenging verified pairs where it accurately updated its answer."
            )
            for idx, ev in enumerate(hardest, 1):
                cat_lbl = FRIENDLY_QTYPE.get(ev.question_type, ev.question_type)
                with st.expander(
                    f"Verified Success #{idx} · {cat_lbl} · {ev.base_pred} → {ev.cf_pred}",
                    expanded=(idx == 1),
                ):
                    st.success(_plain_english_failure(ev))
                    st.markdown(f"**Question:** {ev.prompt}")
                    ic1, ic2 = st.columns(2, gap="medium")
                    with ic1:
                        st.markdown(f"**Original Image** — Expected & AI Answer: `{ev.base_pred}` (Pass)")
                        if Path(ev.base_image_path).exists():
                            st.image(ev.base_image_path, width="stretch")
                        st.caption(f"Model reasoning: {ev.base_reasoning}")
                    with ic2:
                        st.markdown(f"**Modified Image** — Expected & AI Answer: `{ev.cf_pred}` (Pass)")
                        if Path(ev.cf_image_path).exists():
                            st.image(ev.cf_image_path, width="stretch")
                        st.caption(f"Model reasoning: {ev.cf_reasoning}")

                    if is_expert and ev.proof_image_path and Path(ev.proof_image_path).exists():
                        st.image(ev.proof_image_path, caption=f"OpenCV Proof ({ev.task_id})", width="stretch")

    if is_expert and m.by_mutation_strategy:
        st.divider()
        st.markdown("#### Expert Mode — Perturbation Vulnerability by Mutation Strategy")
        mut_df = pd.DataFrame(
            [
                {
                    "Mutation Strategy": r.key,
                    "Pairs": r.total_pairs,
                    "Base Acc (%)": round(r.base_accuracy * 100, 1),
                    "CF Acc (%)": round(r.cf_accuracy * 100, 1),
                    "Pairwise Consistency (%)": round(r.pairwise_consistency * 100, 1),
                    "Visual Blindness (%)": round(r.visual_blindness_rate * 100, 1),
                }
                for r in m.by_mutation_strategy
            ]
        )
        mc1, mc2 = st.columns([1.2, 1.0])
        with mc1:
            st.dataframe(mut_df, width="stretch", hide_index=True)
        with mc2:
            st.bar_chart(
                mut_df.set_index("Mutation Strategy")[
                    ["Pairwise Consistency (%)", "Visual Blindness (%)"]
                ],
                stack=False,
            )


# ---------------------------------------------------------------------------
# 6. ABOUT VISUBENCH PAGE
# ---------------------------------------------------------------------------
def render_about(is_expert: bool = False) -> None:
    render_page_header(
        title="About VisuBench AI",
        description="Why trustworthy multimodal AI evaluation requires counterfactual visual challenges and independent pixel verification.",
        eyebrow="Platform Overview",
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            """
            <div class="vb-card">
                <h3 style="margin-top:0;">1. The Problem We Solve</h3>
                <p>
                    Multimodal AI models can answer questions about images, yet a single accuracy score often hides
                    shortcut learning: models frequently rely on memorized patterns or text priors rather than
                    grounding their answer in pixels.
                </p>
                <p style="margin-bottom:0;">
                    Static public benchmarks also leak into training corpora over time, making it difficult to
                    distinguish genuine visual reasoning from memorization.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="vb-card">
                <h3 style="margin-top:0;">3. Why Independent Image Verification Matters</h3>
                <p>
                    Synthetic benchmarks fail when image generation drifts from its specification, producing
                    mismatched answer keys that silently invalidate evaluations.
                </p>
                <p style="margin-bottom:0;">
                    VisuBench enforces a <strong>zero-trust computer-vision gate</strong>. The verifier never reads
                    generator numbers—it extracts bar heights and pixel differences directly from the rendered PNGs
                    before any pair is admitted to the benchmark.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="vb-card">
                <h3 style="margin-top:0;">2. How Counterfactual Visual Testing Works</h3>
                <p>
                    Rather than evaluating isolated images, VisuBench builds <strong>controlled pairs</strong>:
                    an Original Image and a Modified Image where <em>exactly one</em> visual value changes on an
                    identical scale while everything else remains constant.
                </p>
                <p style="margin-bottom:0;">
                    Models answer the exact same question on both images. If the visual answer flips yet the AI
                    repeats its previous answer, VisuBench flags <strong>Missed Visual Changes (Visual Blindness)</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="vb-card">
                <h3 style="margin-top:0;">4. How VisuBench Evaluates Multimodal AI</h3>
                <p>
                    Verified pairs are sent to real multimodal models (such as Google Gemini via the official GenAI
                    SDK) with standardized JSON prompts, deterministic answer normalization, and local SQLite caching.
                </p>
                <p style="margin-bottom:0;">
                    Real API results are strictly separated from offline simulated baselines, and every run exports
                    to standalone HTML, Markdown, and verified JSONL formats.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if is_expert:
        st.markdown(
            """
            <div class="vb-card">
                <h3 style="margin-top:0;">Hosting &amp; Persistence Notes</h3>
                <p style="margin-bottom:0;">
                    VisuBench stores benchmark suites, rendered PNGs, and response caches in local SQLite
                    (<code>data/visubench.db</code>). When deployed on ephemeral container hosts such as
                    Streamlit Community Cloud, local storage resets when the container restarts—export your
                    HTML/Markdown reports and verified JSONL datasets whenever you want permanent archival copies.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
