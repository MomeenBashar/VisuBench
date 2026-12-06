"""VisuBench AI — Streamlit Visual Task Factory & Counterfactual Workbench."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visubench.analytics.diagnostics import (
    build_failure_evidence,
    build_hardest_pass_evidence,
)
from visubench.analytics.report import (
    generate_benchmark_report_html,
    generate_benchmark_report_markdown,
)
from visubench.config import DATA_DIR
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
from visubench.schemas import EvaluationMode, PairOutcomeBucket, QuestionType
from visubench.storage.db import VisuBenchStore

st.set_page_config(
    page_title="VisuBench AI — Counterfactual Visual Benchmark",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom polish for crisp KPI cards and status badges
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .badge-pass {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: #DCFCE7; color: #166534; font-weight: 700; font-size: 0.82rem;
    }
    .badge-fail {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: #FEE2E2; color: #991B1B; font-weight: 700; font-size: 0.82rem;
    }
    .badge-blind {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: #FEF3C7; color: #92400E; font-weight: 700; font-size: 0.82rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_store() -> VisuBenchStore:
    return VisuBenchStore()


def _format_utc(ts: str) -> str:
    if not ts:
        return "—"
    return ts.replace("T", " ")[:16] + " UTC"


def _mode_label(mode: EvaluationMode) -> str:
    return "🟢 REAL API" if mode == EvaluationMode.REAL else "🧪 MOCK"


def _chart_model_label(model_id: str, mode: EvaluationMode, show_prefix: bool) -> str:
    if not show_prefix:
        return model_id
    prefix = "[REAL] " if mode == EvaluationMode.REAL else "[MOCK] "
    return f"{prefix}{model_id}"


store = get_store()

# ---------------------------------------------------------------------------
# Sidebar: Run Selection, Task Factory, Model Evaluation & Export
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📊 VisuBench AI")
    st.caption("Counterfactual Visual Task Factory • Independent OpenCV Verification")
    st.divider()

    runs = store.list_runs()
    run_options = {f"{r.run_id} ({r.verified_tasks} verified)": r.run_id for r in runs}

    selected_run_id: str | None = None
    if run_options:
        default_idx = 0
        if "active_run_id" in st.session_state:
            ids = list(run_options.values())
            if st.session_state["active_run_id"] in ids:
                default_idx = ids.index(st.session_state["active_run_id"])
        chosen_label = st.selectbox(
            "Active Benchmark Run",
            options=list(run_options.keys()),
            index=default_idx,
        )
        selected_run_id = run_options[chosen_label]
        st.session_state["active_run_id"] = selected_run_id
    else:
        st.info("No runs stored yet. Generate a suite below to begin.")

    st.divider()
    with st.expander("1. Generate & Verify Tasks", expanded=(selected_run_id is None)):
        gen_count = st.slider("Number of counterfactual pairs", min_value=6, max_value=48, value=24, step=3)
        gen_seed = st.number_input("Master Seed (reproducible)", min_value=1, max_value=99999, value=42, step=1)
        gen_name = st.text_input("Run Name", value=f"Bar-Chart Suite (seed={gen_seed})")
        gen_qtypes = st.multiselect(
            "Question Types",
            options=[q.value for q in QuestionType],
            default=[q.value for q in QuestionType],
        )
        if st.button("Generate & Verify Suite", type="primary", width="stretch"):
            if not gen_qtypes:
                st.error("Select at least one question type.")
            else:
                with st.spinner(f"Generating & OpenCV-verifying {gen_count} counterfactual pairs..."):
                    summary, _ = run_benchmark_generation(
                        num_tasks=int(gen_count),
                        seed=int(gen_seed),
                        name=gen_name,
                        question_types=[QuestionType(q) for q in gen_qtypes],
                        store=store,
                    )
                    st.session_state["active_run_id"] = summary.run_id
                st.success(f"Verified {summary.verified_tasks}/{summary.requested_tasks} tasks ({summary.verification_pass_rate:.0%}).")
                st.rerun()

    with st.expander("2. Real Gemini API Evaluation", expanded=True):
        gemini_key_ready = is_gemini_api_key_configured()
        if gemini_key_ready:
            st.success("`GEMINI_API_KEY` detected (from `.env` or environment).", icon="🟢")
        else:
            st.warning(
                "`GEMINI_API_KEY` not set. Add it to your gitignored `.env` file or export `GEMINI_API_KEY` before launching Streamlit.",
                icon="🔑",
            )

        gemini_model_id = st.selectbox(
            "Gemini Multimodal Model",
            options=list(SUPPORTED_GEMINI_MODELS),
            index=0,
        )

        if st.button("Test Gemini Connection", width="stretch"):
            with st.spinner(f"Testing connection to `{gemini_model_id}` via Google GenAI SDK..."):
                st.session_state["gemini_conn_test"] = test_gemini_connection(gemini_model_id).model_dump()

        conn_res = st.session_state.get("gemini_conn_test")
        if conn_res is not None:
            if conn_res["ok"]:
                st.success(conn_res["message"])
            else:
                st.error(f"[{conn_res.get('error_type', 'error')}] {conn_res['message']}")

        batch_mode = st.radio(
            "Evaluation Batch Size",
            options=["small_3", "full"],
            format_func=lambda x: (
                "Quick Smoke Test (3 pairs / 6 images)"
                if x == "small_3"
                else "Full Benchmark (All verified pairs)"
            ),
            index=0,
        )
        use_response_cache = st.checkbox(
            "Use SQLite response cache",
            value=True,
            help="Reuses cached Gemini responses from earlier runs (e.g., 3-pair smoke test pairs are not re-billed on full 24-pair runs).",
        )

        if st.button(
            "Run Real Gemini Evaluation",
            type="primary",
            width="stretch",
            disabled=(selected_run_id is None or not gemini_key_ready),
        ):
            assert selected_run_id is not None
            max_pairs_arg = 3 if batch_mode == "small_3" else None
            progress_bar = st.progress(0.0, text="Starting Gemini evaluation...")

            def _on_progress(done: int, total: int, mid: str, tid: str) -> None:
                progress_bar.progress(
                    min(1.0, done / max(total, 1)),
                    text=f"Evaluating {mid}: {done}/{total} pairs ({tid})",
                )

            try:
                adapter = GeminiAdapter(model_id=gemini_model_id)
                _, evaluated = run_benchmark_evaluation(
                    run_id=selected_run_id,
                    adapters=[adapter],
                    store=store,
                    use_cache=use_response_cache,
                    max_pairs=max_pairs_arg,
                    progress_callback=_on_progress,
                )
                progress_bar.empty()
                cache_hits = sum(
                    int(o.base_prediction.from_cache) + int(o.cf_prediction.from_cache)
                    for o in evaluated
                )
                st.success(
                    f"Real Gemini evaluation complete: `{gemini_model_id}` on {len(evaluated)} pairs "
                    f"({cache_hits} cached image calls)."
                )
                st.rerun()
            except ModelAPIError as exc:
                progress_bar.empty()
                st.error(f"Gemini API error (`{exc.error_type}`): {exc}")
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Evaluation failed: {exc}")

    with st.expander("3. Offline Mock Profiles (Simulated)", expanded=False):
        st.caption("Simulated baseline profiles for offline demos (always labeled MOCK).")
        mock_models = st.multiselect(
            "Mock Profiles",
            options=["mock-vlm-strong", "mock-vlm-prior-biased", "mock-vlm-fragile"],
            default=["mock-vlm-strong", "mock-vlm-prior-biased", "mock-vlm-fragile"],
        )
        if st.button("Run Mock Evaluation", width="stretch", disabled=(selected_run_id is None)):
            assert selected_run_id is not None
            if not mock_models:
                st.error("Select at least one mock profile.")
            else:
                adapters = [create_adapter(mid, provider="mock") for mid in mock_models]
                with st.spinner(f"Evaluating {len(adapters)} mock profile(s)..."):
                    run_benchmark_evaluation(
                        run_id=selected_run_id,
                        adapters=adapters,
                        store=store,
                    )
                st.success("Mock evaluation complete!")
                st.rerun()

    if selected_run_id is not None:
        st.divider()
        export_file = DATA_DIR / "exports" / f"{selected_run_id}_verified.jsonl"
        if not export_file.exists():
            store.export_verified_jsonl(selected_run_id, export_file)
        st.download_button(
            label="Export Verified Dataset (JSONL)",
            data=export_file.read_bytes(),
            file_name=export_file.name,
            mime="application/x-ndjson",
            width="stretch",
        )

# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.title("VisuBench AI — Counterfactual Visual Reasoning Benchmark")
st.caption(
    "Synthetic Bar-Chart Visual Task Factory • Strictly Isolated OpenCV Pixel Verification • Counterfactual Consistency & Visual Blindness Diagnostics"
)

if selected_run_id is None:
    st.warning("Generate a benchmark suite from the left sidebar to explore the workbench.")
    st.stop()

run_summary = store.get_run(selected_run_id)
assert run_summary is not None
all_pairs = store.get_task_pairs(selected_run_id, only_verified=False)
verified_pairs = [p for p in all_pairs if p.verification.passed]
all_outcomes = store.get_eval_outcomes(selected_run_id)

# Top KPI bar
real_metrics = [m for m in run_summary.metrics if m.evaluation_mode == EvaluationMode.REAL]
mock_metrics = [m for m in run_summary.metrics if m.evaluation_mode == EvaluationMode.MOCK]
kpi_pool = real_metrics if real_metrics else mock_metrics

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Verified Pairs", f"{run_summary.verified_tasks} / {run_summary.requested_tasks}")
kpi2.metric("CV Verification Pass", f"{run_summary.verification_pass_rate:.1%}", delta=f"{run_summary.rejected_tasks} rejected", delta_color="off")
kpi3.metric(
    "Models Evaluated",
    str(len(run_summary.metrics)),
    delta=f"{len(real_metrics)} REAL • {len(mock_metrics)} MOCK",
    delta_color="off",
)

if kpi_pool:
    best_m = max(kpi_pool, key=lambda m: m.pairwise_consistency)
    worst_blind = max(kpi_pool, key=lambda m: m.visual_blindness_rate)
    tag = "[REAL] " if best_m.evaluation_mode == EvaluationMode.REAL else "[MOCK] "
    kpi4.metric("Top Consistency", f"{best_m.pairwise_consistency:.1%}", delta=f"{tag}{best_m.model_id}", delta_color="off")
    kpi5.metric("Peak Visual Blindness", f"{worst_blind.visual_blindness_rate:.1%}", delta=f"{tag}{worst_blind.model_id}", delta_color="off")
else:
    kpi4.metric("Top Consistency", "—")
    kpi5.metric("Peak Visual Blindness", "—")

tab_overview, tab_weakness, tab_inspector, tab_corrupt = st.tabs(
    [
        "📈 Leaderboard & Counterfactual Metrics",
        "🔍 Weakness & Perturbation Diagnosis",
        "🧪 Counterfactual Pair & CV Proof Inspector",
        "🛡️ Independent Verifier Stress Test",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Overview & Leaderboard
# ---------------------------------------------------------------------------
with tab_overview:
    if not run_summary.metrics:
        st.info("No models evaluated for this run yet. Run a Real Gemini or Mock evaluation from the sidebar.")
    else:
        st.subheader("Model Leaderboard: Raw Accuracy vs. Counterfactual Robustness")

        default_view_idx = 0 if real_metrics else 1
        source_view = st.radio(
            "Evaluation Source Filter (REAL API vs. MOCK are never mixed silently)",
            options=["REAL API Only", "MOCK Only", "Compare Both (Explicitly Labeled)"],
            index=default_view_idx,
            horizontal=True,
        )

        if source_view == "REAL API Only":
            visible_metrics = real_metrics
        elif source_view == "MOCK Only":
            visible_metrics = mock_metrics
        else:
            visible_metrics = run_summary.metrics

        if source_view == "Compare Both (Explicitly Labeled)" and real_metrics and mock_metrics:
            st.warning(
                "Comparing **🟢 REAL API** evaluations alongside **🧪 MOCK** simulated baselines. "
                "Every row and chart bar is explicitly labeled with its evaluation mode and pair count."
            )
        elif source_view == "MOCK Only":
            st.info("Showing **🧪 MOCK** simulated offline profiles only. Configure `GEMINI_API_KEY` and run a Gemini evaluation in the sidebar to view real multimodal API results.")

        if not visible_metrics:
            st.info(
                "No **🟢 REAL API** evaluations recorded for this run yet. "
                "Set `GEMINI_API_KEY`, select a Gemini model in the sidebar, and start with a 3-pair smoke test."
            )
        else:
            sorted_metrics = sorted(
                visible_metrics, key=lambda x: x.pairwise_consistency, reverse=True
            )
            show_prefix = source_view == "Compare Both (Explicitly Labeled)"
            rows = []
            for m in sorted_metrics:
                rows.append(
                    {
                        "Model": m.model_id,
                        "Mode": _mode_label(m.evaluation_mode),
                        "Provider": m.provider,
                        "Evaluated At (UTC)": _format_utc(m.evaluated_at),
                        "Tasks (Pairs)": m.total_pairs,
                        "Base Acc (%)": round(m.base_accuracy * 100, 1),
                        "CF Acc (%)": round(m.cf_accuracy * 100, 1),
                        "Pairwise Consistency (%)": round(m.pairwise_consistency * 100, 1),
                        "Accuracy Drop (pp)": round(m.accuracy_drop * 100, 1),
                        "Visual Blindness (%)": round(m.visual_blindness_rate * 100, 1),
                        "Cond. Blindness (%)": round(m.conditional_blindness_rate * 100, 1),
                        "Fragile (%)": round(m.fragile_rate * 100, 1),
                        "Cache Hits": m.cache_hits,
                        "Avg Latency (ms)": m.avg_latency_ms,
                    }
                )
            df_lb = pd.DataFrame(rows)
            st.dataframe(df_lb, width="stretch", hide_index=True)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Base Accuracy vs. Counterfactual Consistency vs. Blindness (%)")
                chart_df = pd.DataFrame(
                    [
                        {
                            "Model": _chart_model_label(m.model_id, m.evaluation_mode, show_prefix),
                            "Base Acc (%)": round(m.base_accuracy * 100, 1),
                            "Pairwise Consistency (%)": round(m.pairwise_consistency * 100, 1),
                            "Visual Blindness (%)": round(m.visual_blindness_rate * 100, 1),
                        }
                        for m in sorted_metrics
                    ]
                ).set_index("Model")
                st.bar_chart(chart_df, stack=False)

            with c2:
                st.markdown("#### Pair Outcome Distribution (Counts)")
                bucket_df = pd.DataFrame(
                    [
                        {
                            "Model": _chart_model_label(m.model_id, m.evaluation_mode, show_prefix),
                            "Robust Pass": m.robust_pass_count,
                            "Visual Blindness": m.visual_blindness_count,
                            "Fragile": m.fragile_count,
                            "Total Failure": m.total_failure_count,
                        }
                        for m in sorted_metrics
                    ]
                ).set_index("Model")
                st.bar_chart(bucket_df, stack=True)

            st.markdown(
                "> **Why Counterfactual Consistency Matters:** A model can score high on Base Accuracy via priors or shortcuts, "
                "yet fail to update its answer when a single bar changes height (**Visual Blindness**). "
                "True visual reasoning requires getting **both** Base and Counterfactual correct (**Pairwise Consistency**)."
            )

            # Exportable professional benchmark reports (strictly separated: REAL API vs MOCK)
            st.divider()
            st.markdown("#### Export Professional Benchmark Report")
            st.caption(
                "Reports strictly separate **REAL API** evaluations from **MOCK** baselines — mock predictions are never included in a REAL API report."
            )
            exp_cols = st.columns(4)
            if real_metrics:
                real_md = generate_benchmark_report_markdown(
                    run=run_summary,
                    pairs=verified_pairs,
                    outcomes=all_outcomes,
                    evaluation_mode=EvaluationMode.REAL,
                )
                real_html = generate_benchmark_report_html(
                    run=run_summary,
                    pairs=verified_pairs,
                    outcomes=all_outcomes,
                    evaluation_mode=EvaluationMode.REAL,
                )
                exp_cols[0].download_button(
                    label="📄 REAL API Report (HTML)",
                    data=real_html.encode("utf-8"),
                    file_name=f"{run_summary.run_id}_real_report.html",
                    mime="text/html",
                    width="stretch",
                )
                exp_cols[1].download_button(
                    label="📝 REAL API Report (Markdown)",
                    data=real_md.encode("utf-8"),
                    file_name=f"{run_summary.run_id}_real_report.md",
                    mime="text/markdown",
                    width="stretch",
                )
            if mock_metrics:
                mock_md = generate_benchmark_report_markdown(
                    run=run_summary,
                    pairs=verified_pairs,
                    outcomes=all_outcomes,
                    evaluation_mode=EvaluationMode.MOCK,
                )
                mock_html = generate_benchmark_report_html(
                    run=run_summary,
                    pairs=verified_pairs,
                    outcomes=all_outcomes,
                    evaluation_mode=EvaluationMode.MOCK,
                )
                exp_cols[2].download_button(
                    label="🧪 MOCK Report (HTML)",
                    data=mock_html.encode("utf-8"),
                    file_name=f"{run_summary.run_id}_mock_report.html",
                    mime="text/html",
                    width="stretch",
                )
                exp_cols[3].download_button(
                    label="🧪 MOCK Report (Markdown)",
                    data=mock_md.encode("utf-8"),
                    file_name=f"{run_summary.run_id}_mock_report.md",
                    mime="text/markdown",
                    width="stretch",
                )

# ---------------------------------------------------------------------------
# TAB 2: Weakness & Perturbation Diagnosis
# ---------------------------------------------------------------------------
with tab_weakness:
    if not run_summary.metrics:
        st.info("Evaluate at least one model to inspect weakness breakdowns.")
    else:
        ordered_for_diag = sorted(
            run_summary.metrics,
            key=lambda x: (0 if x.evaluation_mode == EvaluationMode.REAL else 1, -x.pairwise_consistency),
        )
        diag_labels = {
            f"{_mode_label(m.evaluation_mode)} | {m.model_id} ({m.total_pairs} pairs)": m
            for m in ordered_for_diag
        }
        chosen_diag_label = st.selectbox("Select Model to Diagnose", options=list(diag_labels.keys()))
        m = diag_labels[chosen_diag_label]

        st.subheader(f"Diagnostic Findings — `{m.model_id}` ({_mode_label(m.evaluation_mode)})")
        st.caption(
            f"Provider: `{m.provider}` • Evaluated Pairs: **{m.total_pairs}** • "
            f"Base Acc: **{m.base_accuracy:.1%}** • Pairwise Consistency: **{m.pairwise_consistency:.1%}** • "
            f"Evaluated At: `{_format_utc(m.evaluated_at)}`"
        )
        for finding in m.weakness_findings:
            st.warning(finding)

        col_q, col_mut = st.columns(2)
        with col_q:
            st.markdown("#### Performance by Question Type")
            q_df = pd.DataFrame(
                [
                    {
                        "Question Type": r.key,
                        "Pairs": r.total_pairs,
                        "Base Acc (%)": round(r.base_accuracy * 100, 1),
                        "CF Acc (%)": round(r.cf_accuracy * 100, 1),
                        "Consistency (%)": round(r.pairwise_consistency * 100, 1),
                        "Visual Blindness (%)": round(r.visual_blindness_rate * 100, 1),
                    }
                    for r in m.by_question_type
                ]
            )
            st.dataframe(q_df, width="stretch", hide_index=True)
            if not q_df.empty:
                st.bar_chart(q_df.set_index("Question Type")[["Consistency (%)", "Visual Blindness (%)"]], stack=False)

        with col_mut:
            st.markdown("#### Vulnerability by Single-Bar Mutation Strategy")
            mut_df = pd.DataFrame(
                [
                    {
                        "Mutation Strategy": r.key,
                        "Pairs": r.total_pairs,
                        "Consistency (%)": round(r.pairwise_consistency * 100, 1),
                        "Visual Blindness (%)": round(r.visual_blindness_rate * 100, 1),
                    }
                    for r in m.by_mutation_strategy
                ]
            )
            st.dataframe(mut_df, width="stretch", hide_index=True)
            if not mut_df.empty:
                st.bar_chart(mut_df.set_index("Mutation Strategy")[["Consistency (%)", "Visual Blindness (%)"]], stack=False)

        if m.blindness_example_task_ids:
            st.markdown(
                f"**Visual Blindness Failure Pair IDs (`{m.model_id}`):** "
                + ", ".join(f"`{tid}`" for tid in m.blindness_example_task_ids)
                + " — inspect these directly below or in the **Counterfactual Pair & CV Proof Inspector** tab."
            )

        st.divider()
        failures = build_failure_evidence(
            outcomes=all_outcomes, pairs=verified_pairs, model_id=m.model_id
        )
        if failures:
            st.subheader(f"Visual Failure Evidence — `{m.model_id}` ({len(failures)} failure(s))")
            for idx, ev in enumerate(failures[:6], 1):
                px_delta = f"{ev.pixel_delta_px:+d}px" if ev.pixel_delta_px is not None else "N/A"
                with st.expander(
                    f"Failure #{idx}: {ev.task_id} | {ev.bucket.upper()} | {ev.question_type} / {ev.mutation_strategy} "
                    f"(GT: {ev.base_gt} → {ev.cf_gt} | Pred: {ev.base_pred} → {ev.cf_pred})",
                    expanded=(idx == 1),
                ):
                    st.error(ev.diagnosis)
                    st.markdown(
                        f"**Question:** {ev.prompt}  \n"
                        f"**Single-Bar Mutation:** `{ev.mutated_category}` ({ev.old_value:.0f} → {ev.new_value:.0f}, "
                        f"OpenCV measured `{px_delta}`)"
                    )
                    ev_df = pd.DataFrame(
                        [
                            {
                                "Variant": "Base",
                                "CV-Verified GT": ev.base_gt,
                                "Model Pred": ev.base_pred,
                                "Result": "✅ PASS" if ev.base_correct else "❌ FAIL",
                                "Model Reasoning": ev.base_reasoning,
                            },
                            {
                                "Variant": "Counterfactual",
                                "CV-Verified GT": ev.cf_gt,
                                "Model Pred": ev.cf_pred,
                                "Result": "✅ PASS" if ev.cf_correct else "❌ FAIL",
                                "Model Reasoning": ev.cf_reasoning,
                            },
                        ]
                    )
                    st.dataframe(ev_df, width="stretch", hide_index=True)
                    if ev.proof_image_path and Path(ev.proof_image_path).exists():
                        st.image(ev.proof_image_path, caption=f"OpenCV Proof & Pixel-Diff Isolation ({ev.task_id})", width="stretch")
            if len(failures) > 6:
                st.caption(f"Showing first 6 of {len(failures)} failures. Download the full HTML/Markdown report on Tab 1 for all {len(failures)} cases.")
        else:
            st.success(
                f"0 failures recorded for `{m.model_id}` across all {m.total_pairs} verified counterfactual pairs "
                f"(100.0% Pairwise Consistency, 0.0% Visual Blindness)."
            )
            hardest = build_hardest_pass_evidence(
                outcomes=all_outcomes, pairs=verified_pairs, model_id=m.model_id, limit=3
            )
            if hardest:
                st.subheader("Tightest Verified Counterfactual Flips (Audit Evidence)")
                for idx, ev in enumerate(hardest, 1):
                    px_delta = f"{ev.pixel_delta_px:+d}px" if ev.pixel_delta_px is not None else "N/A"
                    with st.expander(
                        f"Verified Flip #{idx}: {ev.task_id} | {ev.question_type} / {ev.mutation_strategy} "
                        f"(margins: base={ev.base_margin_px}px, cf={ev.cf_margin_px}px | {ev.base_pred} → {ev.cf_pred})",
                        expanded=(idx == 1),
                    ):
                        st.info(ev.diagnosis)
                        st.markdown(
                            f"**Base Reasoning:** {ev.base_reasoning}  \n"
                            f"**Counterfactual Reasoning:** {ev.cf_reasoning}"
                        )
                        if ev.proof_image_path and Path(ev.proof_image_path).exists():
                            st.image(ev.proof_image_path, caption=f"OpenCV Proof ({ev.task_id}, Δ={px_delta})", width="stretch")

# ---------------------------------------------------------------------------
# TAB 3: Counterfactual Pair & CV Proof Inspector
# ---------------------------------------------------------------------------
with tab_inspector:
    st.subheader("Counterfactual Pair & Independent OpenCV Proof Inspector")

    f1, f2, f3 = st.columns(3)
    with f1:
        filter_qtype = st.selectbox("Filter Question Type", options=["all", "maximum", "minimum", "comparison"])
    with f2:
        model_filter_opts = ["all"] + [m.model_id for m in run_summary.metrics]
        filter_model = st.selectbox("Filter by Model Outcome", options=model_filter_opts)
    with f3:
        bucket_opts = ["all"] + [b.value for b in PairOutcomeBucket]
        filter_bucket = st.selectbox("Outcome Bucket", options=bucket_opts, disabled=(filter_model == "all"))

    outcome_lookup = {(o.task_id, o.model_id): o for o in all_outcomes}

    filtered_pairs = []
    for p in all_pairs:
        if filter_qtype != "all" and p.question.question_type.value != filter_qtype:
            continue
        if filter_model != "all" and filter_bucket != "all":
            o = outcome_lookup.get((p.task_id, filter_model))
            if o is None or o.bucket.value != filter_bucket:
                continue
        filtered_pairs.append(p)

    if not filtered_pairs:
        st.info("No task pairs match the selected filters.")
    else:
        pair_labels = {
            f"{p.task_id} | {p.question.question_type.value.upper()} | {p.base_ground_truth} → {p.cf_ground_truth} ({p.verification.status.value})": p
            for p in filtered_pairs
        }
        selected_pair_label = st.selectbox(
            f"Select Task Pair ({len(filtered_pairs)} matching)",
            options=list(pair_labels.keys()),
        )
        pair = pair_labels[selected_pair_label]
        ver = pair.verification

        status_html = (
            '<span class="badge-pass">CV VERIFIED: PASSED</span>'
            if ver.passed
            else '<span class="badge-fail">CV VERIFIED: REJECTED</span>'
        )
        st.markdown(
            f"{status_html} &nbsp; **Task:** `{pair.task_id}` &nbsp; • &nbsp; "
            f"**Mutation:** `{pair.mutation.mutated_category}` ({pair.mutation.old_value:.0f} → {pair.mutation.new_value:.0f}, strategy=`{pair.mutation.strategy.value}`) &nbsp; • &nbsp; "
            f"**Ground Truth Flip:** `{pair.base_ground_truth}` → `{pair.cf_ground_truth}`",
            unsafe_allow_html=True,
        )
        st.info(f"**Question:** {pair.question.prompt}")

        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.markdown(f"**Base Image** — Ground Truth: `{pair.base_ground_truth}` (CV Derived: `{ver.independently_derived_base_answer or 'N/A'}`)")
            if Path(pair.base_image_path).exists():
                st.image(pair.base_image_path, width="stretch")
            else:
                st.error(f"Base image missing at `{pair.base_image_path}`.")
        with img_col2:
            st.markdown(f"**Counterfactual Image** — Ground Truth: `{pair.cf_ground_truth}` (CV Derived: `{ver.independently_derived_cf_answer or 'N/A'}`)")
            if Path(pair.cf_image_path).exists():
                st.image(pair.cf_image_path, width="stretch")
            else:
                st.error(f"Counterfactual image missing at `{pair.cf_image_path}`.")

        if ver.proof_image_path and Path(ver.proof_image_path).exists():
            st.markdown("#### Independent OpenCV Verification Proof (Zero-Metadata Pixel Extraction + Pixel-Diff Isolation)")
            st.image(ver.proof_image_path, width="stretch")

        # Model predictions for this pair
        pair_outcomes = [o for o in all_outcomes if o.task_id == pair.task_id]
        if pair_outcomes:
            st.markdown("#### Model Predictions on This Pair")
            pred_rows = []
            for o in sorted(
                pair_outcomes,
                key=lambda x: (0 if x.evaluation_mode == EvaluationMode.REAL else 1, x.model_id),
            ):
                parse_lbl = (
                    o.base_prediction.parse_method
                    if o.base_prediction.parse_method == o.cf_prediction.parse_method
                    else f"{o.base_prediction.parse_method} / {o.cf_prediction.parse_method}"
                )
                if o.evaluation_mode == EvaluationMode.MOCK:
                    cache_lbl = "🧪 Mock"
                elif o.base_prediction.from_cache and o.cf_prediction.from_cache:
                    cache_lbl = "⚡ Cached (2/2)"
                elif o.base_prediction.from_cache or o.cf_prediction.from_cache:
                    cache_lbl = "⚡ Partial (1/2)"
                else:
                    cache_lbl = "🌐 Live API"
                pred_rows.append(
                    {
                        "Model": o.model_id,
                        "Mode": _mode_label(o.evaluation_mode),
                        "Base Pred": o.base_prediction.normalized_answer or "UNPARSEABLE",
                        "Base OK": "✅" if o.base_prediction.is_correct else "❌",
                        "CF Pred": o.cf_prediction.normalized_answer or "UNPARSEABLE",
                        "CF OK": "✅" if o.cf_prediction.is_correct else "❌",
                        "Outcome Bucket": o.bucket.value,
                        "Source": cache_lbl,
                        "Parse Method": parse_lbl,
                        "Evaluated At (UTC)": _format_utc(o.evaluated_at),
                    }
                )
            st.dataframe(pd.DataFrame(pred_rows), width="stretch", hide_index=True)

        with st.expander("OpenCV Independent Verification Audit Details"):
            check_df = pd.DataFrame(
                [
                    {"Check": c.name, "Passed": "✅" if c.passed else "❌", "Detail": c.detail}
                    for c in ver.checks
                ]
            )
            st.dataframe(check_df, width="stretch", hide_index=True)

            if ver.base_bars and ver.cf_bars:
                px_rows = []
                for b, c in zip(ver.base_bars, ver.cf_bars):
                    px_rows.append(
                        {
                            "Category": b.category,
                            "Base Height (px)": b.height_px,
                            "CF Height (px)": c.height_px,
                            "Delta (px)": c.height_px - b.height_px,
                            "Baseline Y": b.bottom_y,
                        }
                    )
                st.markdown("**Independently Measured Pixel Bar Heights**")
                st.dataframe(pd.DataFrame(px_rows), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 4: Live Independent Verifier Stress Test
# ---------------------------------------------------------------------------
with tab_corrupt:
    st.subheader("Zero-Trust Verification Gate Stress Test")
    st.write(
        "Because the OpenCV verifier is **strictly isolated** from the generator's numeric metadata and derives answers "
        "purely from rendered PNG pixels, it catches flawed labels, non-minimal multi-bar mutations, and visual corruption."
    )

    c_mode = st.radio(
        "Select Corruption Scenario to Inject",
        options=["wrong_label", "two_bars_mutated", "visual_occlusion"],
        format_func=lambda x: {
            "wrong_label": "1. Wrong / Swapped Ground-Truth Label (images valid, claims corrupted)",
            "two_bars_mutated": "2. Non-Minimal Mutation (two bars altered instead of exactly one)",
            "visual_occlusion": "3. Corrupted Render (opaque occlusion erasing bars in counterfactual image)",
        }[x],
    )
    c_seed = st.number_input("Demo Seed", min_value=1, max_value=99999, value=999)

    if st.button("Inject Corruption & Run Independent OpenCV Verifier", type="primary"):
        with st.spinner("Rendering corrupted test case and running pixel-level verification..."):
            st.session_state["corrupt_demo_result"] = run_corrupt_task_verification_demo(
                seed=int(c_seed), corruption_mode=c_mode
            )

    res = st.session_state.get("corrupt_demo_result")
    if res is not None:
        rep = res["report"]
        if not rep["passed"]:
            st.error(
                f"VERIFICATION GATE REJECTED CORRUPTED TASK "
                f"(scenario={res['corruption_mode']}, status={rep['status'].upper()})"
            )
        else:
            st.warning("Unexpectedly passed verification!")

        cv_base_txt = rep["independently_derived_base_answer"] or "N/A (rejected at geometry gate)"
        cv_cf_txt = rep["independently_derived_cf_answer"] or "N/A (rejected at geometry gate)"
        st.markdown(
            f"**Claimed Answers:** Base=`{res['claimed_base_answer']}`, CF=`{res['claimed_cf_answer']}` | "
            f"**OpenCV Independently Derived:** Base=`{cv_base_txt}`, CF=`{cv_cf_txt}`"
        )
        for reason in rep["rejection_reasons"]:
            st.markdown(f"- ❌ **Rejection Reason:** {reason}")

        if rep.get("proof_image_path") and Path(rep["proof_image_path"]).exists():
            st.image(rep["proof_image_path"], width="stretch")
        else:
            ic1, ic2 = st.columns(2)
            if Path(res["base_image_path"]).exists():
                ic1.image(res["base_image_path"], caption="Base Image", width="stretch")
            if Path(res["cf_image_path"]).exists():
                ic2.image(res["cf_image_path"], caption="Corrupted Counterfactual Image", width="stretch")

        st.dataframe(
            pd.DataFrame(
                [{"Check": c["name"], "Passed": "✅" if c["passed"] else "❌", "Detail": c["detail"]} for c in rep["checks"]]
            ),
            width="stretch",
            hide_index=True,
        )
