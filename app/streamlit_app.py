"""VisuBench AI — Visual AI Evaluation Platform (Streamlit Entry Point)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.pages_views import (
    render_about,
    render_ai_performance,
    render_discover_weaknesses,
    render_overview,
    render_run_evaluation,
    render_visual_verification,
)
from app.ui_theme import inject_theme
from visubench.config import DATA_DIR
from visubench.storage.db import VisuBenchStore

st.set_page_config(
    page_title="VisuBench AI — Visual AI Evaluation Platform",
    page_icon="V",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()


@st.cache_resource
def get_store() -> VisuBenchStore:
    return VisuBenchStore()


store = get_store()

NAV_PAGES = [
    "Overview",
    "Run Evaluation",
    "Visual Verification",
    "AI Performance",
    "Discover AI Weaknesses",
    "About VisuBench",
]

if "_pending_nav_page" in st.session_state:
    pending = st.session_state.pop("_pending_nav_page")
    if pending in NAV_PAGES:
        st.session_state["nav_page"] = pending

if "nav_page" not in st.session_state or st.session_state["nav_page"] not in NAV_PAGES:
    st.session_state["nav_page"] = "Overview"


def _build_unique_run_options(runs, is_expert: bool) -> dict[str, str]:
    """Build collision-free dropdown labels even when multiple suites share a name."""
    options: dict[str, str] = {}
    seen_base: dict[str, int] = {}
    for r in runs:
        base = (
            f"{r.run_id} ({r.verified_tasks} verified)"
            if is_expert
            else f"{r.name} ({r.verified_tasks} verified)"
        )
        seen_base[base] = seen_base.get(base, 0) + 1

    for r in runs:
        base = (
            f"{r.run_id} ({r.verified_tasks} verified)"
            if is_expert
            else f"{r.name} ({r.verified_tasks} verified)"
        )
        label = f"{base} [{r.run_id[-6:]}]" if seen_base[base] > 1 else base
        options[label] = r.run_id
    return options


# ---------------------------------------------------------------------------
# Sidebar: Clean Navigation + Simple / Expert Switch + Active Suite Selector
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="vb-brand">
            <div class="vb-brand-title"><span class="vb-brand-dot"></span>VisuBench AI</div>
            <div class="vb-brand-sub">Visual AI Evaluation Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mode_choice = st.radio(
        "Experience Mode",
        options=["Simple Mode", "Expert Mode"],
        index=0,
        horizontal=True,
        help="Simple Mode uses plain English for demos and judges. Expert Mode exposes OpenCV audit logs, pixel telemetry, custom models, and exports.",
    )
    is_expert = mode_choice == "Expert Mode"

    st.divider()

    selected_page = st.radio(
        "Navigation",
        options=NAV_PAGES,
        key="nav_page",
        label_visibility="collapsed",
    )

    st.divider()

    runs = store.list_runs()
    run_options = _build_unique_run_options(runs, is_expert=is_expert)

    selected_run_id: str | None = None
    if run_options:
        default_idx = 0
        if "active_run_id" in st.session_state:
            ids = list(run_options.values())
            if st.session_state["active_run_id"] in ids:
                default_idx = ids.index(st.session_state["active_run_id"])
        chosen_run_lbl = st.selectbox(
            "Challenge Suite",
            options=list(run_options.keys()),
            index=default_idx,
        )
        selected_run_id = run_options[chosen_run_lbl]
        st.session_state["active_run_id"] = selected_run_id
    else:
        st.caption("No benchmark suites found yet. Create a starter suite from Overview or Run Evaluation.")

    # Expert Mode sidebar tools (dataset export + SQLite run telemetry)
    if is_expert and selected_run_id is not None:
        st.divider()
        st.caption(f"SQLite Run ID: `{selected_run_id}`")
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
# Load active run data from SQLite
# ---------------------------------------------------------------------------
run_summary = store.get_run(selected_run_id) if selected_run_id else None
all_pairs = store.get_task_pairs(selected_run_id, only_verified=False) if selected_run_id else []
all_outcomes = store.get_eval_outcomes(selected_run_id) if selected_run_id else []

# ---------------------------------------------------------------------------
# Render selected section
# ---------------------------------------------------------------------------
if selected_page == "Overview":
    render_overview(store=store, run=run_summary, pairs=all_pairs, is_expert=is_expert)
elif selected_page == "Run Evaluation":
    render_run_evaluation(store=store, run=run_summary, pairs=all_pairs, is_expert=is_expert)
elif selected_page == "Visual Verification":
    render_visual_verification(run=run_summary, pairs=all_pairs, outcomes=all_outcomes, is_expert=is_expert)
elif selected_page == "AI Performance":
    render_ai_performance(run=run_summary, pairs=all_pairs, outcomes=all_outcomes, is_expert=is_expert)
elif selected_page == "Discover AI Weaknesses":
    render_discover_weaknesses(run=run_summary, pairs=all_pairs, outcomes=all_outcomes, is_expert=is_expert)
else:
    render_about(is_expert=is_expert)
