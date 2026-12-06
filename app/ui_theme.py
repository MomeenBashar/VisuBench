"""Restrained, high-contrast, responsive light-mode SaaS design system for VisuBench AI."""

from __future__ import annotations

import html

import streamlit as st

SAAS_CSS = """
<style>
/* ==========================================================================
   Force consistent high-contrast light surface tokens (overrides dark cache)
   ========================================================================== */
:root {
    color-scheme: light;
    --vb-bg: #F8FAFC;
    --vb-surface: #FFFFFF;
    --vb-border: #CBD5E1;
    --vb-border-subtle: #E2E8F0;
    --vb-text: #0F172A;
    --vb-text-secondary: #334155;
    --vb-text-muted: #475569;
    --vb-primary: #4338CA;
    --vb-primary-hover: #3730A3;
    --vb-primary-soft: #EEF2FF;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--vb-bg) !important;
    color: var(--vb-text) !important;
    overflow-x: hidden;
}

header[data-testid="stHeader"] {
    background-color: var(--vb-bg) !important;
    color: var(--vb-text) !important;
}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg {
    color: var(--vb-text) !important;
    fill: var(--vb-text) !important;
}

.block-container {
    max-width: 1200px;
    padding-top: 1.75rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background-color: var(--vb-surface) !important;
    border-right: 1px solid var(--vb-border-subtle);
    color: var(--vb-text) !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem;
}

/* ==========================================================================
   High-contrast typography & native widget text
   ========================================================================== */
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
    color: var(--vb-text) !important;
    letter-spacing: -0.02em;
    font-weight: 700;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: var(--vb-text-secondary);
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: var(--vb-text-muted) !important;
}

/* Form labels, radio labels, checkbox labels, slider labels */
label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
div[role="radiogroup"] label,
div[role="radiogroup"] label p,
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p {
    color: var(--vb-text) !important;
    opacity: 1 !important;
}

/* ==========================================================================
   Buttons — crisp contrast for Primary, Secondary, Download, and Disabled
   ========================================================================== */
.stButton > button,
.stDownloadButton > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    min-height: 40px;
    padding: 0.45rem 1rem !important;
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

/* Primary buttons: deep indigo background + pure white text */
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background-color: var(--vb-primary) !important;
    border: 1px solid var(--vb-primary) !important;
    color: #FFFFFF !important;
}
.stButton > button[kind="primary"] *,
.stButton > button[data-testid="stBaseButton-primary"] * {
    color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--vb-primary-hover) !important;
    border-color: var(--vb-primary-hover) !important;
    color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:disabled,
.stButton > button[data-testid="stBaseButton-primary"]:disabled {
    background-color: #CBD5E1 !important;
    border-color: #CBD5E1 !important;
    color: #475569 !important;
    opacity: 1 !important;
}
.stButton > button[kind="primary"]:disabled *,
.stButton > button[data-testid="stBaseButton-primary"]:disabled * {
    color: #475569 !important;
}

/* Secondary & download buttons: crisp white surface + visible slate border + dark ink */
.stButton > button[kind="secondary"],
.stButton > button[data-testid="stBaseButton-secondary"],
.stDownloadButton > button {
    background-color: #FFFFFF !important;
    border: 1.5px solid #94A3B8 !important;
    color: #0F172A !important;
}
.stButton > button[kind="secondary"] *,
.stButton > button[data-testid="stBaseButton-secondary"] *,
.stDownloadButton > button * {
    color: #0F172A !important;
}
.stButton > button[kind="secondary"]:hover,
.stButton > button[data-testid="stBaseButton-secondary"]:hover,
.stDownloadButton > button:hover {
    background-color: var(--vb-primary-soft) !important;
    border-color: var(--vb-primary) !important;
    color: var(--vb-primary-hover) !important;
}
.stButton > button[kind="secondary"]:hover *,
.stButton > button[data-testid="stBaseButton-secondary"]:hover *,
.stDownloadButton > button:hover * {
    color: var(--vb-primary-hover) !important;
}
.stButton > button[kind="secondary"]:disabled,
.stButton > button[data-testid="stBaseButton-secondary"]:disabled,
.stDownloadButton > button:disabled {
    background-color: #F1F5F9 !important;
    border-color: #CBD5E1 !important;
    color: #64748B !important;
    opacity: 1 !important;
}
.stButton > button[kind="secondary"]:disabled *,
.stButton > button[data-testid="stBaseButton-secondary"]:disabled *,
.stDownloadButton > button:disabled * {
    color: #64748B !important;
}

/* ==========================================================================
   Inputs, Selectboxes, Multiselects, Expanders & Alerts (Light Surface Lock)
   ========================================================================== */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="base-input"] {
    background-color: #FFFFFF !important;
    border-color: #94A3B8 !important;
    color: #0F172A !important;
}
[data-baseweb="select"] span,
[data-baseweb="select"] input,
[data-baseweb="input"] input,
[data-baseweb="base-input"] input {
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
}
[data-baseweb="select"] svg {
    fill: #334155 !important;
    color: #334155 !important;
}
[data-baseweb="tag"] {
    background-color: #EEF2FF !important;
    color: #312E81 !important;
    border: 1px solid #C7D2FE !important;
}
[data-baseweb="tag"] span,
[data-baseweb="tag"] svg {
    color: #312E81 !important;
    fill: #312E81 !important;
}

/* Dropdown popovers */
[data-baseweb="popover"],
[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
}
li[role="option"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
}
li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background-color: #EEF2FF !important;
    color: #312E81 !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary svg {
    color: #0F172A !important;
    fill: #0F172A !important;
}

/* Alerts (info / success / warning / error) */
[data-testid="stAlert"] {
    border-radius: 10px !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] li,
[data-testid="stAlert"] strong {
    color: #0F172A !important;
}

/* Code spans */
code {
    background-color: #F1F5F9 !important;
    color: #1E293B !important;
    border: 1px solid #E2E8F0;
    padding: 1px 5px;
    border-radius: 4px;
}

/* Media & tables overflow guard */
img, [data-testid="stImage"] img {
    max-width: 100% !important;
    height: auto !important;
}
[data-testid="stDataFrame"] {
    max-width: 100%;
    overflow-x: auto;
}

/* ==========================================================================
   Custom VisuBench Layout Components
   ========================================================================== */
.vb-brand {
    padding: 0.2rem 0 0.7rem 0;
}
.vb-brand-title {
    font-size: 1.24rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.03em;
    display: flex;
    align-items: center;
    gap: 8px;
}
.vb-brand-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 2px;
    background: #4338CA;
    flex-shrink: 0;
}
.vb-brand-sub {
    font-size: 0.80rem;
    color: #475569;
    margin-top: 2px;
}

.vb-hero {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 14px;
    padding: 1.85rem 2.1rem;
    margin-bottom: 1.15rem;
}
.vb-eyebrow {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #3730A3;
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 0.75rem;
}
.vb-hero-title {
    font-size: 2.05rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.18;
    letter-spacing: -0.03em;
    margin: 0 0 0.65rem 0;
}
.vb-hero-sub {
    font-size: 1.02rem;
    color: #334155;
    line-height: 1.6;
    max-width: 740px;
    margin: 0;
}

.vb-card {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 12px;
    padding: 1.15rem 1.35rem;
    margin-bottom: 1rem;
    color: #0F172A;
}
.vb-empty {
    background: #FFFFFF;
    border: 1.5px dashed #94A3B8;
    border-radius: 12px;
    padding: 1.5rem 1.6rem;
    margin: 0.5rem 0 1rem 0;
}
.vb-empty-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.35rem 0;
}
.vb-empty-desc {
    font-size: 0.90rem;
    color: #334155;
    margin: 0;
    line-height: 1.5;
}

.vb-stat {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    height: 100%;
}
.vb-stat-label {
    font-size: 0.74rem;
    font-weight: 700;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.3rem;
}
.vb-stat-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
    letter-spacing: -0.02em;
}
.vb-stat-note {
    font-size: 0.80rem;
    color: #475569;
    margin-top: 0.25rem;
    word-break: break-word;
}

.vb-step {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 12px;
    padding: 1.05rem 1.15rem;
    height: 100%;
}
.vb-step-num {
    display: inline-block;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #3730A3;
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    padding: 3px 8px;
    border-radius: 6px;
    margin-bottom: 0.5rem;
}
.vb-step-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.3rem;
}
.vb-step-desc {
    font-size: 0.86rem;
    color: #334155;
    line-height: 1.5;
    margin: 0;
}

.vb-pill {
    display: inline-flex;
    align-items: center;
    padding: 3px 10px;
    border-radius: 6px;
    font-weight: 700;
    font-size: 0.74rem;
    letter-spacing: 0.03em;
    white-space: nowrap;
}
.vb-pill-pass { background: #DCFCE7; color: #14532D; border: 1px solid #86EFAC; }
.vb-pill-reject { background: #FEE2E2; color: #7F1D1D; border: 1px solid #FCA5A5; }
.vb-pill-real { background: #DBEAFE; color: #1E3A8A; border: 1px solid #93C5FD; }
.vb-pill-mock { background: #FEF3C7; color: #78350F; border: 1px solid #FCD34D; }
.vb-pill-indigo { background: #EEF2FF; color: #312E81; border: 1px solid #C7D2FE; }
.vb-pill-neutral { background: #E2E8F0; color: #0F172A; border: 1px solid #CBD5E1; }

.vb-page-header {
    margin-bottom: 1.15rem;
}
.vb-page-title {
    font-size: 1.58rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.025em;
    margin: 0 0 0.25rem 0;
}
.vb-page-desc {
    font-size: 0.94rem;
    color: #334155;
    margin: 0;
    max-width: 820px;
    line-height: 1.55;
}

.vb-metric-info {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #4338CA;
    border-radius: 10px;
    padding: 0.9rem 1rem;
    height: 100%;
}
.vb-metric-info-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.22rem;
}
.vb-metric-info-sub {
    font-size: 0.80rem;
    color: #334155;
    line-height: 1.45;
    margin: 0;
}

.vb-img-head {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-bottom: none;
    border-radius: 10px 10px 0 0;
    padding: 0.65rem 0.95rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}
.vb-img-title {
    font-weight: 700;
    font-size: 0.90rem;
    color: #0F172A;
}

/* ==========================================================================
   Responsive Breakpoints: Tablet (<= 1024px) & Mobile (<= 640px)
   ========================================================================== */
@media (max-width: 1024px) {
    .block-container {
        padding-left: 1.15rem !important;
        padding-right: 1.15rem !important;
        padding-top: 1.25rem !important;
    }
    .vb-hero {
        padding: 1.45rem 1.5rem;
    }
    .vb-hero-title {
        font-size: 1.7rem;
    }
    .stButton > button, .stDownloadButton > button {
        min-height: 44px;
    }
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.75rem !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 240px;
        flex: 1 1 45% !important;
    }
}

@media (max-width: 640px) {
    .block-container {
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
        padding-top: 1rem !important;
    }
    .vb-hero {
        padding: 1.2rem 1.15rem;
        border-radius: 12px;
    }
    .vb-hero-title {
        font-size: 1.4rem;
    }
    .vb-hero-sub {
        font-size: 0.93rem;
    }
    .vb-page-title {
        font-size: 1.32rem;
    }
    .vb-card, .vb-stat, .vb-step, .vb-metric-info {
        padding: 0.9rem 1rem;
    }
    .vb-stat-value {
        font-size: 1.35rem;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    .stButton > button, .stDownloadButton > button {
        min-height: 46px;
        width: 100% !important;
    }
    div[role="radiogroup"] label {
        min-height: 38px;
        display: flex;
        align-items: center;
    }
}
</style>
"""


def inject_theme() -> None:
    """Inject the high-contrast, responsive VisuBench AI SaaS light-mode stylesheet."""
    st.markdown(SAAS_CSS, unsafe_allow_html=True)


def render_page_header(title: str, description: str, eyebrow: str | None = None) -> None:
    eyebrow_html = f'<div class="vb-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    st.markdown(
        f"""
        <div class="vb-page-header">
            {eyebrow_html}
            <h1 class="vb-page-title">{html.escape(title)}</h1>
            <p class="vb-page-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_card(label: str, value: str, note: str = "") -> None:
    note_html = f'<div class="vb-stat-note">{html.escape(note)}</div>' if note else ""
    st.markdown(
        f"""
        <div class="vb-stat">
            <div class="vb-stat-label">{html.escape(label)}</div>
            <div class="vb-stat-value">{html.escape(value)}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="vb-empty">
            <div class="vb-empty-title">{html.escape(title)}</div>
            <p class="vb-empty-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def pill_html(text: str, variant: str = "neutral") -> str:
    return f'<span class="vb-pill vb-pill-{variant}">{html.escape(text)}</span>'
