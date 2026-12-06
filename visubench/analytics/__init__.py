"""Counterfactual evaluation analytics, failure evidence, and exportable reports."""

from visubench.analytics.diagnostics import (
    DiagnosticCaseEvidence,
    build_failure_evidence,
    build_hardest_pass_evidence,
)
from visubench.analytics.metrics import compute_model_metrics
from visubench.analytics.report import (
    generate_benchmark_report_html,
    generate_benchmark_report_markdown,
)

__all__ = [
    "DiagnosticCaseEvidence",
    "build_failure_evidence",
    "build_hardest_pass_evidence",
    "compute_model_metrics",
    "generate_benchmark_report_html",
    "generate_benchmark_report_markdown",
]
