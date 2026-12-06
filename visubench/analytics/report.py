"""Competition-quality exportable Markdown and self-contained HTML benchmark reports.

Strict separation guarantee:
Reports are generated for ONE evaluation mode at a time (EvaluationMode.REAL or
EvaluationMode.MOCK). Mock predictions are NEVER mixed into a REAL API report.
"""

from __future__ import annotations

import base64
import html
from datetime import datetime, timezone
from pathlib import Path

from visubench.analytics.diagnostics import (
    DiagnosticCaseEvidence,
    build_failure_evidence,
    build_hardest_pass_evidence,
)
from visubench.schemas import (
    BenchmarkRunSummary,
    CounterfactualTaskPair,
    EvaluationMode,
    ModelMetricsSummary,
    PairEvalOutcome,
)


def _select_mode_metrics(
    run: BenchmarkRunSummary,
    evaluation_mode: EvaluationMode,
    model_id: str | None = None,
) -> list[ModelMetricsSummary]:
    selected = [
        m
        for m in run.metrics
        if m.evaluation_mode == evaluation_mode
        and (model_id is None or m.model_id == model_id)
    ]
    selected.sort(key=lambda m: m.pairwise_consistency, reverse=True)
    return selected


def _fmt_utc(ts: str) -> str:
    return (ts.replace("T", " ")[:19] + " UTC") if ts else "N/A"


def _img_to_data_uri(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_benchmark_report_markdown(
    run: BenchmarkRunSummary,
    pairs: list[CounterfactualTaskPair],
    outcomes: list[PairEvalOutcome],
    evaluation_mode: EvaluationMode = EvaluationMode.REAL,
    model_id: str | None = None,
) -> str:
    """Generate a structured, publication-ready Markdown benchmark report."""
    metrics = _select_mode_metrics(run, evaluation_mode=evaluation_mode, model_id=model_id)
    if not metrics:
        raise ValueError(
            f"No {evaluation_mode.value.upper()} evaluation metrics found for run '{run.run_id}'"
            + (f" and model '{model_id}'." if model_id else ".")
        )

    mode_banner = (
        "REAL MULTIMODAL API EVALUATION (Zero Mock Data Included)"
        if evaluation_mode == EvaluationMode.REAL
        else "SIMULATED OFFLINE MOCK EVALUATION (Baseline Demo Profiles)"
    )
    q_types = sorted({p.question.question_type.value for p in pairs if p.verification.passed})
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: list[str] = [
        f"# VisuBench AI — Counterfactual Visual Reasoning Benchmark Report",
        "",
        f"> **Evaluation Mode:** `{mode_banner}`  ",
        f"> **Generated At:** `{generated_at}`",
        "",
        "---",
        "",
        "## 1. Evaluation Configuration & Verification Integrity",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Run ID | `{run.run_id}` |",
        f"| Benchmark Name | {run.name} |",
        f"| Master Seed | `{run.seed}` |",
        f"| Verified Counterfactual Pairs | **{run.verified_tasks} / {run.requested_tasks}** ({run.verification_pass_rate:.1%} OpenCV pass rate, {run.rejected_tasks} rejected) |",
        f"| Question Types | `{', '.join(q_types)}` |",
        "| Ground-Truth Verification | Strictly isolated OpenCV + NumPy pixel extraction & single-bar pixel-diff localization |",
        "| Counterfactual Design | Single-bar height mutation on identical fixed y-axis scale |",
        "",
        "## 2. Evaluated Models & Core Counterfactual Metrics",
        "",
        "| Model | Mode | Provider | Evaluated At (UTC) | Pairs | Base Acc | CF Acc | Pairwise Consistency | Acc Drop | Visual Blindness | Cond. Blindness | Fragile | Total Fail | Cache Hits | Avg Latency |",
        "| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for m in metrics:
        mode_tag = "REAL API" if m.evaluation_mode == EvaluationMode.REAL else "MOCK"
        lines.append(
            f"| `{m.model_id}` | **{mode_tag}** | `{m.provider}` | `{_fmt_utc(m.evaluated_at)}` | "
            f"{m.total_pairs} | {m.base_accuracy:.1%} | {m.cf_accuracy:.1%} | "
            f"**{m.pairwise_consistency:.1%}** | {m.accuracy_drop * 100:.1f} pp | "
            f"{m.visual_blindness_rate:.1%} | {m.conditional_blindness_rate:.1%} | "
            f"{m.fragile_rate:.1%} | {m.total_failure_rate:.1%} | {m.cache_hits} | {m.avg_latency_ms:.0f} ms |"
        )

    for m in metrics:
        mode_tag = "REAL API" if m.evaluation_mode == EvaluationMode.REAL else "MOCK"
        lines.extend(
            [
                "",
                "---",
                "",
                f"## 3. Detailed Diagnostics — `{m.model_id}` ({mode_tag})",
                "",
                "### Key Findings",
            ]
        )
        for finding in m.weakness_findings:
            lines.append(f"- {finding}")

        lines.extend(
            [
                "",
                "### Performance by Question Type",
                "",
                "| Question Type | Pairs | Base Acc | CF Acc | Pairwise Consistency | Visual Blindness |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in m.by_question_type:
            lines.append(
                f"| `{r.key}` | {r.total_pairs} | {r.base_accuracy:.1%} | {r.cf_accuracy:.1%} | "
                f"**{r.pairwise_consistency:.1%}** | {r.visual_blindness_rate:.1%} |"
            )

        lines.extend(
            [
                "",
                "### Perturbation Vulnerability (Single-Bar Mutation Strategy)",
                "",
                "| Mutation Strategy | Pairs | Base Acc | CF Acc | Pairwise Consistency | Visual Blindness |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in m.by_mutation_strategy:
            lines.append(
                f"| `{r.key}` | {r.total_pairs} | {r.base_accuracy:.1%} | {r.cf_accuracy:.1%} | "
                f"**{r.pairwise_consistency:.1%}** | {r.visual_blindness_rate:.1%} |"
            )

        failures = build_failure_evidence(outcomes=outcomes, pairs=pairs, model_id=m.model_id)
        lines.extend(["", "### Individual Failure Examples"])
        if failures:
            lines.append(
                f"Recorded **{len(failures)}** counterfactual failure(s) out of {m.total_pairs} verified pairs:"
            )
            for idx, ev in enumerate(failures, 1):
                px_delta = f"{ev.pixel_delta_px:+d}px" if ev.pixel_delta_px is not None else "N/A"
                lines.extend(
                    [
                        "",
                        f"#### Failure {idx}: `{ev.task_id}` — `{ev.bucket.upper()}` (`{ev.question_type}` / `{ev.mutation_strategy}`)",
                        f"- **Question:** {ev.prompt}",
                        f"- **Single-Bar Mutation:** `{ev.mutated_category}` ({ev.old_value:.0f} -> {ev.new_value:.0f}, OpenCV height delta `{px_delta}`)",
                        f"- **Base:** Verified GT=`{ev.base_gt}` | Predicted=`{ev.base_pred}` ({'PASS' if ev.base_correct else 'FAIL'}) — *\"{ev.base_reasoning}\"*",
                        f"- **Counterfactual:** Verified GT=`{ev.cf_gt}` | Predicted=`{ev.cf_pred}` ({'PASS' if ev.cf_correct else 'FAIL'}) — *\"{ev.cf_reasoning}\"*",
                        f"- **Diagnosis:** {ev.diagnosis}",
                        f"- **Visual Evidence Files:** Base=`{ev.base_image_path}` | CF=`{ev.cf_image_path}` | Proof=`{ev.proof_image_path or 'N/A'}`",
                    ]
                )
        else:
            lines.append(
                f"**0 failures recorded across all {m.total_pairs} verified counterfactual pairs** "
                "(100.0% Base Accuracy, 100.0% Counterfactual Accuracy, 100.0% Pairwise Consistency, 0.0% Visual Blindness)."
            )
            hardest = build_hardest_pass_evidence(outcomes=outcomes, pairs=pairs, model_id=m.model_id, limit=3)
            if hardest:
                lines.append("")
                lines.append("#### Tightest Verified Counterfactual Flips (Audit Evidence)")
                for idx, ev in enumerate(hardest, 1):
                    px_delta = f"{ev.pixel_delta_px:+d}px" if ev.pixel_delta_px is not None else "N/A"
                    lines.append(
                        f"{idx}. **`{ev.task_id}`** (`{ev.question_type}` / `{ev.mutation_strategy}`): "
                        f"`{ev.mutated_category}` shifted `{px_delta}` (margins: base={ev.base_margin_px}px, cf={ev.cf_margin_px}px); "
                        f"model cleanly flipped `{ev.base_pred}` -> `{ev.cf_pred}` matching OpenCV ground truth."
                    )

    return "\n".join(lines) + "\n"


def _render_evidence_card_html(ev: DiagnosticCaseEvidence, index: int, is_failure: bool) -> str:
    badge_bg = "#FEE2E2" if is_failure else "#DCFCE7"
    badge_fg = "#991B1B" if is_failure else "#166534"
    px_delta = f"{ev.pixel_delta_px:+d}px" if ev.pixel_delta_px is not None else "N/A"
    proof_uri = _img_to_data_uri(ev.proof_image_path)
    img_html = (
        f'<img src="{proof_uri}" alt="OpenCV Verification Proof for {html.escape(ev.task_id)}" '
        f'style="width:100%;border:1px solid #E5E7EB;border-radius:8px;margin-top:10px;" />'
        if proof_uri
        else ""
    )
    return f"""
    <div class="card">
      <div class="card-head">
        <span><strong>#{index} &middot; {html.escape(ev.task_id)}</strong> ({html.escape(ev.question_type)} / {html.escape(ev.mutation_strategy)})</span>
        <span class="pill" style="background:{badge_bg};color:{badge_fg};">{html.escape(ev.bucket.upper())}</span>
      </div>
      <p><strong>Question:</strong> {html.escape(ev.prompt)}</p>
      <p><strong>Single-Bar Mutation:</strong> <code>{html.escape(ev.mutated_category)}</code>
         ({ev.old_value:.0f} &rarr; {ev.new_value:.0f}, OpenCV height delta <code>{px_delta}</code>,
         margins: base={ev.base_margin_px}px / cf={ev.cf_margin_px}px)</p>
      <table class="mini">
        <thead><tr><th>Variant</th><th>CV-Verified GT</th><th>Model Prediction</th><th>Result</th><th>Model Reasoning</th></tr></thead>
        <tbody>
          <tr>
            <td>Base</td><td><code>{html.escape(ev.base_gt)}</code></td><td><code>{html.escape(ev.base_pred)}</code></td>
            <td>{'PASS' if ev.base_correct else 'FAIL'}</td><td>{html.escape(ev.base_reasoning)}</td>
          </tr>
          <tr>
            <td>Counterfactual</td><td><code>{html.escape(ev.cf_gt)}</code></td><td><code>{html.escape(ev.cf_pred)}</code></td>
            <td>{'PASS' if ev.cf_correct else 'FAIL'}</td><td>{html.escape(ev.cf_reasoning)}</td>
          </tr>
        </tbody>
      </table>
      <p class="diag"><strong>Diagnosis:</strong> {html.escape(ev.diagnosis)}</p>
      {img_html}
    </div>
    """


def generate_benchmark_report_html(
    run: BenchmarkRunSummary,
    pairs: list[CounterfactualTaskPair],
    outcomes: list[PairEvalOutcome],
    evaluation_mode: EvaluationMode = EvaluationMode.REAL,
    model_id: str | None = None,
) -> str:
    """Generate a self-contained HTML benchmark report with embedded OpenCV visual proofs."""
    metrics = _select_mode_metrics(run, evaluation_mode=evaluation_mode, model_id=model_id)
    if not metrics:
        raise ValueError(
            f"No {evaluation_mode.value.upper()} evaluation metrics found for run '{run.run_id}'"
            + (f" and model '{model_id}'." if model_id else ".")
        )

    is_real = evaluation_mode == EvaluationMode.REAL
    mode_badge = (
        '<span class="pill" style="background:#DCFCE7;color:#166534;">REAL MULTIMODAL API EVALUATION</span>'
        if is_real
        else '<span class="pill" style="background:#FEF3C7;color:#92400E;">SIMULATED MOCK EVALUATION</span>'
    )
    q_types = ", ".join(sorted({p.question.question_type.value for p in pairs if p.verification.passed}))
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lb_rows = []
    for m in metrics:
        lb_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(m.model_id)}</code></td>"
            f"<td><strong>{'REAL API' if m.evaluation_mode == EvaluationMode.REAL else 'MOCK'}</strong></td>"
            f"<td>{html.escape(m.provider)}</td>"
            f"<td>{html.escape(_fmt_utc(m.evaluated_at))}</td>"
            f"<td>{m.total_pairs}</td>"
            f"<td>{m.base_accuracy:.1%}</td>"
            f"<td>{m.cf_accuracy:.1%}</td>"
            f"<td><strong>{m.pairwise_consistency:.1%}</strong></td>"
            f"<td>{m.accuracy_drop * 100:.1f} pp</td>"
            f"<td>{m.visual_blindness_rate:.1%}</td>"
            f"<td>{m.conditional_blindness_rate:.1%}</td>"
            f"<td>{m.cache_hits}</td>"
            f"<td>{m.avg_latency_ms:.0f} ms</td>"
            f"</tr>"
        )

    model_sections: list[str] = []
    for m in metrics:
        findings_html = "".join(f"<li>{html.escape(f)}</li>" for f in m.weakness_findings)
        q_rows = "".join(
            f"<tr><td><code>{html.escape(r.key)}</code></td><td>{r.total_pairs}</td>"
            f"<td>{r.base_accuracy:.1%}</td><td>{r.cf_accuracy:.1%}</td>"
            f"<td><strong>{r.pairwise_consistency:.1%}</strong></td>"
            f"<td>{r.visual_blindness_rate:.1%}</td></tr>"
            for r in m.by_question_type
        )
        mut_rows = "".join(
            f"<tr><td><code>{html.escape(r.key)}</code></td><td>{r.total_pairs}</td>"
            f"<td>{r.base_accuracy:.1%}</td><td>{r.cf_accuracy:.1%}</td>"
            f"<td><strong>{r.pairwise_consistency:.1%}</strong></td>"
            f"<td>{r.visual_blindness_rate:.1%}</td></tr>"
            for r in m.by_mutation_strategy
        )

        failures = build_failure_evidence(outcomes=outcomes, pairs=pairs, model_id=m.model_id)
        if failures:
            ev_header = f"<h3>Individual Failure Examples ({len(failures)} recorded)</h3>"
            ev_cards = "".join(
                _render_evidence_card_html(ev, i, is_failure=True)
                for i, ev in enumerate(failures, 1)
            )
        else:
            hardest = build_hardest_pass_evidence(outcomes=outcomes, pairs=pairs, model_id=m.model_id, limit=3)
            ev_header = (
                f"<h3>Individual Failure Examples</h3>"
                f"<p class='ok-box'><strong>0 failures recorded across all {m.total_pairs} verified counterfactual pairs</strong> "
                f"(100.0% Pairwise Consistency, 0.0% Visual Blindness). Below are the tightest visual-margin counterfactual flips verified with OpenCV proofs:</p>"
            )
            ev_cards = "".join(
                _render_evidence_card_html(ev, i, is_failure=False)
                for i, ev in enumerate(hardest, 1)
            )

        model_sections.append(
            f"""
            <section class="model-section">
              <h2>Model Diagnostics: <code>{html.escape(m.model_id)}</code></h2>
              <ul>{findings_html}</ul>
              <div class="grid2">
                <div>
                  <h3>Performance by Question Type</h3>
                  <table>
                    <thead><tr><th>Question Type</th><th>Pairs</th><th>Base Acc</th><th>CF Acc</th><th>Consistency</th><th>Blindness</th></tr></thead>
                    <tbody>{q_rows}</tbody>
                  </table>
                </div>
                <div>
                  <h3>Perturbation Vulnerability</h3>
                  <table>
                    <thead><tr><th>Mutation Strategy</th><th>Pairs</th><th>Base Acc</th><th>CF Acc</th><th>Consistency</th><th>Blindness</th></tr></thead>
                    <tbody>{mut_rows}</tbody>
                  </table>
                </div>
              </div>
              {ev_header}
              {ev_cards}
            </section>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>VisuBench AI Report — {html.escape(run.run_id)} ({evaluation_mode.value.upper()})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #111827; background: #F9FAFB; margin: 0; padding: 32px; line-height: 1.5; }}
  .container {{ max-width: 1120px; margin: 0 auto; background: #FFFFFF; padding: 36px; border-radius: 12px; box-shadow: 0 2px 12px rgba(0,0,0,0.06); }}
  h1 {{ margin-top: 0; font-size: 1.8rem; }}
  h2 {{ border-bottom: 2px solid #E5E7EB; padding-bottom: 6px; margin-top: 32px; font-size: 1.25rem; }}
  h3 {{ margin-top: 20px; font-size: 1.05rem; color: #1F2937; }}
  .meta {{ color: #4B5563; font-size: 0.92rem; margin-bottom: 18px; }}
  .pill {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.78rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 0.88rem; }}
  th, td {{ border: 1px solid #E5E7EB; padding: 8px 10px; text-align: left; }}
  th {{ background: #F3F4F6; font-weight: 600; }}
  code {{ background: #F3F4F6; padding: 1px 5px; border-radius: 4px; font-size: 0.88em; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .card {{ border: 1px solid #E5E7EB; border-radius: 10px; padding: 16px; margin: 14px 0; background: #FCFCFD; page-break-inside: avoid; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
  .diag {{ background: #FEFCE8; border-left: 4px solid #CA8A04; padding: 8px 12px; border-radius: 4px; }}
  .ok-box {{ background: #F0FDF4; border-left: 4px solid #16A34A; padding: 10px 14px; border-radius: 4px; }}
  @media print {{ body {{ background: #FFF; padding: 0; }} .container {{ box-shadow: none; padding: 16px; }} }}
</style>
</head>
<body>
<div class="container">
  <h1>VisuBench AI &mdash; Counterfactual Visual Reasoning Benchmark Report</h1>
  <div class="meta">
    {mode_badge} &nbsp;&middot;&nbsp; Generated: <code>{generated_at}</code> &nbsp;&middot;&nbsp; Run: <code>{html.escape(run.run_id)}</code>
  </div>

  <h2>1. Evaluation Configuration &amp; Independent Verification</h2>
  <table>
    <tbody>
      <tr><th>Run ID</th><td><code>{html.escape(run.run_id)}</code></td><th>Benchmark Name</th><td>{html.escape(run.name)}</td></tr>
      <tr><th>Master Seed</th><td><code>{run.seed}</code></td><th>Question Types</th><td><code>{html.escape(q_types)}</code></td></tr>
      <tr><th>Verified Pairs</th><td><strong>{run.verified_tasks} / {run.requested_tasks}</strong> ({run.verification_pass_rate:.1%} pass, {run.rejected_tasks} rejected)</td><th>Verification Gate</th><td>Isolated OpenCV + NumPy pixel extraction &amp; single-bar pixel-diff localization</td></tr>
    </tbody>
  </table>

  <h2>2. Evaluated Models &amp; Core Metrics</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Mode</th><th>Provider</th><th>Evaluated At</th><th>Pairs</th>
        <th>Base Acc</th><th>CF Acc</th><th>Consistency</th><th>Acc Drop</th>
        <th>Blindness</th><th>Cond. Blind</th><th>Cache</th><th>Latency</th>
      </tr>
    </thead>
    <tbody>{"".join(lb_rows)}</tbody>
  </table>

  {"".join(model_sections)}
</div>
</body>
</html>
"""

