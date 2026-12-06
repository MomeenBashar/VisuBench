"""Counterfactual consistency, visual blindness, and weakness diagnostics."""

from __future__ import annotations

from collections import defaultdict

from visubench.schemas import (
    CategoryBreakdown,
    ModelMetricsSummary,
    PairEvalOutcome,
    PairOutcomeBucket,
)


def _safe_rate(num: int, den: int) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def _compute_breakdown(
    outcomes: list[PairEvalOutcome],
    key_fn,
) -> list[CategoryBreakdown]:
    groups: dict[str, list[PairEvalOutcome]] = defaultdict(list)
    for o in outcomes:
        groups[key_fn(o)].append(o)

    rows: list[CategoryBreakdown] = []
    for key in sorted(groups.keys()):
        items = groups[key]
        n = len(items)
        base_ok = sum(1 for x in items if x.base_prediction.is_correct)
        cf_ok = sum(1 for x in items if x.cf_prediction.is_correct)
        robust = sum(1 for x in items if x.bucket == PairOutcomeBucket.ROBUST_PASS)
        flipped = [x for x in items if x.answer_flipped_in_gt]
        blind = sum(1 for x in flipped if x.bucket == PairOutcomeBucket.VISUAL_BLINDNESS)
        rows.append(
            CategoryBreakdown(
                key=key,
                total_pairs=n,
                base_accuracy=_safe_rate(base_ok, n),
                cf_accuracy=_safe_rate(cf_ok, n),
                pairwise_consistency=_safe_rate(robust, n),
                visual_blindness_rate=_safe_rate(blind, len(flipped)),
            )
        )
    return rows


def _generate_weakness_findings(
    model_id: str,
    base_acc: float,
    consistency: float,
    blindness: float,
    cond_blindness: float,
    by_qtype: list[CategoryBreakdown],
    by_mut: list[CategoryBreakdown],
) -> list[str]:
    findings: list[str] = []

    drop = round((base_acc - consistency) * 100, 1)
    if drop >= 15.0:
        findings.append(
            f"Severe counterfactual drop: pairwise consistency ({consistency:.1%}) lags base accuracy ({base_acc:.1%}) by {drop:.1f} percentage points."
        )
    elif drop >= 5.0:
        findings.append(
            f"Moderate counterfactual drop: pairwise consistency ({consistency:.1%}) trails base accuracy ({base_acc:.1%}) by {drop:.1f} percentage points."
        )
    else:
        findings.append(
            f"Strong counterfactual stability: pairwise consistency ({consistency:.1%}) closely tracks base accuracy ({base_acc:.1%})."
        )

    if blindness >= 0.30:
        findings.append(
            f"High visual blindness detected ({blindness:.1%} of flipped pairs kept the identical answer; {cond_blindness:.1%} conditional on getting Base right), indicating shortcut/prior bias."
        )
    elif blindness >= 0.12:
        findings.append(
            f"Notable visual blindness ({blindness:.1%} unchanged answers after single-bar ground-truth flips)."
        )

    if by_qtype:
        weakest_q = min(by_qtype, key=lambda r: r.pairwise_consistency)
        strongest_q = max(by_qtype, key=lambda r: r.pairwise_consistency)
        if weakest_q.key != strongest_q.key:
            findings.append(
                f"Weakest reasoning type: '{weakest_q.key}' (consistency {weakest_q.pairwise_consistency:.1%}, blindness {weakest_q.visual_blindness_rate:.1%}) vs strongest '{strongest_q.key}' ({strongest_q.pairwise_consistency:.1%})."
            )

    if by_mut:
        worst_mut = max(by_mut, key=lambda r: r.visual_blindness_rate)
        if worst_mut.visual_blindness_rate > 0:
            findings.append(
                f"Highest perturbation vulnerability: '{worst_mut.key}' edits triggered {worst_mut.visual_blindness_rate:.1%} visual blindness across {worst_mut.total_pairs} pairs."
            )

    return findings


def compute_model_metrics(outcomes: list[PairEvalOutcome]) -> ModelMetricsSummary:
    """Compute comprehensive accuracy, consistency, and visual blindness metrics for one model."""
    if not outcomes:
        raise ValueError("Cannot compute metrics from empty outcomes list.")

    model_id = outcomes[0].model_id
    provider = outcomes[0].base_prediction.provider
    evaluation_mode = outcomes[0].evaluation_mode
    latest_evaluated_at = max(o.evaluated_at for o in outcomes)
    total = len(outcomes)
    cache_hits = sum(
        int(o.base_prediction.from_cache) + int(o.cf_prediction.from_cache)
        for o in outcomes
    )

    base_correct = sum(1 for o in outcomes if o.base_prediction.is_correct)
    cf_correct = sum(1 for o in outcomes if o.cf_prediction.is_correct)
    raw_correct = base_correct + cf_correct

    robust_count = sum(1 for o in outcomes if o.bucket == PairOutcomeBucket.ROBUST_PASS)
    blind_count = sum(1 for o in outcomes if o.bucket == PairOutcomeBucket.VISUAL_BLINDNESS)
    fragile_count = sum(1 for o in outcomes if o.bucket == PairOutcomeBucket.FRAGILE)
    total_fail_count = sum(1 for o in outcomes if o.bucket == PairOutcomeBucket.TOTAL_FAILURE)

    flipped = [o for o in outcomes if o.answer_flipped_in_gt]
    base_right_and_flipped = [o for o in flipped if o.base_prediction.is_correct]
    cond_blind_count = sum(
        1 for o in base_right_and_flipped if o.bucket == PairOutcomeBucket.VISUAL_BLINDNESS
    )

    base_acc = _safe_rate(base_correct, total)
    cf_acc = _safe_rate(cf_correct, total)
    raw_acc = _safe_rate(raw_correct, total * 2)
    consistency = _safe_rate(robust_count, total)
    blindness = _safe_rate(blind_count, len(flipped))
    cond_blindness = _safe_rate(cond_blind_count, len(base_right_and_flipped))

    latencies = [
        l
        for o in outcomes
        for l in (o.base_prediction.latency_ms, o.cf_prediction.latency_ms)
    ]
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    by_qtype = _compute_breakdown(outcomes, lambda o: o.question_type.value)
    by_mut = _compute_breakdown(outcomes, lambda o: o.mutation_strategy.value)

    findings = _generate_weakness_findings(
        model_id=model_id,
        base_acc=base_acc,
        consistency=consistency,
        blindness=blindness,
        cond_blindness=cond_blindness,
        by_qtype=by_qtype,
        by_mut=by_mut,
    )

    blind_examples = [
        o.task_id for o in outcomes if o.bucket == PairOutcomeBucket.VISUAL_BLINDNESS
    ][:8]

    return ModelMetricsSummary(
        model_id=model_id,
        provider=provider,
        evaluation_mode=evaluation_mode,
        evaluated_at=latest_evaluated_at,
        total_pairs=total,
        base_accuracy=base_acc,
        cf_accuracy=cf_acc,
        raw_accuracy=raw_acc,
        pairwise_consistency=consistency,
        accuracy_drop=round(base_acc - consistency, 4),
        visual_blindness_rate=blindness,
        conditional_blindness_rate=cond_blindness,
        fragile_rate=_safe_rate(fragile_count, total),
        total_failure_rate=_safe_rate(total_fail_count, total),
        robust_pass_count=robust_count,
        visual_blindness_count=blind_count,
        fragile_count=fragile_count,
        total_failure_count=total_fail_count,
        cache_hits=cache_hits,
        avg_latency_ms=avg_latency,
        by_question_type=by_qtype,
        by_mutation_strategy=by_mut,
        weakness_findings=findings,
        blindness_example_task_ids=blind_examples,
    )

