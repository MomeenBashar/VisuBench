"""Evidence-backed failure diagnosis linking model errors to pixel-verified counterfactuals."""

from __future__ import annotations

from dataclasses import dataclass

from visubench.schemas import (
    CounterfactualTaskPair,
    PairEvalOutcome,
    PairOutcomeBucket,
)


@dataclass(frozen=True)
class DiagnosticCaseEvidence:
    """Concrete visual and textual evidence for a single evaluated counterfactual pair."""

    task_id: str
    model_id: str
    question_type: str
    mutation_strategy: str
    prompt: str
    bucket: str
    mutated_category: str
    old_value: float
    new_value: float
    pixel_delta_px: int | None
    base_margin_px: int | None
    cf_margin_px: int | None
    base_gt: str
    cf_gt: str
    base_pred: str
    cf_pred: str
    base_correct: bool
    cf_correct: bool
    base_reasoning: str
    cf_reasoning: str
    base_image_path: str
    cf_image_path: str
    proof_image_path: str | None
    diagnosis: str


def _compose_diagnosis(outcome: PairEvalOutcome, pair: CounterfactualTaskPair) -> str:
    mut = pair.mutation
    px_delta = pair.verification.height_deltas_px.get(mut.mutated_category)
    px_txt = f"{px_delta:+d}px" if px_delta is not None else "significant height shift"
    base_p = outcome.base_prediction.normalized_answer or "UNPARSEABLE"
    cf_p = outcome.cf_prediction.normalized_answer or "UNPARSEABLE"

    if outcome.bucket == PairOutcomeBucket.VISUAL_BLINDNESS:
        if outcome.base_prediction.is_correct:
            return (
                f"Visual Blindness (prior stubbornness): Model correctly identified '{base_p}' on the Base chart, "
                f"but after single-bar mutation '{mut.mutated_category}' ({mut.old_value:.0f} -> {mut.new_value:.0f}, "
                f"OpenCV measured {px_txt}) flipped ground truth to '{outcome.cf_prediction.ground_truth}', "
                f"the model repeated its old answer '{cf_p}'."
            )
        return (
            f"Persistent Visual Blindness: Model predicted '{base_p}' on Base (GT='{outcome.base_prediction.ground_truth}') "
            f"and repeated the exact same wrong answer '{cf_p}' on Counterfactual (GT='{outcome.cf_prediction.ground_truth}') "
            f"despite '{mut.mutated_category}' changing by {px_txt}."
        )

    if outcome.bucket == PairOutcomeBucket.FRAGILE:
        if outcome.base_prediction.is_correct:
            return (
                f"Counterfactual Fragility: Model answered Base correctly ('{base_p}'), changed its answer after "
                f"'{mut.mutated_category}' shifted by {px_txt}, but selected wrong category '{cf_p}' instead of "
                f"'{outcome.cf_prediction.ground_truth}' (CF visual margin={pair.verification.cf_margin_px}px)."
            )
        return (
            f"Base Instability: Model missed Base (predicted '{base_p}', GT='{outcome.base_prediction.ground_truth}', "
            f"margin={pair.verification.base_margin_px}px) yet answered Counterfactual correctly ('{cf_p}')."
        )

    if outcome.bucket == PairOutcomeBucket.TOTAL_FAILURE:
        return (
            f"Total Pair Failure: Model missed both Base (pred='{base_p}', GT='{outcome.base_prediction.ground_truth}') "
            f"and Counterfactual (pred='{cf_p}', GT='{outcome.cf_prediction.ground_truth}') on '{mut.strategy.value}'."
        )

    return (
        f"Verified Counterfactual Pass: Model correctly answered '{base_p}' on Base and updated to '{cf_p}' "
        f"after '{mut.mutated_category}' shifted by {px_txt} (margins: base={pair.verification.base_margin_px}px, "
        f"cf={pair.verification.cf_margin_px}px)."
    )


def _to_evidence(outcome: PairEvalOutcome, pair: CounterfactualTaskPair) -> DiagnosticCaseEvidence:
    mut = pair.mutation
    return DiagnosticCaseEvidence(
        task_id=pair.task_id,
        model_id=outcome.model_id,
        question_type=pair.question.question_type.value,
        mutation_strategy=mut.strategy.value,
        prompt=pair.question.prompt,
        bucket=outcome.bucket.value,
        mutated_category=mut.mutated_category,
        old_value=mut.old_value,
        new_value=mut.new_value,
        pixel_delta_px=pair.verification.height_deltas_px.get(mut.mutated_category),
        base_margin_px=pair.verification.base_margin_px,
        cf_margin_px=pair.verification.cf_margin_px,
        base_gt=outcome.base_prediction.ground_truth,
        cf_gt=outcome.cf_prediction.ground_truth,
        base_pred=outcome.base_prediction.normalized_answer or "UNPARSEABLE",
        cf_pred=outcome.cf_prediction.normalized_answer or "UNPARSEABLE",
        base_correct=outcome.base_prediction.is_correct,
        cf_correct=outcome.cf_prediction.is_correct,
        base_reasoning=(outcome.base_prediction.reasoning or outcome.base_prediction.raw_response)[:280],
        cf_reasoning=(outcome.cf_prediction.reasoning or outcome.cf_prediction.raw_response)[:280],
        base_image_path=pair.base_image_path,
        cf_image_path=pair.cf_image_path,
        proof_image_path=pair.verification.proof_image_path,
        diagnosis=_compose_diagnosis(outcome, pair),
    )


def build_failure_evidence(
    outcomes: list[PairEvalOutcome],
    pairs: list[CounterfactualTaskPair],
    model_id: str,
) -> list[DiagnosticCaseEvidence]:
    """Return concrete visual-evidence failure records for a single model, prioritized by severity."""
    pair_map = {p.task_id: p for p in pairs}
    severity_rank = {
        PairOutcomeBucket.VISUAL_BLINDNESS: 0,
        PairOutcomeBucket.TOTAL_FAILURE: 1,
        PairOutcomeBucket.FRAGILE: 2,
    }
    failures = [
        o
        for o in outcomes
        if o.model_id == model_id
        and o.bucket != PairOutcomeBucket.ROBUST_PASS
        and o.task_id in pair_map
    ]
    failures.sort(key=lambda o: (severity_rank.get(o.bucket, 9), o.task_id))
    return [_to_evidence(o, pair_map[o.task_id]) for o in failures]


def build_hardest_pass_evidence(
    outcomes: list[PairEvalOutcome],
    pairs: list[CounterfactualTaskPair],
    model_id: str,
    limit: int = 3,
) -> list[DiagnosticCaseEvidence]:
    """Return the tightest visual-margin verified passes as factual audit evidence."""
    pair_map = {p.task_id: p for p in pairs}
    passes = [
        o
        for o in outcomes
        if o.model_id == model_id
        and o.bucket == PairOutcomeBucket.ROBUST_PASS
        and o.task_id in pair_map
    ]

    def _min_margin(o: PairEvalOutcome) -> int:
        v = pair_map[o.task_id].verification
        vals = [m for m in (v.base_margin_px, v.cf_margin_px) if m is not None]
        return min(vals) if vals else 9999

    passes.sort(key=lambda o: (_min_margin(o), o.task_id))
    return [_to_evidence(o, pair_map[o.task_id]) for o in passes[:limit]]

