"""Model evaluation runner with caching and counterfactual outcome bucketing."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from visubench.evaluator.adapters import VLMAdapter
from visubench.evaluator.normalizer import build_eval_prompt, normalize_and_score
from visubench.schemas import (
    CounterfactualTaskPair,
    EvaluationMode,
    ModelPrediction,
    PairEvalOutcome,
    PairOutcomeBucket,
)
from visubench.storage.db import VisuBenchStore


def _classify_pair_outcome(
    base_pred: ModelPrediction,
    cf_pred: ModelPrediction,
    answer_flipped_in_gt: bool,
) -> PairOutcomeBucket:
    """Classify a (Base, Counterfactual) model result into diagnostic buckets."""
    if base_pred.is_correct and cf_pred.is_correct:
        return PairOutcomeBucket.ROBUST_PASS

    # Visual Blindness: ground truth flipped, yet the model predicted the exact same answer
    # on both Base and Counterfactual (stubborn prior / ignored pixel perturbation)
    same_prediction = (
        base_pred.normalized_answer is not None
        and cf_pred.normalized_answer is not None
        and base_pred.normalized_answer.lower() == cf_pred.normalized_answer.lower()
    )
    if answer_flipped_in_gt and same_prediction:
        return PairOutcomeBucket.VISUAL_BLINDNESS

    if base_pred.is_correct or cf_pred.is_correct:
        return PairOutcomeBucket.FRAGILE

    return PairOutcomeBucket.TOTAL_FAILURE


def _run_single_inference(
    adapter: VLMAdapter,
    pair: CounterfactualTaskPair,
    variant: str,
    store: VisuBenchStore | None,
    use_cache: bool,
) -> ModelPrediction:
    if not pair.verification.passed:
        raise ValueError(
            f"Refusing to evaluate unverified task '{pair.task_id}'. "
            "Only independently CV-verified tasks may be evaluated."
        )

    image_path = Path(pair.base_image_path if variant == "base" else pair.cf_image_path)
    # Grade strictly against the independently CV-verified ground truth
    verified_gt = (
        pair.verification.independently_derived_base_answer
        if variant == "base"
        else pair.verification.independently_derived_cf_answer
    )
    ground_truth = verified_gt or (
        pair.base_ground_truth if variant == "base" else pair.cf_ground_truth
    )
    prompt = build_eval_prompt(pair.question)

    cache_key: str | None = None
    from_cache = False

    # Use SQLite response caching for all real API adapters (never stores API credentials)
    should_cache = use_cache and store is not None and adapter.evaluation_mode == EvaluationMode.REAL
    if should_cache:
        cache_key = store.build_cache_key(adapter.model_id, image_path, prompt)
        cached = store.get_cached_response(cache_key)
    else:
        cached = None

    if cached is not None:
        raw_text, latency_ms = cached
        from_cache = True
    else:
        out = adapter.predict(
            image_path=image_path,
            prompt=prompt,
            question=pair.question,
            task_id=pair.task_id,
            variant=variant,
            chart_categories=pair.base_spec.categories,
        )
        raw_text = out.raw_text
        latency_ms = out.latency_ms
    scored = normalize_and_score(
        raw_response=raw_text,
        valid_choices=pair.question.choices,
        ground_truth=ground_truth,
    )

    # Only persist valid, parseable model responses to cache so transient malformed replies aren't replayed
    if (
        not from_cache
        and should_cache
        and cache_key is not None
        and store is not None
        and scored.normalized_answer is not None
    ):
        store.save_cached_response(cache_key, adapter.model_id, raw_text, latency_ms)

    return ModelPrediction(
        task_id=pair.task_id,
        variant=variant,
        model_id=adapter.model_id,
        provider=adapter.provider,
        evaluation_mode=adapter.evaluation_mode,
        raw_response=raw_text,
        normalized_answer=scored.normalized_answer,
        parse_method=scored.parse_method,
        is_correct=scored.is_correct,
        ground_truth=ground_truth,
        latency_ms=latency_ms,
        from_cache=from_cache,
        reasoning=scored.reasoning,
        evaluated_at=datetime.now(timezone.utc).isoformat(),
    )


def evaluate_pair_for_model(
    adapter: VLMAdapter,
    pair: CounterfactualTaskPair,
    store: VisuBenchStore | None = None,
    use_cache: bool = True,
) -> PairEvalOutcome:
    """Evaluate a VLM on both Base and Counterfactual images of a verified task pair."""
    base_pred = _run_single_inference(adapter, pair, "base", store=store, use_cache=use_cache)
    cf_pred = _run_single_inference(adapter, pair, "counterfactual", store=store, use_cache=use_cache)

    answer_flipped_in_gt = base_pred.ground_truth.lower() != cf_pred.ground_truth.lower()
    model_changed_answer = (
        base_pred.normalized_answer is not None
        and cf_pred.normalized_answer is not None
        and base_pred.normalized_answer.lower() != cf_pred.normalized_answer.lower()
    )
    bucket = _classify_pair_outcome(base_pred, cf_pred, answer_flipped_in_gt)

    return PairEvalOutcome(
        task_id=pair.task_id,
        model_id=adapter.model_id,
        evaluation_mode=adapter.evaluation_mode,
        question_type=pair.question.question_type,
        mutation_strategy=pair.mutation.strategy,
        base_prediction=base_pred,
        cf_prediction=cf_pred,
        answer_flipped_in_gt=answer_flipped_in_gt,
        model_changed_answer=model_changed_answer,
        bucket=bucket,
        evaluated_at=datetime.now(timezone.utc).isoformat(),
    )

