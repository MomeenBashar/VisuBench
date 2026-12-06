"""End-to-end VisuBench AI orchestration pipeline (Bar-Chart Vertical Slice)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
import uuid

import cv2

from visubench.analytics.metrics import compute_model_metrics
from visubench.config import IMAGES_DIR
from visubench.evaluator.adapters import VLMAdapter, create_adapter
from visubench.evaluator.runner import evaluate_pair_for_model
from visubench.factory.chart_generator import generate_base_chart_spec
from visubench.factory.mutator import mutate_single_bar
from visubench.factory.questions import build_question_and_answer
from visubench.factory.renderer import render_bar_chart
from visubench.schemas import (
    BenchmarkRunSummary,
    CounterfactualTaskPair,
    ModelMetricsSummary,
    PairEvalOutcome,
    PublicVerificationContract,
    QuestionType,
    VerificationReport,
)
from visubench.storage.db import VisuBenchStore
from visubench.verifier.cv_verifier import verify_bar_chart_pair


DEFAULT_QUESTION_CYCLE: tuple[QuestionType, ...] = (
    QuestionType.MAXIMUM,
    QuestionType.MINIMUM,
    QuestionType.COMPARISON,
)


def generate_and_verify_single_pair(
    run_id: str,
    task_index: int,
    seed: int,
    question_type: QuestionType,
    images_root: Path = IMAGES_DIR,
    save_proof: bool = True,
) -> CounterfactualTaskPair:
    """Generate 1 base+counterfactual bar chart pair and independently verify it via OpenCV."""
    task_id = f"{run_id}_t{task_index:03d}"
    task_dir = Path(images_root) / run_id
    task_dir.mkdir(parents=True, exist_ok=True)

    base_spec = generate_base_chart_spec(seed=seed)
    question, base_gt = build_question_and_answer(base_spec, question_type=question_type, seed=seed)
    cf_spec, mutation, cf_gt = mutate_single_bar(base_spec, question=question, seed=seed)

    base_img_path = render_bar_chart(base_spec, task_dir / f"{task_id}_base.png")
    cf_img_path = render_bar_chart(cf_spec, task_dir / f"{task_id}_cf.png")

    # STRICT ISOLATION: build a PublicVerificationContract with ZERO numeric values or specs
    contract = PublicVerificationContract(
        base_image_path=str(base_img_path),
        cf_image_path=str(cf_img_path),
        categories=list(base_spec.categories),
        question_type=question.question_type,
        comparison_pair=question.comparison_pair,
        claimed_base_answer=base_gt,
        claimed_cf_answer=cf_gt,
        expected_mutated_category=mutation.mutated_category,
    )

    proof_path = (task_dir / f"{task_id}_proof.png") if save_proof else None
    verification = verify_bar_chart_pair(contract=contract, proof_output_path=proof_path)

    return CounterfactualTaskPair(
        task_id=task_id,
        run_id=run_id,
        seed=seed,
        question=question,
        base_spec=base_spec,
        cf_spec=cf_spec,
        mutation=mutation,
        base_ground_truth=base_gt,
        cf_ground_truth=cf_gt,
        base_image_path=str(base_img_path),
        cf_image_path=str(cf_img_path),
        verification=verification,
    )


def run_benchmark_generation(
    num_tasks: int = 24,
    seed: int = 42,
    name: str | None = None,
    question_types: list[QuestionType] | None = None,
    store: VisuBenchStore | None = None,
    images_root: Path = IMAGES_DIR,
    run_id: str | None = None,
    max_retries_per_task: int = 3,
) -> tuple[BenchmarkRunSummary, list[CounterfactualTaskPair]]:
    """Generate and independently verify a full batch of reproducible counterfactual bar-chart tasks."""
    if num_tasks < 1 or num_tasks > 200:
        raise ValueError(f"num_tasks must be between 1 and 200 (got {num_tasks}).")
    store = store or VisuBenchStore()
    run_id = run_id or f"run_{seed}_{uuid.uuid4().hex[:6]}"
    run_name = name or f"Bar-Chart Counterfactual Suite (seed={seed})"
    q_cycle = tuple(question_types) if question_types else DEFAULT_QUESTION_CYCLE
    created_at = datetime.now(timezone.utc).isoformat()

    # Persist parent run record first to satisfy SQLite foreign-key integrity
    initial_summary = BenchmarkRunSummary(
        run_id=run_id,
        name=run_name,
        seed=seed,
        requested_tasks=num_tasks,
        generated_attempts=0,
        verified_tasks=0,
        rejected_tasks=0,
        verification_pass_rate=0.0,
        created_at=created_at,
    )
    store.save_run(initial_summary)

    verified_pairs: list[CounterfactualTaskPair] = []
    all_pairs: list[CounterfactualTaskPair] = []
    attempts = 0
    rejected_count = 0

    for idx in range(num_tasks):
        q_type = q_cycle[idx % len(q_cycle)]
        accepted = False
        for retry in range(max_retries_per_task):
            attempts += 1
            task_seed = seed * 1000 + idx * 17 + retry * 997
            pair = generate_and_verify_single_pair(
                run_id=run_id,
                task_index=idx + 1 if retry == 0 else (idx + 1) * 100 + retry,
                seed=task_seed,
                question_type=q_type,
                images_root=images_root,
            )
            store.save_task_pair(pair)
            all_pairs.append(pair)
            if pair.verification.passed:
                verified_pairs.append(pair)
                accepted = True
                break
            rejected_count += 1
        if not accepted:
            continue

    pass_rate = round(len(verified_pairs) / attempts, 4) if attempts > 0 else 0.0
    summary = BenchmarkRunSummary(
        run_id=run_id,
        name=run_name,
        seed=seed,
        requested_tasks=num_tasks,
        generated_attempts=attempts,
        verified_tasks=len(verified_pairs),
        rejected_tasks=rejected_count,
        verification_pass_rate=pass_rate,
        created_at=created_at,
    )
    store.save_run(summary)
    return summary, all_pairs


def run_benchmark_evaluation(
    run_id: str,
    model_ids: list[str] | None = None,
    adapters: list[VLMAdapter] | None = None,
    store: VisuBenchStore | None = None,
    use_cache: bool = True,
    max_pairs: int | None = None,
    question_types: list[QuestionType] | None = None,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
) -> tuple[BenchmarkRunSummary, list[PairEvalOutcome]]:
    """Evaluate one or more VLMs on verified pairs of a benchmark run.

    Supports small-batch smoke tests (e.g., max_pairs=3) followed by full runs
    (max_pairs=None), automatically reusing SQLite response cache for earlier pairs
    and preserving partial progress if an API rate limit occurs mid-run.
    """
    if max_pairs is not None and max_pairs < 1:
        raise ValueError(f"max_pairs must be >= 1 (got {max_pairs}).")
    store = store or VisuBenchStore()
    summary = store.get_run(run_id)
    if summary is None:
        raise ValueError(f"Run '{run_id}' not found.")

    verified_pairs = store.get_task_pairs(run_id=run_id, only_verified=True)
    if question_types:
        allowed = set(question_types)
        verified_pairs = [p for p in verified_pairs if p.question.question_type in allowed]
    if not verified_pairs:
        raise ValueError(f"Run '{run_id}' has no verified task pairs matching the selected filters.")

    target_pairs = verified_pairs[:max_pairs] if max_pairs is not None else verified_pairs

    resolved_adapters: list[VLMAdapter]
    if adapters is not None:
        resolved_adapters = adapters
    else:
        ids = model_ids or [
            "mock-vlm-strong",
            "mock-vlm-prior-biased",
            "mock-vlm-fragile",
        ]
        resolved_adapters = [create_adapter(mid) for mid in ids]

    total_steps = len(resolved_adapters) * len(target_pairs)
    completed_steps = 0
    new_outcomes: list[PairEvalOutcome] = []

    def _refresh_summary() -> BenchmarkRunSummary:
        all_outcomes = store.get_eval_outcomes(run_id=run_id)
        by_model: dict[str, list[PairEvalOutcome]] = {}
        for o in all_outcomes:
            by_model.setdefault(o.model_id, []).append(o)

        metrics_list: list[ModelMetricsSummary] = [
            compute_model_metrics(items) for _, items in sorted(by_model.items())
        ]
        updated = summary.model_copy(
            update={
                "models_evaluated": sorted(by_model.keys()),
                "metrics": metrics_list,
            }
        )
        store.save_run(updated)
        return updated

    try:
        for adapter in resolved_adapters:
            for pair in target_pairs:
                outcome = evaluate_pair_for_model(
                    adapter=adapter,
                    pair=pair,
                    store=store,
                    use_cache=use_cache,
                )
                store.save_eval_outcome(run_id=run_id, outcome=outcome)
                new_outcomes.append(outcome)
                completed_steps += 1
                if progress_callback is not None:
                    progress_callback(completed_steps, total_steps, adapter.model_id, pair.task_id)
    finally:
        if new_outcomes:
            summary = _refresh_summary()

    summary = _refresh_summary()
    return summary, new_outcomes


def run_corrupt_task_verification_demo(
    seed: int = 999,
    corruption_mode: str = "wrong_label",
    images_root: Path = IMAGES_DIR,
) -> dict:
    """Deliberately inject a flaw to prove the independent OpenCV verifier catches it.

    Supported corruption_mode values:
    - "wrong_label": swaps the claimed base/cf answer while leaving images unchanged
    - "two_bars_mutated": mutates a second bar so single-bar isolation fails
    - "visual_occlusion": draws an opaque white box covering part of the chart
    """
    demo_dir = Path(images_root) / "corruption_demos"
    demo_dir.mkdir(parents=True, exist_ok=True)

    base_spec = generate_base_chart_spec(seed=seed)
    question, base_gt = build_question_and_answer(base_spec, QuestionType.MAXIMUM, seed=seed)
    cf_spec, mutation, cf_gt = mutate_single_bar(base_spec, question, seed=seed)

    if corruption_mode == "two_bars_mutated":
        # Corrupt CF spec by changing a SECOND bar too
        other_idx = next(i for i in range(len(cf_spec.values)) if i != mutation.mutated_index)
        bad_vals = list(cf_spec.values)
        bad_vals[other_idx] = max(10.0, bad_vals[other_idx] - base_spec.y_max * 0.25)
        cf_spec = cf_spec.model_copy(update={"values": bad_vals})

    base_path = render_bar_chart(base_spec, demo_dir / f"corrupt_{corruption_mode}_base.png")
    cf_path = render_bar_chart(cf_spec, demo_dir / f"corrupt_{corruption_mode}_cf.png")

    if corruption_mode == "visual_occlusion":
        img = cv2.imread(str(cf_path))
        if img is not None:
            # Wipe out a big white rectangle over the right half of the bars
            h, w = img.shape[:2]
            cv2.rectangle(img, (int(w * 0.45), int(h * 0.2)), (int(w * 0.92), int(h * 0.85)), (255, 255, 255), -1)
            cv2.imwrite(str(cf_path), img)

    claimed_base = cf_gt if corruption_mode == "wrong_label" else base_gt
    claimed_cf = base_gt if corruption_mode == "wrong_label" else cf_gt

    contract = PublicVerificationContract(
        base_image_path=str(base_path),
        cf_image_path=str(cf_path),
        categories=list(base_spec.categories),
        question_type=question.question_type,
        comparison_pair=question.comparison_pair,
        claimed_base_answer=claimed_base,
        claimed_cf_answer=claimed_cf,
        expected_mutated_category=mutation.mutated_category,
    )
    proof_path = demo_dir / f"corrupt_{corruption_mode}_proof.png"
    report: VerificationReport = verify_bar_chart_pair(contract, proof_output_path=proof_path)

    return {
        "corruption_mode": corruption_mode,
        "claimed_base_answer": claimed_base,
        "claimed_cf_answer": claimed_cf,
        "true_base_answer": base_gt,
        "true_cf_answer": cf_gt,
        "base_image_path": str(base_path),
        "cf_image_path": str(cf_path),
        "report": report.model_dump(),
    }

