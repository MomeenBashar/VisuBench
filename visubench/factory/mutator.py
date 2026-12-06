"""Counterfactual mutator that changes EXACTLY ONE bar value to flip ground truth."""

from __future__ import annotations

import random

from visubench.factory.questions import compute_ground_truth
from visubench.schemas import (
    BarChartSpec,
    MutationSpec,
    MutationStrategy,
    QuestionSpec,
    QuestionType,
)


def _clamp_round(val: float, low: float, high: float) -> float:
    return float(int(round(max(low, min(high, val)))))


def mutate_single_bar(
    base_spec: BarChartSpec,
    question: QuestionSpec,
    seed: int,
) -> tuple[BarChartSpec, MutationSpec, str]:
    """Produce a counterfactual BarChartSpec by changing EXACTLY ONE bar value.

    Guarantees:
    - All categories, title, palette, and y_max remain identical.
    - Exactly one bar index changes value.
    - The mutated value stays strictly within visible canvas bounds [0.09*y_max, 0.94*y_max].
    - The ground-truth answer flips cleanly with a safe visual margin.
    """
    rng = random.Random(seed + 104729)
    y_max = base_spec.y_max
    safe_low = y_max * 0.09
    safe_high = y_max * 0.94
    margin = max(8.0, y_max * 0.10)

    values = list(base_spec.values)
    base_answer = compute_ground_truth(base_spec, question)

    mutated_idx: int
    new_val: float
    strategy: MutationStrategy

    if question.question_type == QuestionType.MAXIMUM:
        order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
        leader_idx = order[0]
        runner_up_idx = order[1]
        leader_val = values[leader_idx]
        runner_up_val = values[runner_up_idx]

        can_boost = (leader_val + margin) <= safe_high
        can_drop = (runner_up_val - margin) >= safe_low

        prefer_boost = rng.choice([True, False])
        if prefer_boost and can_boost or (not can_drop):
            # Pick a non-leader bar (runner-up or 3rd place) and boost it clearly past leader
            challenger_candidates = order[1: min(3, len(order))]
            mutated_idx = rng.choice(challenger_candidates)
            extra = rng.uniform(margin, min(margin * 1.6, safe_high - leader_val))
            new_val = _clamp_round(leader_val + extra, leader_val + margin, safe_high)
            strategy = MutationStrategy.BOOST_CHALLENGER
        else:
            # Drop the current leader cleanly below the runner-up
            mutated_idx = leader_idx
            drop_target = runner_up_val - rng.uniform(margin, min(margin * 1.8, runner_up_val - safe_low))
            new_val = _clamp_round(drop_target, safe_low, runner_up_val - margin)
            strategy = MutationStrategy.DROP_LEADER

    elif question.question_type == QuestionType.MINIMUM:
        order = sorted(range(len(values)), key=lambda i: values[i])
        min_idx = order[0]
        second_min_idx = order[1]
        min_val = values[min_idx]
        second_min_val = values[second_min_idx]

        can_drop_challenger = (min_val - margin) >= safe_low
        can_boost_min = (second_min_val + margin) <= safe_high

        prefer_drop = rng.choice([True, False])
        if (prefer_drop and can_drop_challenger) or (not can_boost_min):
            challenger_candidates = order[1: min(3, len(order))]
            mutated_idx = rng.choice(challenger_candidates)
            drop_target = min_val - rng.uniform(margin, min(margin * 1.4, min_val - safe_low))
            new_val = _clamp_round(drop_target, safe_low, min_val - margin)
            strategy = MutationStrategy.DROP_CHALLENGER
        else:
            mutated_idx = min_idx
            boost_target = second_min_val + rng.uniform(margin, min(margin * 1.8, safe_high - second_min_val))
            new_val = _clamp_round(boost_target, second_min_val + margin, safe_high)
            strategy = MutationStrategy.BOOST_MINIMUM

    elif question.question_type == QuestionType.COMPARISON:
        assert question.comparison_pair is not None
        cat_a, cat_b = question.comparison_pair
        idx_a = base_spec.categories.index(cat_a)
        idx_b = base_spec.categories.index(cat_b)

        if values[idx_a] > values[idx_b]:
            higher_idx, lower_idx = idx_a, idx_b
        else:
            higher_idx, lower_idx = idx_b, idx_a

        higher_val = values[higher_idx]
        lower_val = values[lower_idx]

        can_boost_lower = (higher_val + margin) <= safe_high
        can_drop_higher = (lower_val - margin) >= safe_low

        prefer_boost = rng.choice([True, False])
        if (prefer_boost and can_boost_lower) or (not can_drop_higher):
            mutated_idx = lower_idx
            boost_target = higher_val + rng.uniform(margin, min(margin * 1.8, safe_high - higher_val))
            new_val = _clamp_round(boost_target, higher_val + margin, safe_high)
            strategy = MutationStrategy.FLIP_COMPARISON_BOOST
        else:
            mutated_idx = higher_idx
            drop_target = lower_val - rng.uniform(margin, min(margin * 1.8, lower_val - safe_low))
            new_val = _clamp_round(drop_target, safe_low, lower_val - margin)
            strategy = MutationStrategy.FLIP_COMPARISON_DROP

    else:
        raise ValueError(f"Unsupported question type: {question.question_type}")

    old_val = values[mutated_idx]
    cf_values = list(values)
    cf_values[mutated_idx] = new_val

    cf_spec = base_spec.model_copy(update={"values": cf_values})
    cf_answer = compute_ground_truth(cf_spec, question)

    if cf_answer == base_answer:
        raise RuntimeError(
            f"Counterfactual mutation failed to flip answer for {question.question_type}: "
            f"base={base_answer}, cf={cf_answer}, old={old_val}, new={new_val}"
        )

    mutation = MutationSpec(
        mutated_category=base_spec.categories[mutated_idx],
        mutated_index=mutated_idx,
        old_value=old_val,
        new_value=new_val,
        delta=round(new_val - old_val, 3),
        strategy=strategy,
        expected_answer_flipped=(cf_answer != base_answer),
    )
    return cf_spec, mutation, cf_answer

