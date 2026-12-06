"""Question generator and deterministic symbolic ground-truth calculator."""

from __future__ import annotations

import random

from visubench.schemas import BarChartSpec, QuestionSpec, QuestionType


def compute_ground_truth(spec: BarChartSpec, question: QuestionSpec) -> str:
    """Compute exact ground-truth answer directly from a BarChartSpec."""
    if question.question_type == QuestionType.MAXIMUM:
        max_idx = max(range(len(spec.values)), key=lambda i: spec.values[i])
        return spec.categories[max_idx]

    if question.question_type == QuestionType.MINIMUM:
        min_idx = min(range(len(spec.values)), key=lambda i: spec.values[i])
        return spec.categories[min_idx]

    if question.question_type == QuestionType.COMPARISON:
        if not question.comparison_pair or len(question.comparison_pair) != 2:
            raise ValueError("Comparison question requires a 2-category comparison_pair.")
        cat_a, cat_b = question.comparison_pair
        idx_a = spec.categories.index(cat_a)
        idx_b = spec.categories.index(cat_b)
        val_a = spec.values[idx_a]
        val_b = spec.values[idx_b]
        if val_a == val_b:
            raise ValueError(f"Ambiguous tie between {cat_a} and {cat_b}: both equal {val_a}")
        return cat_a if val_a > val_b else cat_b

    raise ValueError(f"Unsupported question type: {question.question_type}")


def build_question_and_answer(
    spec: BarChartSpec,
    question_type: QuestionType,
    seed: int,
) -> tuple[QuestionSpec, str]:
    """Generate a clear visual reasoning question and its deterministic answer."""
    rng = random.Random(seed + 7919)

    if question_type == QuestionType.MAXIMUM:
        prompt = (
            f"Look carefully at the bar chart titled '{spec.title}'. "
            f"Which category has the HIGHEST value? "
            f"Choose exactly one from: {', '.join(spec.categories)}."
        )
        question = QuestionSpec(
            question_type=QuestionType.MAXIMUM,
            prompt=prompt,
            choices=list(spec.categories),
            comparison_pair=None,
        )
        return question, compute_ground_truth(spec, question)

    if question_type == QuestionType.MINIMUM:
        prompt = (
            f"Look carefully at the bar chart titled '{spec.title}'. "
            f"Which category has the LOWEST value? "
            f"Choose exactly one from: {', '.join(spec.categories)}."
        )
        question = QuestionSpec(
            question_type=QuestionType.MINIMUM,
            prompt=prompt,
            choices=list(spec.categories),
            comparison_pair=None,
        )
        return question, compute_ground_truth(spec, question)

    if question_type == QuestionType.COMPARISON:
        # Pick two distinct categories for a crisp head-to-head visual comparison
        idx_a, idx_b = rng.sample(range(len(spec.categories)), k=2)
        cat_a, cat_b = spec.categories[idx_a], spec.categories[idx_b]
        prompt = (
            f"Look carefully at the bar chart titled '{spec.title}'. "
            f"Between {cat_a} and {cat_b}, which category has the HIGHER value? "
            f"Choose exactly one from: {cat_a}, {cat_b}."
        )
        question = QuestionSpec(
            question_type=QuestionType.COMPARISON,
            prompt=prompt,
            choices=[cat_a, cat_b],
            comparison_pair=(cat_a, cat_b),
        )
        return question, compute_ground_truth(spec, question)

    raise ValueError(f"Unsupported question type: {question_type}")

