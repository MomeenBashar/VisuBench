"""Automated tests for bar chart generation, question generation, and single-bar mutation."""

from __future__ import annotations

from pathlib import Path

from visubench.factory.chart_generator import generate_base_chart_spec
from visubench.factory.mutator import mutate_single_bar
from visubench.factory.questions import build_question_and_answer, compute_ground_truth
from visubench.factory.renderer import render_bar_chart
from visubench.schemas import QuestionType


def test_reproducible_base_chart_generation() -> None:
    s1 = generate_base_chart_spec(seed=1234)
    s2 = generate_base_chart_spec(seed=1234)
    assert s1 == s2
    assert 4 <= len(s1.categories) <= 6
    assert len(s1.categories) == len(s1.values)
    assert len(set(s1.categories)) == len(s1.categories)
    assert all(0 < v < s1.y_max for v in s1.values)


def test_single_bar_mutation_across_all_question_types() -> None:
    q_types = [QuestionType.MAXIMUM, QuestionType.MINIMUM, QuestionType.COMPARISON]
    for i in range(30):
        seed = 500 + i
        q_type = q_types[i % len(q_types)]
        base_spec = generate_base_chart_spec(seed=seed)
        question, base_gt = build_question_and_answer(base_spec, question_type=q_type, seed=seed)
        cf_spec, mutation, cf_gt = mutate_single_bar(base_spec, question=question, seed=seed)

        # Exactly one bar value changed
        diffs = [
            idx
            for idx, (bv, cv) in enumerate(zip(base_spec.values, cf_spec.values))
            if bv != cv
        ]
        assert len(diffs) == 1, f"Expected exactly 1 mutated bar, got {diffs}"
        assert diffs[0] == mutation.mutated_index
        assert base_spec.categories[diffs[0]] == mutation.mutated_category

        # Scale, categories, palette, and title must remain strictly identical
        assert base_spec.y_max == cf_spec.y_max
        assert base_spec.categories == cf_spec.categories
        assert base_spec.title == cf_spec.title
        assert base_spec.palette_index == cf_spec.palette_index

        # Ground truth must flip cleanly and match recomputation
        assert base_gt != cf_gt
        assert compute_ground_truth(base_spec, question) == base_gt
        assert compute_ground_truth(cf_spec, question) == cf_gt


def test_deterministic_image_rendering(tmp_path: Path) -> None:
    spec = generate_base_chart_spec(seed=77)
    p1 = render_bar_chart(spec, tmp_path / "c1.png")
    p2 = render_bar_chart(spec, tmp_path / "c2.png")
    assert p1.exists() and p2.exists()
    assert p1.read_bytes() == p2.read_bytes()

