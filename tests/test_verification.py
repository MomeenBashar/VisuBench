"""Automated tests for independent OpenCV pixel verification and isolation."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import cv2

from visubench.factory.chart_generator import generate_base_chart_spec
from visubench.factory.mutator import mutate_single_bar
from visubench.factory.questions import build_question_and_answer
from visubench.factory.renderer import render_bar_chart
from visubench.schemas import PublicVerificationContract, QuestionType, VerificationStatus
from visubench.verifier import cv_verifier
from visubench.verifier.cv_verifier import verify_bar_chart_pair


def test_verifier_module_is_isolated_from_factory() -> None:
    """Ensure cv_verifier never imports generator/mutator/renderer internals or BarChartSpec."""
    tree = ast.parse(inspect.getsource(cv_verifier))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("visubench.factory")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("visubench.factory")
            for alias in node.names:
                assert alias.name not in {"BarChartSpec", "MutationSpec"}
        elif isinstance(node, ast.Name):
            assert node.id not in {"BarChartSpec", "MutationSpec"}


def test_verifier_passes_24_valid_pairs_across_all_question_types(tmp_path: Path) -> None:
    q_types = [QuestionType.MAXIMUM, QuestionType.MINIMUM, QuestionType.COMPARISON]
    for i in range(24):
        seed = 2000 + i * 13
        q_type = q_types[i % len(q_types)]
        base_spec = generate_base_chart_spec(seed=seed)
        question, base_gt = build_question_and_answer(base_spec, q_type, seed=seed)
        cf_spec, mutation, cf_gt = mutate_single_bar(base_spec, question, seed=seed)

        base_img = render_bar_chart(base_spec, tmp_path / f"t{i}_base.png")
        cf_img = render_bar_chart(cf_spec, tmp_path / f"t{i}_cf.png")
        proof_img = tmp_path / f"t{i}_proof.png"

        contract = PublicVerificationContract(
            base_image_path=str(base_img),
            cf_image_path=str(cf_img),
            categories=list(base_spec.categories),
            question_type=q_type,
            comparison_pair=question.comparison_pair,
            claimed_base_answer=base_gt,
            claimed_cf_answer=cf_gt,
            expected_mutated_category=mutation.mutated_category,
        )
        report = verify_bar_chart_pair(contract, proof_output_path=proof_img)

        assert report.passed, f"Pair {i} ({q_type}) failed: {report.rejection_reasons}"
        assert report.status == VerificationStatus.PASSED
        assert report.independently_derived_base_answer == base_gt
        assert report.independently_derived_cf_answer == cf_gt
        assert report.single_bar_mutation_verified
        assert report.detected_mutated_category == mutation.mutated_category
        assert proof_img.exists()


def test_verifier_rejects_wrong_claimed_label(tmp_path: Path) -> None:
    base_spec = generate_base_chart_spec(seed=301)
    question, base_gt = build_question_and_answer(base_spec, QuestionType.MAXIMUM, seed=301)
    cf_spec, mutation, cf_gt = mutate_single_bar(base_spec, question, seed=301)

    base_img = render_bar_chart(base_spec, tmp_path / "base.png")
    cf_img = render_bar_chart(cf_spec, tmp_path / "cf.png")

    # Deliberately claim the wrong (swapped) answers
    contract = PublicVerificationContract(
        base_image_path=str(base_img),
        cf_image_path=str(cf_img),
        categories=list(base_spec.categories),
        question_type=QuestionType.MAXIMUM,
        claimed_base_answer=cf_gt,
        claimed_cf_answer=base_gt,
        expected_mutated_category=mutation.mutated_category,
    )
    report = verify_bar_chart_pair(contract)
    assert not report.passed
    assert report.status == VerificationStatus.REJECTED
    assert report.independently_derived_base_answer == base_gt
    assert report.independently_derived_cf_answer == cf_gt


def test_verifier_rejects_two_bar_mutation(tmp_path: Path) -> None:
    base_spec = generate_base_chart_spec(seed=302)
    question, base_gt = build_question_and_answer(base_spec, QuestionType.MAXIMUM, seed=302)
    cf_spec, mutation, cf_gt = mutate_single_bar(base_spec, question, seed=302)

    # Corrupt CF by changing a second bar as well
    other_idx = next(i for i in range(len(cf_spec.values)) if i != mutation.mutated_index)
    bad_vals = list(cf_spec.values)
    bad_vals[other_idx] = max(12.0, bad_vals[other_idx] - base_spec.y_max * 0.22)
    cf_spec = cf_spec.model_copy(update={"values": bad_vals})

    base_img = render_bar_chart(base_spec, tmp_path / "base2.png")
    cf_img = render_bar_chart(cf_spec, tmp_path / "cf2.png")

    contract = PublicVerificationContract(
        base_image_path=str(base_img),
        cf_image_path=str(cf_img),
        categories=list(base_spec.categories),
        question_type=QuestionType.MAXIMUM,
        claimed_base_answer=base_gt,
        claimed_cf_answer=cf_gt,
        expected_mutated_category=mutation.mutated_category,
    )
    report = verify_bar_chart_pair(contract)
    assert not report.passed
    assert not report.single_bar_mutation_verified


def test_verifier_rejects_visually_corrupted_chart(tmp_path: Path) -> None:
    base_spec = generate_base_chart_spec(seed=303)
    question, base_gt = build_question_and_answer(base_spec, QuestionType.MINIMUM, seed=303)
    cf_spec, mutation, cf_gt = mutate_single_bar(base_spec, question, seed=303)

    base_img = render_bar_chart(base_spec, tmp_path / "base3.png")
    cf_img = render_bar_chart(cf_spec, tmp_path / "cf3.png")

    # Erase right half of bars in CF image
    img = cv2.imread(str(cf_img))
    assert img is not None
    h, w = img.shape[:2]
    cv2.rectangle(img, (w // 2, h // 5), (w - 10, int(h * 0.85)), (255, 255, 255), -1)
    cv2.imwrite(str(cf_img), img)

    contract = PublicVerificationContract(
        base_image_path=str(base_img),
        cf_image_path=str(cf_img),
        categories=list(base_spec.categories),
        question_type=QuestionType.MINIMUM,
        claimed_base_answer=base_gt,
        claimed_cf_answer=cf_gt,
        expected_mutated_category=mutation.mutated_category,
    )
    report = verify_bar_chart_pair(contract)
    assert not report.passed
    assert report.status == VerificationStatus.REJECTED

