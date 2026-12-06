"""Task Factory package for synthetic bar charts and counterfactual mutations."""

from visubench.factory.chart_generator import generate_base_chart_spec
from visubench.factory.mutator import mutate_single_bar
from visubench.factory.questions import build_question_and_answer, compute_ground_truth
from visubench.factory.renderer import render_bar_chart

__all__ = [
    "generate_base_chart_spec",
    "mutate_single_bar",
    "build_question_and_answer",
    "compute_ground_truth",
    "render_bar_chart",
]

