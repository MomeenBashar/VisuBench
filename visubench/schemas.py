"""Pydantic schemas defining strict data contracts across VisuBench AI."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


class EvaluationMode(str, Enum):
    REAL = "real"
    MOCK = "mock"


class QuestionType(str, Enum):
    MAXIMUM = "maximum"
    MINIMUM = "minimum"
    COMPARISON = "comparison"


class MutationStrategy(str, Enum):
    BOOST_CHALLENGER = "boost_challenger"
    DROP_LEADER = "drop_leader"
    DROP_CHALLENGER = "drop_challenger"
    BOOST_MINIMUM = "boost_minimum"
    FLIP_COMPARISON_BOOST = "flip_comparison_boost"
    FLIP_COMPARISON_DROP = "flip_comparison_drop"


class VerificationStatus(str, Enum):
    PASSED = "passed"
    REJECTED = "rejected"


class PairOutcomeBucket(str, Enum):
    ROBUST_PASS = "robust_pass"
    VISUAL_BLINDNESS = "visual_blindness"
    FRAGILE = "fragile"
    TOTAL_FAILURE = "total_failure"


class BarChartSpec(BaseModel):
    """Internal generator specification for a single bar chart.

    IMPORTANT: Never passed to the visual verifier — kept strictly isolated
    to guarantee independent pixel-based ground-truth validation.
    """

    title: str
    y_label: str
    unit: str
    categories: list[str]
    values: list[float]
    y_max: float
    palette_index: int = 0
    show_value_labels: bool = False


class MutationSpec(BaseModel):
    """Describes the exact single-bar counterfactual edit applied."""

    mutated_category: str
    mutated_index: int
    old_value: float
    new_value: float
    delta: float
    strategy: MutationStrategy
    expected_answer_flipped: bool = True


class QuestionSpec(BaseModel):
    """Visual reasoning question and valid canonical choices."""

    question_type: QuestionType
    prompt: str
    choices: list[str]
    comparison_pair: Optional[tuple[str, str]] = None


class PublicVerificationContract(BaseModel):
    """Strictly isolated contract passed to the OpenCV verifier.

    Contains ONLY the rendered image paths, visible category order, question type,
    and claimed symbolic answers — zero numeric values or renderer coordinates.
    """

    base_image_path: str
    cf_image_path: str
    categories: list[str]
    question_type: QuestionType
    comparison_pair: Optional[tuple[str, str]] = None
    claimed_base_answer: str
    claimed_cf_answer: str
    expected_mutated_category: str


class DetectedBarPixelInfo(BaseModel):
    """Pixel-level measurements independently extracted by OpenCV."""

    category: str
    x: int
    y: int
    width: int
    height_px: int
    bottom_y: int
    relative_height: float


class VerificationCheckResult(BaseModel):
    name: str
    passed: bool
    detail: str


class VerificationReport(BaseModel):
    """Independent OpenCV verification audit report."""

    status: VerificationStatus
    passed: bool
    independently_derived_base_answer: Optional[str] = None
    independently_derived_cf_answer: Optional[str] = None
    base_answer_verified: bool = False
    cf_answer_verified: bool = False
    single_bar_mutation_verified: bool = False
    detected_mutated_category: Optional[str] = None
    detected_bar_count_base: int = 0
    detected_bar_count_cf: int = 0
    base_bars: list[DetectedBarPixelInfo] = Field(default_factory=list)
    cf_bars: list[DetectedBarPixelInfo] = Field(default_factory=list)
    height_deltas_px: dict[str, int] = Field(default_factory=dict)
    base_margin_px: Optional[int] = None
    cf_margin_px: Optional[int] = None
    diff_changed_ratio: float = 0.0
    checks: list[VerificationCheckResult] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    proof_image_path: Optional[str] = None


class CounterfactualTaskPair(BaseModel):
    """Complete verified (or rejected) counterfactual visual task pair."""

    task_id: str
    run_id: str
    seed: int
    question: QuestionSpec
    base_spec: BarChartSpec
    cf_spec: BarChartSpec
    mutation: MutationSpec
    base_ground_truth: str
    cf_ground_truth: str
    base_image_path: str
    cf_image_path: str
    verification: VerificationReport
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ModelPrediction(BaseModel):
    """Single VLM inference result on either base or counterfactual image."""

    task_id: str
    variant: str  # "base" or "counterfactual"
    model_id: str
    provider: str
    evaluation_mode: EvaluationMode = EvaluationMode.REAL
    raw_response: str
    normalized_answer: Optional[str]
    parse_method: str
    is_correct: bool
    ground_truth: str
    latency_ms: float
    from_cache: bool = False
    reasoning: Optional[str] = None
    evaluated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @model_validator(mode="before")
    @classmethod
    def _infer_evaluation_mode(cls, data: Any) -> Any:
        if isinstance(data, dict) and "evaluation_mode" not in data:
            prov = str(data.get("provider", "")).lower()
            data["evaluation_mode"] = (
                EvaluationMode.MOCK.value if prov == "mock" else EvaluationMode.REAL.value
            )
        return data


class PairEvalOutcome(BaseModel):
    """Paired evaluation outcome linking Base and Counterfactual predictions."""

    task_id: str
    model_id: str
    evaluation_mode: EvaluationMode = EvaluationMode.REAL
    question_type: QuestionType
    mutation_strategy: MutationStrategy
    base_prediction: ModelPrediction
    cf_prediction: ModelPrediction
    answer_flipped_in_gt: bool
    model_changed_answer: bool
    bucket: PairOutcomeBucket
    evaluated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @model_validator(mode="before")
    @classmethod
    def _infer_pair_mode(cls, data: Any) -> Any:
        if isinstance(data, dict) and "evaluation_mode" not in data:
            bp = data.get("base_prediction")
            if isinstance(bp, dict):
                prov = str(bp.get("provider", "")).lower()
                data["evaluation_mode"] = (
                    EvaluationMode.MOCK.value if prov == "mock" else EvaluationMode.REAL.value
                )
        return data


class CategoryBreakdown(BaseModel):
    key: str
    total_pairs: int
    base_accuracy: float
    cf_accuracy: float
    pairwise_consistency: float
    visual_blindness_rate: float


class ModelMetricsSummary(BaseModel):
    """Diagnostic metrics for a single evaluated VLM."""

    model_id: str
    provider: str
    evaluation_mode: EvaluationMode = EvaluationMode.REAL
    evaluated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    total_pairs: int
    base_accuracy: float
    cf_accuracy: float
    raw_accuracy: float
    pairwise_consistency: float
    accuracy_drop: float
    visual_blindness_rate: float
    conditional_blindness_rate: float
    fragile_rate: float
    total_failure_rate: float
    robust_pass_count: int
    visual_blindness_count: int
    fragile_count: int
    total_failure_count: int
    cache_hits: int = 0
    avg_latency_ms: float
    by_question_type: list[CategoryBreakdown] = Field(default_factory=list)
    by_mutation_strategy: list[CategoryBreakdown] = Field(default_factory=list)
    weakness_findings: list[str] = Field(default_factory=list)
    blindness_example_task_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _infer_summary_mode(cls, data: Any) -> Any:
        if isinstance(data, dict) and "evaluation_mode" not in data:
            prov = str(data.get("provider", "")).lower()
            data["evaluation_mode"] = (
                EvaluationMode.MOCK.value if prov == "mock" else EvaluationMode.REAL.value
            )
        return data


class ConnectionTestResult(BaseModel):
    """Safe, credential-free connection test result for a multimodal API provider."""

    ok: bool
    provider: str
    model_id: str
    latency_ms: float
    message: str
    error_type: Optional[str] = None
    response_preview: Optional[str] = None


class BenchmarkRunSummary(BaseModel):
    """Top-level metadata for a benchmark generation/evaluation run."""

    run_id: str
    name: str
    seed: int
    requested_tasks: int
    generated_attempts: int
    verified_tasks: int
    rejected_tasks: int
    verification_pass_rate: float
    created_at: str
    models_evaluated: list[str] = Field(default_factory=list)
    metrics: list[ModelMetricsSummary] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

