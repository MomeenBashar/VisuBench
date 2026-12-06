"""Pluggable multimodal VLM evaluation, answer normalization, and scoring."""

from visubench.evaluator.adapters import (
    DEFAULT_GEMINI_MODEL,
    SUPPORTED_GEMINI_MODELS,
    AnthropicAdapter,
    GeminiAdapter,
    MockVLMAdapter,
    ModelAPIError,
    OpenAICompatibleAdapter,
    RawModelOutput,
    VLMAdapter,
    create_adapter,
    is_gemini_api_key_configured,
    list_available_adapters,
    sanitize_error_message,
    test_gemini_connection,
)
from visubench.evaluator.normalizer import build_eval_prompt, normalize_and_score
from visubench.evaluator.runner import evaluate_pair_for_model

__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "SUPPORTED_GEMINI_MODELS",
    "VLMAdapter",
    "RawModelOutput",
    "ModelAPIError",
    "MockVLMAdapter",
    "OpenAICompatibleAdapter",
    "GeminiAdapter",
    "AnthropicAdapter",
    "create_adapter",
    "is_gemini_api_key_configured",
    "list_available_adapters",
    "sanitize_error_message",
    "test_gemini_connection",
    "build_eval_prompt",
    "normalize_and_score",
    "evaluate_pair_for_model",
]
