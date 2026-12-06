"""Pluggable multimodal model adapters (official Google GenAI SDK + other APIs + offline mock).

Security guarantee:
- Gemini API credentials are read exclusively from the GEMINI_API_KEY environment variable.
- Credentials are never accepted via UI forms, never logged, never stored in SQLite,
  and automatically redacted from all error messages.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import httpx
import numpy as np

from visubench.config import (
    VERIFIER_MIN_SATURATION,
    VERIFIER_MIN_VALUE,
    get_secret,
)
from visubench.schemas import (
    ConnectionTestResult,
    EvaluationMode,
    QuestionSpec,
    QuestionType,
)

SUPPORTED_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
)
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

_KEY_REDACT_RE = re.compile(
    r"(AIza[0-9A-Za-z_\-]{10,}|AQ\.[0-9A-Za-z_\-\.]{10,}|sk-[0-9A-Za-z_\-]{10,}|(?:api[_-]?key|key)=[^&\s'\"]+)",
    flags=re.IGNORECASE,
)


def sanitize_error_message(message: str) -> str:
    """Strip any accidental API keys or query-param credentials from error text."""
    return _KEY_REDACT_RE.sub("[REDACTED]", message)


class ModelAPIError(RuntimeError):
    """Structured, credential-safe multimodal API exception."""

    def __init__(
        self,
        message: str,
        error_type: str = "api_error",
        status_code: int | None = None,
    ) -> None:
        self.error_type = error_type
        self.status_code = status_code
        super().__init__(sanitize_error_message(message))


@dataclass(frozen=True)
class RawModelOutput:
    raw_text: str
    latency_ms: float


class VLMAdapter(ABC):
    """Unified interface for all multimodal model evaluators."""

    model_id: str
    provider: str
    evaluation_mode: EvaluationMode = EvaluationMode.REAL

    @abstractmethod
    def predict(
        self,
        image_path: Path,
        prompt: str,
        question: QuestionSpec,
        task_id: str = "",
        variant: str = "base",
        chart_categories: list[str] | None = None,
    ) -> RawModelOutput:
        """Run visual reasoning inference on a single image."""


def is_gemini_api_key_configured() -> bool:
    """Return True if GEMINI_API_KEY is configured in environment or Streamlit secrets."""
    return bool(get_secret("GEMINI_API_KEY"))


def _encode_image_b64(image_path: Path) -> str:
    return base64.b64encode(Path(image_path).read_bytes()).decode("ascii")


def _classify_gemini_exception(exc: Exception, model_id: str) -> ModelAPIError:
    """Map Google GenAI SDK / network errors to clean, actionable ModelAPIError instances."""
    raw_msg = sanitize_error_message(str(exc))
    lower = raw_msg.lower()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)

    if code == 429 or "429" in raw_msg or "resource_exhausted" in lower or "rate limit" in lower or "quota" in lower:
        return ModelAPIError(
            f"Gemini API rate limit or quota exceeded for '{model_id}'. Wait a moment or run a smaller batch (e.g., 3 pairs). Details: {raw_msg}",
            error_type="rate_limit",
            status_code=429,
        )
    if code in (401, 403) or "api key not valid" in lower or "permission_denied" in lower or "unauthenticated" in lower:
        return ModelAPIError(
            "Gemini API authentication failed. Verify that GEMINI_API_KEY is valid and has Gemini API access enabled.",
            error_type="auth_error",
            status_code=code if isinstance(code, int) else 401,
        )
    if code == 404 or "not_found" in lower or "is not found" in lower:
        alt_models = ", ".join(m for m in SUPPORTED_GEMINI_MODELS if m != model_id)
        return ModelAPIError(
            f"Gemini model '{model_id}' is unavailable or not enabled for this key. "
            f"Try another supported model ({alt_models}). Details: {raw_msg}",
            error_type="model_not_found",
            status_code=404,
        )
    if "timeout" in lower or "timed out" in lower or "connect" in lower or "dns" in lower:
        return ModelAPIError(
            f"Network error contacting Gemini API for '{model_id}': {raw_msg}",
            error_type="network_error",
            status_code=None,
        )
    return ModelAPIError(
        f"Gemini API error ({model_id}): {raw_msg}",
        error_type="api_error",
        status_code=code if isinstance(code, int) else None,
    )


class GeminiAdapter(VLMAdapter):
    """Official Google GenAI SDK adapter for real Gemini multimodal evaluations.

    Reads credentials strictly from the GEMINI_API_KEY environment variable.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_GEMINI_MODEL,
        max_rate_limit_retries: int = 2,
        retry_base_delay_s: float = 2.0,
        timeout_ms: int = 35_000,
    ) -> None:
        self.model_id = model_id
        self.provider = "gemini"
        self.evaluation_mode = EvaluationMode.REAL
        self.max_rate_limit_retries = max_rate_limit_retries
        self.retry_base_delay_s = retry_base_delay_s
        self.timeout_ms = timeout_ms

    def __repr__(self) -> str:
        return f"GeminiAdapter(model_id={self.model_id!r}, provider='gemini', mode='real')"

    def _build_client(self):
        api_key = get_secret("GEMINI_API_KEY")
        if not api_key:
            raise ModelAPIError(
                "GEMINI_API_KEY is not configured. "
                "Add GEMINI_API_KEY to your local .env file, shell environment, or Streamlit Secrets before running real Gemini evaluations.",
                error_type="missing_credentials",
                status_code=401,
            )
        try:
            from google import genai
            from google.genai import types as genai_types
        except ImportError as exc:
            raise ModelAPIError(
                "Official 'google-genai' SDK is not installed. Run: pip install google-genai",
                error_type="api_error",
            ) from exc

        use_vertex = (
            get_secret("GOOGLE_GENAI_USE_VERTEXAI").lower() in ("true", "1", "yes")
        )
        return genai.Client(
            vertexai=use_vertex,
            api_key=api_key,
            http_options=genai_types.HttpOptions(timeout=self.timeout_ms),
        )

    def test_connection(self) -> ConnectionTestResult:
        """Verify GEMINI_API_KEY and model reachability with a minimal text ping."""
        t0 = time.perf_counter()
        try:
            from google.genai import types as genai_types

            client = self._build_client()
            response = client.models.generate_content(
                model=self.model_id,
                contents='Reply with JSON only: {"status": "ok"}',
                config=genai_types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=32,
                    response_mime_type="application/json",
                ),
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            preview = (getattr(response, "text", None) or "").strip()[:120]
            if not preview:
                return ConnectionTestResult(
                    ok=False,
                    provider="gemini",
                    model_id=self.model_id,
                    latency_ms=elapsed_ms,
                    message=f"Connected to '{self.model_id}' but received an empty response.",
                    error_type="empty_response",
                )
            return ConnectionTestResult(
                ok=True,
                provider="gemini",
                model_id=self.model_id,
                latency_ms=elapsed_ms,
                message=f"Connected successfully to '{self.model_id}' via official Google GenAI SDK ({elapsed_ms:.0f} ms).",
                response_preview=preview,
            )
        except ModelAPIError as err:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ConnectionTestResult(
                ok=False,
                provider="gemini",
                model_id=self.model_id,
                latency_ms=elapsed_ms,
                message=str(err),
                error_type=err.error_type,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err = _classify_gemini_exception(exc, self.model_id)
            return ConnectionTestResult(
                ok=False,
                provider="gemini",
                model_id=self.model_id,
                latency_ms=elapsed_ms,
                message=str(err),
                error_type=err.error_type,
            )

    def predict(
        self,
        image_path: Path,
        prompt: str,
        question: QuestionSpec,
        task_id: str = "",
        variant: str = "base",
        chart_categories: list[str] | None = None,
    ) -> RawModelOutput:
        from google.genai import types as genai_types

        img_path = Path(image_path)
        if not img_path.exists():
            raise ModelAPIError(f"Chart image not found at '{img_path}'.", error_type="api_error")

        image_bytes = img_path.read_bytes()
        client = self._build_client()

        contents = [
            genai_types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
            prompt,
        ]
        config = genai_types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=256,
            response_mime_type="application/json",
        )

        last_err: ModelAPIError | None = None
        for attempt in range(self.max_rate_limit_retries + 1):
            t0 = time.perf_counter()
            try:
                response = client.models.generate_content(
                    model=self.model_id,
                    contents=contents,
                    config=config,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    raise ModelAPIError(
                        f"Gemini model '{self.model_id}' returned an empty response (possibly filtered).",
                        error_type="empty_response",
                    )
                return RawModelOutput(raw_text=text, latency_ms=elapsed_ms)
            except ModelAPIError as err:
                last_err = err
                if err.error_type in ("rate_limit", "network_error") and attempt < self.max_rate_limit_retries:
                    time.sleep(self.retry_base_delay_s * (attempt + 1))
                    client = self._build_client()
                    continue
                raise
            except Exception as exc:
                err = _classify_gemini_exception(exc, self.model_id)
                last_err = err
                if err.error_type in ("rate_limit", "network_error") and attempt < self.max_rate_limit_retries:
                    time.sleep(self.retry_base_delay_s * (attempt + 1))
                    client = self._build_client()
                    continue
                raise err from exc

        assert last_err is not None
        raise last_err


def test_gemini_connection(model_id: str = DEFAULT_GEMINI_MODEL) -> ConnectionTestResult:
    """Convenience helper to test the official Google GenAI SDK connection."""
    return GeminiAdapter(model_id=model_id).test_connection()


class OpenAICompatibleAdapter(VLMAdapter):
    """Adapter for OpenAI, OpenRouter, or local Ollama OpenAI-compatible endpoints."""

    def __init__(
        self,
        model_id: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        provider: str = "openai",
        timeout_s: float = 45.0,
    ) -> None:
        self.model_id = model_id
        self.provider = provider
        self.evaluation_mode = EvaluationMode.REAL
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _get_env_key(self) -> str:
        if self.provider == "openrouter":
            return os.getenv("OPENROUTER_API_KEY", "").strip()
        if self.provider == "ollama":
            return "ollama"
        return os.getenv("OPENAI_API_KEY", "").strip()

    def predict(
        self,
        image_path: Path,
        prompt: str,
        question: QuestionSpec,
        task_id: str = "",
        variant: str = "base",
        chart_categories: list[str] | None = None,
    ) -> RawModelOutput:
        api_key = self._get_env_key()
        if not api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            raise ModelAPIError(
                f"Missing API key environment variable for provider '{self.provider}'.",
                error_type="missing_credentials",
                status_code=401,
            )

        img_b64 = _encode_image_b64(image_path)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": self.model_id,
            "temperature": 0.0,
            "max_tokens": 200,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        },
                    ],
                }
            ],
        }

        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            err_type = "rate_limit" if status == 429 else "auth_error" if status in (401, 403) else "api_error"
            raise ModelAPIError(
                f"{self.provider} API returned HTTP {status} for '{self.model_id}'.",
                error_type=err_type,
                status_code=status,
            ) from exc
        except Exception as exc:
            raise ModelAPIError(
                f"{self.provider} API request failed: {exc}",
                error_type="network_error",
            ) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        content = data["choices"][0]["message"]["content"]
        return RawModelOutput(raw_text=content, latency_ms=round(elapsed_ms, 2))


class AnthropicAdapter(VLMAdapter):
    """Adapter for Anthropic Claude Vision Messages API (reads ANTHROPIC_API_KEY env var)."""

    def __init__(
        self,
        model_id: str = "claude-3-5-haiku-latest",
        timeout_s: float = 45.0,
    ) -> None:
        self.model_id = model_id
        self.provider = "anthropic"
        self.evaluation_mode = EvaluationMode.REAL
        self.timeout_s = timeout_s

    def predict(
        self,
        image_path: Path,
        prompt: str,
        question: QuestionSpec,
        task_id: str = "",
        variant: str = "base",
        chart_categories: list[str] | None = None,
    ) -> RawModelOutput:
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise ModelAPIError(
                "Missing ANTHROPIC_API_KEY environment variable.",
                error_type="missing_credentials",
                status_code=401,
            )

        img_b64 = _encode_image_b64(image_path)
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.model_id,
            "max_tokens": 200,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": img_b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }

        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            err_type = "rate_limit" if status == 429 else "auth_error" if status in (401, 403) else "api_error"
            raise ModelAPIError(
                f"Anthropic API returned HTTP {status} for '{self.model_id}'.",
                error_type=err_type,
                status_code=status,
            ) from exc
        except Exception as exc:
            raise ModelAPIError(f"Anthropic API request failed: {exc}", error_type="network_error") from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        text = data["content"][0]["text"]
        return RawModelOutput(raw_text=text, latency_ms=round(elapsed_ms, 2))


class MockVLMAdapter(VLMAdapter):
    """Deterministic simulated VLM adapter for credential-free local demos and tests."""

    PROFILES: dict[str, dict[str, float]] = {
        "mock-vlm-strong": {
            "perception_noise_px": 14.0,
            "prior_stubbornness": 0.08,
            "comparison_penalty": 0.05,
            "minimum_penalty": 0.04,
            "base_latency_ms": 18.0,
        },
        "mock-vlm-prior-biased": {
            "perception_noise_px": 18.0,
            "prior_stubbornness": 0.58,
            "comparison_penalty": 0.14,
            "minimum_penalty": 0.22,
            "base_latency_ms": 24.0,
        },
        "mock-vlm-fragile": {
            "perception_noise_px": 46.0,
            "prior_stubbornness": 0.28,
            "comparison_penalty": 0.30,
            "minimum_penalty": 0.25,
            "base_latency_ms": 14.0,
        },
    }

    def __init__(self, model_id: str = "mock-vlm-strong") -> None:
        if model_id not in self.PROFILES:
            raise ValueError(
                f"Unknown mock profile '{model_id}'. Choose from: {list(self.PROFILES)}"
            )
        self.model_id = model_id
        self.provider = "mock"
        self.evaluation_mode = EvaluationMode.MOCK
        self.cfg = self.PROFILES[model_id]
        self._base_memory: dict[str, str] = {}

    def _seed_rng(self, task_id: str, variant: str, image_path: Path) -> random.Random:
        digest = hashlib.sha256(
            f"{self.model_id}|{task_id}|{variant}|{image_path.name}".encode("utf-8")
        ).hexdigest()
        return random.Random(int(digest[:16], 16))

    def predict(
        self,
        image_path: Path,
        prompt: str,
        question: QuestionSpec,
        task_id: str = "",
        variant: str = "base",
        chart_categories: list[str] | None = None,
    ) -> RawModelOutput:
        t0 = time.perf_counter()
        rng = self._seed_rng(task_id, variant, image_path)

        img = cv2.imread(str(image_path))
        bars_h: list[int] = []
        if img is not None:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mask = (
                (hsv[:, :, 1] >= VERIFIER_MIN_SATURATION) & (hsv[:, :, 2] >= VERIFIER_MIN_VALUE)
            ).astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = [
                cv2.boundingRect(c)
                for c in contours
                if cv2.boundingRect(c)[2] >= 18 and cv2.boundingRect(c)[3] >= 10
            ]
            boxes.sort(key=lambda b: b[0])
            bars_h = [int(b[3]) for b in boxes]

        if variant == "counterfactual" and task_id in self._base_memory:
            stubborn_p = self.cfg["prior_stubbornness"]
            if question.question_type == QuestionType.MINIMUM:
                stubborn_p = min(0.85, stubborn_p + self.cfg["minimum_penalty"] * 0.6)
            elif question.question_type == QuestionType.COMPARISON:
                stubborn_p = min(0.85, stubborn_p + self.cfg["comparison_penalty"] * 0.5)
            if rng.random() < stubborn_p:
                chosen = self._base_memory[task_id]
                elapsed = (
                    self.cfg["base_latency_ms"]
                    + rng.uniform(2.0, 9.0)
                    + (time.perf_counter() - t0) * 1000.0
                )
                body = json.dumps(
                    {
                        "answer": chosen,
                        "reasoning": f"[Mock:{self.model_id}] Retained prior visual impression '{chosen}'.",
                    }
                )
                return RawModelOutput(raw_text=body, latency_ms=round(elapsed, 2))

        noise = self.cfg["perception_noise_px"]
        if question.question_type == QuestionType.MINIMUM:
            noise *= 1.0 + self.cfg["minimum_penalty"] * 2.0
        elif question.question_type == QuestionType.COMPARISON:
            noise *= 1.0 + self.cfg["comparison_penalty"] * 2.0

        ordered_cats = chart_categories or question.choices

        if question.question_type in (QuestionType.MAXIMUM, QuestionType.MINIMUM) and len(bars_h) == len(question.choices):
            noisy_scores = [h + rng.gauss(0.0, noise) for h in bars_h]
            if question.question_type == QuestionType.MAXIMUM:
                idx = max(range(len(noisy_scores)), key=lambda i: noisy_scores[i])
            else:
                idx = min(range(len(noisy_scores)), key=lambda i: noisy_scores[i])
            chosen = question.choices[idx]
        elif (
            question.question_type == QuestionType.COMPARISON
            and question.comparison_pair is not None
            and len(bars_h) == len(ordered_cats)
        ):
            cat_a, cat_b = question.comparison_pair
            h_map = dict(zip(ordered_cats, bars_h))
            score_a = h_map[cat_a] + rng.gauss(0.0, noise)
            score_b = h_map[cat_b] + rng.gauss(0.0, noise)
            chosen = cat_a if score_a >= score_b else cat_b
        else:
            chosen = rng.choice(question.choices)

        if variant == "base" and task_id:
            self._base_memory[task_id] = chosen

        elapsed = (
            self.cfg["base_latency_ms"]
            + rng.uniform(2.0, 12.0)
            + (time.perf_counter() - t0) * 1000.0
        )
        body = json.dumps(
            {
                "answer": chosen,
                "reasoning": f"[Mock:{self.model_id}] Estimated bar heights visually; selected '{chosen}'.",
            }
        )
        return RawModelOutput(raw_text=body, latency_ms=round(elapsed, 2))


def list_available_adapters() -> list[dict[str, str]]:
    """Return available mock and real adapters (never exposes secrets)."""
    gemini_ready = is_gemini_api_key_configured()
    adapters: list[dict[str, str]] = [
        {
            "model_id": mid,
            "provider": "gemini",
            "evaluation_mode": EvaluationMode.REAL.value,
            "status": "ready (GEMINI_API_KEY set)" if gemini_ready else "requires GEMINI_API_KEY",
        }
        for mid in SUPPORTED_GEMINI_MODELS
    ]
    adapters.extend(
        [
            {
                "model_id": "mock-vlm-strong",
                "provider": "mock",
                "evaluation_mode": EvaluationMode.MOCK.value,
                "status": "ready (offline mock)",
            },
            {
                "model_id": "mock-vlm-prior-biased",
                "provider": "mock",
                "evaluation_mode": EvaluationMode.MOCK.value,
                "status": "ready (offline mock)",
            },
            {
                "model_id": "mock-vlm-fragile",
                "provider": "mock",
                "evaluation_mode": EvaluationMode.MOCK.value,
                "status": "ready (offline mock)",
            },
        ]
    )
    if os.getenv("OPENAI_API_KEY"):
        adapters.append(
            {
                "model_id": "gpt-4o-mini",
                "provider": "openai",
                "evaluation_mode": EvaluationMode.REAL.value,
                "status": "ready (OPENAI_API_KEY set)",
            }
        )
    if os.getenv("ANTHROPIC_API_KEY"):
        adapters.append(
            {
                "model_id": "claude-3-5-haiku-latest",
                "provider": "anthropic",
                "evaluation_mode": EvaluationMode.REAL.value,
                "status": "ready (ANTHROPIC_API_KEY set)",
            }
        )
    return adapters


def create_adapter(
    model_id: str,
    provider: str | None = None,
    base_url: str | None = None,
) -> VLMAdapter:
    """Factory function to instantiate a VLM adapter strictly using env-var credentials."""
    if model_id in MockVLMAdapter.PROFILES or provider == "mock":
        return MockVLMAdapter(model_id=model_id)

    resolved_provider = provider
    if resolved_provider is None:
        lower = model_id.lower()
        if "gemini" in lower and "/" not in lower:
            resolved_provider = "gemini"
        elif "claude" in lower and "/" not in lower:
            resolved_provider = "anthropic"
        elif "/" in lower and os.getenv("OPENROUTER_API_KEY"):
            resolved_provider = "openrouter"
        else:
            resolved_provider = "openai"

    if resolved_provider == "gemini":
        return GeminiAdapter(model_id=model_id)
    if resolved_provider == "anthropic":
        return AnthropicAdapter(model_id=model_id)
    if resolved_provider == "openrouter":
        return OpenAICompatibleAdapter(
            model_id=model_id,
            base_url=base_url or "https://openrouter.ai/api/v1",
            provider="openrouter",
        )
    if resolved_provider == "ollama":
        return OpenAICompatibleAdapter(
            model_id=model_id,
            base_url=base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            provider="ollama",
        )
    return OpenAICompatibleAdapter(
        model_id=model_id,
        base_url=base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        provider="openai",
    )
