"""Deterministic answer normalization and scoring for multimodal model responses."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from visubench.schemas import QuestionSpec


@dataclass(frozen=True)
class NormalizedScore:
    normalized_answer: str | None
    parse_method: str
    is_correct: bool
    reasoning: str | None


def build_eval_prompt(question: QuestionSpec) -> str:
    """Build a standardized, strict JSON-output prompt for VLM evaluation."""
    choices_str = ", ".join(f'"{c}"' for c in question.choices)
    return (
        f"{question.prompt}\n\n"
        f"Valid answers: [{choices_str}]\n"
        f'Respond ONLY with a JSON object in this exact format:\n'
        f'{{"answer": "<one exact valid answer>", "reasoning": "<brief visual explanation>"}}'
    )


def _clean_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.strip().lower()).strip()


def _match_choice(candidate: str, choices: list[str]) -> str | None:
    cleaned = _clean_token(candidate)
    if not cleaned:
        return None
    choice_map = {_clean_token(c): c for c in choices}
    if cleaned in choice_map:
        return choice_map[cleaned]
    return None


def _extract_json_block(raw_text: str) -> dict | None:
    text = raw_text.strip()
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def normalize_and_score(
    raw_response: str,
    valid_choices: list[str],
    ground_truth: str,
) -> NormalizedScore:
    """Deterministically normalize a free-form or JSON VLM answer and grade it."""
    gt_clean = _clean_token(ground_truth)
    reasoning: str | None = None

    # 1. Preferred path: structured JSON payload
    payload = _extract_json_block(raw_response)
    if payload is not None:
        raw_ans = payload.get("answer")
        raw_reason = payload.get("reasoning")
        if isinstance(raw_reason, str):
            reasoning = raw_reason.strip()
        if isinstance(raw_ans, str):
            matched = _match_choice(raw_ans, valid_choices)
            if matched is not None:
                return NormalizedScore(
                    normalized_answer=matched,
                    parse_method="json_exact",
                    is_correct=(_clean_token(matched) == gt_clean),
                    reasoning=reasoning,
                )

    # 2. Direct exact text match
    direct = _match_choice(raw_response, valid_choices)
    if direct is not None:
        return NormalizedScore(
            normalized_answer=direct,
            parse_method="text_exact",
            is_correct=(_clean_token(direct) == gt_clean),
            reasoning=reasoning,
        )

    # 3. Unambiguous word-boundary scan over valid choices in prose
    cleaned_full = _clean_token(raw_response)
    hits: list[tuple[int, str]] = []
    for choice in valid_choices:
        c_clean = _clean_token(choice)
        if not c_clean:
            continue
        matches = list(re.finditer(rf"\b{re.escape(c_clean)}\b", cleaned_full))
        if matches:
            hits.append((matches[-1].start(), choice))

    if len(hits) == 1:
        matched = hits[0][1]
        return NormalizedScore(
            normalized_answer=matched,
            parse_method="prose_unique_match",
            is_correct=(_clean_token(matched) == gt_clean),
            reasoning=reasoning or raw_response.strip()[:240],
        )

    # Check explicit conclusion phrases like "answer is X" if multiple categories were mentioned
    conclusion = re.search(
        r"(?:answer|winner|highest|lowest|higher)\s*(?:is|:)\s*['\"]?([a-zA-Z0-9 _-]+)",
        raw_response,
        flags=re.IGNORECASE,
    )
    if conclusion:
        tail = conclusion.group(1)
        for choice in valid_choices:
            if _clean_token(choice) and _clean_token(choice) in _clean_token(tail):
                return NormalizedScore(
                    normalized_answer=choice,
                    parse_method="prose_conclusion_match",
                    is_correct=(_clean_token(choice) == gt_clean),
                    reasoning=reasoning or raw_response.strip()[:240],
                )

    return NormalizedScore(
        normalized_answer=None,
        parse_method="unparseable",
        is_correct=False,
        reasoning=reasoning or raw_response.strip()[:240],
    )

