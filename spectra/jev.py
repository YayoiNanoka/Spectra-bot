"""Async System One / OpenAI Decisions router client.

Sends a single-shot HTTP POST to a System One or OpenAI Decisions compatible
endpoint with structured ``should_reply`` / ``effort`` or memory reranking
questions and degrades safely on any network, timeout, refusal, or schema error
so online chat never stalls.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

import httpx
from tenacity import wait_fixed

from spectra.config import (
    DEFAULT_DIARY_JEV_WORTH_FALSE,
    DEFAULT_DIARY_JEV_WORTH_INSTRUCTIONS,
    DEFAULT_DIARY_JEV_WORTH_TRUE,
    DEFAULT_JEV_CONTINUITY_FALSE_CRITERIA,
    DEFAULT_JEV_CONTINUITY_INSTRUCTIONS,
    DEFAULT_JEV_CONTINUITY_TRUE_CRITERIA,
    DEFAULT_JEV_EFFORT_DEFAULT_CRITERIA,
    DEFAULT_JEV_EFFORT_HIGH_CRITERIA,
    DEFAULT_JEV_EFFORT_INSTRUCTIONS,
    DEFAULT_JEV_LOW_VALUE_FALSE,
    DEFAULT_JEV_LOW_VALUE_PROMPT,
    DEFAULT_JEV_LOW_VALUE_TRUE,
    DEFAULT_JEV_REPLY_FALSE_CRITERIA,
    DEFAULT_JEV_REPLY_INSTRUCTIONS,
    DEFAULT_JEV_REPLY_TRUE_CRITERIA,
    DEFAULT_JEV_RERANK_FALSE_CRITERIA,
    DEFAULT_JEV_RERANK_INSTRUCTIONS,
    DEFAULT_JEV_RERANK_TRUE_CRITERIA,
    DEFAULT_JEV_STILL_FITS_FALSE,
    DEFAULT_JEV_STILL_FITS_INSTRUCTIONS,
    DEFAULT_JEV_STILL_FITS_TRUE,
    DEFAULT_STICKER_JEV_NONE_CRITERIA,
    DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS,
    JevConfig,
    JevPromptsConfig,
)
from spectra.model_transport import (
    ModelHttpTransport,
    OpenAIChatTransport,
    RetryPolicy,
    parse_token_usage,
)
from spectra.providers import (
    DecisionEndpointProfile,
    DecisionProtocol,
    build_decision_payload,
    normalize_decision_answers,
    resolve_decision_endpoint,
    resolve_decision_profile,
    resolve_openai_compat,
)
from spectra.usage import UsageCallback, UsageRecord, emit_usage

logger = logging.getLogger(__name__)

EffortLevel = Literal["default", "high"]

_JEV_OPERATION_SCENES: dict[str, str] = {
    "evaluate": "jev_gate",
    "evaluate_continuity": "jev_continuity",
    "rerank_memories": "jev_rerank",
    "select_sticker": "jev_sticker",
    "evaluate_sticker_collect": "jev_sticker_collect",
    "evaluate_diary_worth": "jev_diary",
    "still_fits": "jev_still_fits",
    "post_draft": "jev_post_draft",
}

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_JSON_DECODER = json.JSONDecoder()
_JEV_CONNECT_RETRY_POLICY = RetryPolicy(
    max_retries=1,
    retryable_statuses=frozenset(),
    retry_on_timeout=True,
    retry_on_read_timeout=False,
    retry_on_transport_error=True,
    retry_on_server_error=False,
    wait=wait_fixed(0.1),
)


def _extract_jev_usage(usage: Any) -> tuple[int, int, int, int]:
    """Extract ``(input, cached, output, reasoning)`` token counts from usage."""
    parsed = parse_token_usage(usage)
    return (
        parsed.input_tokens,
        parsed.cached_tokens,
        parsed.output_tokens,
        parsed.reasoning_tokens,
    )


def _extract_question_options(
    spec: Mapping[str, Any],
) -> tuple[list[str], dict[str, str]]:
    """Extract ordered option keys and optional descriptions for choice/enum specs."""
    criteria = spec.get("criteria")
    if isinstance(criteria, Mapping) and criteria:
        keys = [str(k) for k in criteria]
        descs = {str(k): str(v).strip() for k, v in criteria.items()}
        return keys, descs

    options = spec.get("options")
    if isinstance(options, Mapping) and options:
        keys = [str(k) for k in options]
        descs = {str(k): str(v).strip() for k, v in options.items()}
        return keys, descs
    if isinstance(options, Sequence) and not isinstance(options, str | bytes):
        keys = [str(o).strip() for o in options if str(o).strip()]
        return keys, {}
    return [], {}


def _build_openai_chat_system_prompt(
    questions: Mapping[str, Mapping[str, Any]],
) -> str:
    """Build a deterministic, Prefix-Cache-friendly system prompt for decisions.

    All static evaluator rules, question definitions, criteria, and the strict
    JSON output schema live in the ``system`` message so dynamic ``state`` JSON
    in the ``user`` message never invalidates the cached prefix.
    """
    lines: list[str] = [
        "你是高精度的结构化 JSON 决策评估器。",
        (
            "请阅读用户消息中的动态 `state` JSON，一次性评估下方全部问题，"
            "并严格只输出一个合法 JSON 对象。"
        ),
        "严禁输出 Markdown 代码块、解释文字、注释或任何额外字段。",
        "",
        "## 问题定义",
    ]
    schema_answers: dict[str, Any] = {}

    for key, spec in questions.items():
        q_type = str(spec.get("type") or "").strip().lower()
        instructions = str(spec.get("instructions") or "").strip()
        if q_type in ("noul", "predicate", "boolean"):
            lines.append(f"- `{key}` (type: boolean)")
            if instructions:
                lines.append(f"  - 指令：{instructions}")
            criteria = spec.get("criteria")
            if isinstance(criteria, Mapping):
                true_desc = str(criteria.get("true") or "").strip()
                false_desc = str(criteria.get("false") or "").strip()
                if true_desc:
                    lines.append(f"  - true 判据：{true_desc}")
                if false_desc:
                    lines.append(f"  - false 判据：{false_desc}")
            schema_answers[key] = {"probability": 0.0}
        elif q_type in ("choice", "enum"):
            options, descs = _extract_question_options(spec)
            lines.append(f"- `{key}` (type: enum)")
            if instructions:
                lines.append(f"  - 指令：{instructions}")
            if options:
                lines.append(
                    f"  - 可选值（必须严格使用以下之一）：{', '.join(options)}"
                )
                for opt in options:
                    desc = descs.get(opt, "")
                    if desc:
                        lines.append(f"    - `{opt}`: {desc}")
            schema_answers[key] = {
                "choice": "|".join(options) if options else "",
                "confidence": 0.0,
            }
        else:
            lines.append(f"- `{key}` (type: {q_type or 'unknown'})")
            if instructions:
                lines.append(f"  - 指令：{instructions}")
            schema_answers[key] = {"probability": 0.0}

    schema_example = json.dumps(
        {"answers": schema_answers},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    lines.extend(
        [
            "",
            "## 输出 JSON Schema 约定",
            '- 必须返回根对象 `{"answers": {...}}`，且包含上述全部问题键。',
            (
                '- `boolean` 题返回 `{"probability": <0.0~1.0浮点数>}`，'
                "表示判定为 true 的概率。"
            ),
            (
                '- `enum` 题返回 `{"choice": "<合法选项键>", '
                '"confidence": <0.0~1.0浮点数>}`。'
            ),
            f"- 目标结构示例：{schema_example}",
        ]
    )
    return "\n".join(lines)


def _extract_chat_message_text(data: Mapping[str, Any]) -> str | None:
    """Extract assistant text content from an OpenAI Chat Completions payload."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, Mapping):
        return None
    message = first.get("message")
    if not isinstance(message, Mapping):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts) if parts else None
    return None


def _parse_json_object_from_text(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from bare JSON, markdown fences, or embedded ``{...}``."""
    cleaned = text.strip()
    if not cleaned:
        return None

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    start = cleaned.find("{")
    while start != -1:
        try:
            obj, _ = _JSON_DECODER.raw_decode(cleaned, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start = cleaned.find("{", start + 1)

    return None


def _coerce_openai_chat_probability(value: Any) -> float | None:
    """Coerce flexible LLM boolean/probability outputs into ``[0.0, 1.0]``."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0

    if isinstance(value, int | float):
        num = float(value)
        if not math.isfinite(num):
            return None
        if 1.0 < num <= 100.0:
            num = num / 100.0
        return max(0.0, min(1.0, num))

    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("true", "yes", "是"):
            return 1.0
        if cleaned in ("false", "no", "否"):
            return 0.0
        if cleaned.endswith("%"):
            try:
                num = float(cleaned[:-1].strip())
            except ValueError:
                return None
            if not math.isfinite(num):
                return None
            return max(0.0, min(1.0, num / 100.0))
        try:
            num = float(cleaned)
        except ValueError:
            return None
        if not math.isfinite(num):
            return None
        if 1.0 < num <= 100.0:
            num = num / 100.0
        return max(0.0, min(1.0, num))

    if isinstance(value, Mapping):
        for field in ("probability", "noul", "score", "answer", "value"):
            if field in value and value[field] is not None:
                prob = _coerce_openai_chat_probability(value[field])
                if prob is not None:
                    return prob
        return None

    return None


def _normalize_openai_chat_choice(
    raw_val: Any,
    valid_options: Sequence[str],
) -> dict[str, Any] | None:
    """Validate and normalize an enum/choice answer with case-insensitive match."""
    if not valid_options:
        return None
    exact_set = set(valid_options)
    lower_map = {opt.lower(): opt for opt in valid_options}

    def _match(candidate: Any) -> str | None:
        if not isinstance(candidate, str):
            return None
        stripped = candidate.strip()
        if stripped in exact_set:
            return stripped
        return lower_map.get(stripped.lower())

    if isinstance(raw_val, str):
        matched = _match(raw_val)
        return {"choice": matched} if matched is not None else None

    if not isinstance(raw_val, Mapping):
        return None

    raw_probs = raw_val.get("probabilities")
    if isinstance(raw_probs, Mapping):
        probs_map: dict[str, float] = {}
        for k, v in raw_probs.items():
            matched_k = _match(k)
            if matched_k is None:
                continue
            prob = _coerce_openai_chat_probability(v)
            if prob is None:
                return None
            probs_map[matched_k] = prob
        if probs_map:
            chosen = _match(raw_val.get("choice"))
            if chosen is None or chosen not in probs_map:
                chosen = max(probs_map, key=probs_map.__getitem__)
            return {
                "choice": chosen,
                "confidence": probs_map[chosen],
                "probabilities": probs_map,
            }

    matched_choice: str | None = None
    for field in ("choice", "answer", "value", "selected"):
        if field in raw_val:
            matched_choice = _match(raw_val[field])
            if matched_choice is not None:
                break
    if matched_choice is None:
        return None

    result: dict[str, Any] = {"choice": matched_choice}
    for conf_field in ("confidence", "probability"):
        if conf_field in raw_val and raw_val[conf_field] is not None:
            conf = _coerce_openai_chat_probability(raw_val[conf_field])
            if conf is not None:
                result["confidence"] = conf
            break
    return result


def _normalize_openai_chat_answers(
    parsed: Mapping[str, Any],
    questions: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Normalize parsed LLM JSON object into Jev-compatible ``answers`` dict."""
    raw_answers = parsed.get("answers")
    source: Mapping[str, Any] = (
        raw_answers if isinstance(raw_answers, Mapping) else parsed
    )

    normalized: dict[str, Any] = {}
    for q_name, q_spec in questions.items():
        if q_name not in source:
            continue
        raw_val = source[q_name]
        q_type = str(q_spec.get("type") or "").strip().lower()
        if q_type in ("noul", "predicate", "boolean"):
            prob = _coerce_openai_chat_probability(raw_val)
            if prob is not None:
                normalized[q_name] = {
                    "probability": prob,
                    "answer": prob >= 0.5,
                }
        elif q_type in ("choice", "enum"):
            valid_options, _ = _extract_question_options(q_spec)
            choice_obj = _normalize_openai_chat_choice(raw_val, valid_options)
            if choice_obj is not None:
                normalized[q_name] = choice_obj
    return normalized


def resolve_jev_endpoint(base_url: str) -> str:
    """Resolve the full decision POST endpoint URL from ``base_url``.

    Delegates to :func:`spectra.providers.resolve_decision_endpoint` using
    automatic gateway/protocol detection.
    """
    return resolve_decision_endpoint(base_url)


def _prompt_or_default(value: str | None, default: str) -> str:
    if value is None:
        return default
    cleaned = value.strip()
    return cleaned or default


def _build_questions(
    *,
    include_should_reply: bool,
    prompts: JevPromptsConfig | None = None,
) -> dict[str, Any]:
    questions: dict[str, Any] = {}
    if include_should_reply:
        questions["should_reply"] = {
            "type": "noul",
            "instructions": _prompt_or_default(
                prompts.reply_instructions if prompts is not None else None,
                DEFAULT_JEV_REPLY_INSTRUCTIONS,
            ),
            "criteria": {
                "true": _prompt_or_default(
                    prompts.reply_true_criteria if prompts is not None else None,
                    DEFAULT_JEV_REPLY_TRUE_CRITERIA,
                ),
                "false": _prompt_or_default(
                    prompts.reply_false_criteria if prompts is not None else None,
                    DEFAULT_JEV_REPLY_FALSE_CRITERIA,
                ),
            },
        }
    questions["effort"] = {
        "type": "choice",
        "instructions": _prompt_or_default(
            prompts.effort_instructions if prompts is not None else None,
            DEFAULT_JEV_EFFORT_INSTRUCTIONS,
        ),
        "criteria": {
            "default": _prompt_or_default(
                prompts.effort_default_criteria if prompts is not None else None,
                DEFAULT_JEV_EFFORT_DEFAULT_CRITERIA,
            ),
            "high": _prompt_or_default(
                prompts.effort_high_criteria if prompts is not None else None,
                DEFAULT_JEV_EFFORT_HIGH_CRITERIA,
            ),
        },
    }
    return questions


def _build_rerank_questions(
    count: int,
    *,
    prompts: JevPromptsConfig | None = None,
) -> dict[str, dict[str, Any]]:
    template = _prompt_or_default(
        prompts.rerank_instructions if prompts is not None else None,
        DEFAULT_JEV_RERANK_INSTRUCTIONS,
    )
    true_criteria = _prompt_or_default(
        prompts.rerank_true_criteria if prompts is not None else None,
        DEFAULT_JEV_RERANK_TRUE_CRITERIA,
    )
    false_criteria = _prompt_or_default(
        prompts.rerank_false_criteria if prompts is not None else None,
        DEFAULT_JEV_RERANK_FALSE_CRITERIA,
    )
    return {
        f"m{i}": {
            "type": "noul",
            "instructions": template.replace("{index}", str(i)),
            "criteria": {
                "true": true_criteria,
                "false": false_criteria,
            },
        }
        for i in range(count)
    }


def _build_continuity_questions(
    prompts: JevPromptsConfig | None = None,
) -> dict[str, dict[str, Any]]:
    return {
        "should_continue": {
            "type": "noul",
            "instructions": _prompt_or_default(
                prompts.continuity_instructions if prompts is not None else None,
                DEFAULT_JEV_CONTINUITY_INSTRUCTIONS,
            ),
            "criteria": {
                "true": _prompt_or_default(
                    prompts.continuity_true_criteria if prompts is not None else None,
                    DEFAULT_JEV_CONTINUITY_TRUE_CRITERIA,
                ),
                "false": _prompt_or_default(
                    prompts.continuity_false_criteria if prompts is not None else None,
                    DEFAULT_JEV_CONTINUITY_FALSE_CRITERIA,
                ),
            },
        }
    }


def _parse_probability(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    prob = float(value)
    if not math.isfinite(prob):
        return None
    return max(0.0, min(1.0, prob))


def _parse_predicate_answer(
    raw_answer: Any,
    *,
    protocol: DecisionProtocol,
) -> float | None:
    """Extract a clamped probability from a predicate/noul decision answer."""
    if protocol == "openai_decision":
        if not isinstance(raw_answer, Mapping) or raw_answer.get("type") != "predicate":
            return None
        return _parse_probability(raw_answer.get("probability"))

    if isinstance(raw_answer, Mapping):
        if "noul" in raw_answer:
            return _parse_probability(raw_answer["noul"])
        if "probability" in raw_answer:
            return _parse_probability(raw_answer["probability"])
        return None
    return _parse_probability(raw_answer)


def _degraded_decision(*, include_should_reply: bool) -> JevDecision:
    return JevDecision(
        should_reply=not include_should_reply,
        effort="default",
        degraded=True,
    )


def _degraded_rerank() -> JevRerankResult:
    return JevRerankResult(ranked_indices=(), scores={}, degraded=True)


def _degraded_continuity() -> JevContinuityResult:
    return JevContinuityResult(should_continue=False, degraded=True)


_STICKER_CANDIDATE_MAX_CHARS = 60
_STICKER_RECENT_MSG_MAX_CHARS = 120
_STICKER_RECENT_MSG_LIMIT = 6
_STICKER_REPLY_MAX_CHARS = 300
_STICKER_QUERY_MAX_CHARS = 80


@dataclass(slots=True, frozen=True)
class JevStickerCollectResult:
    """Outcome of a single-shot Jev ``noul`` check for auto-collecting a sticker."""

    should_collect: bool
    probability: float | None = None
    model: str = ""
    input_tokens: int = 0
    degraded: bool = False


def _degraded_sticker_select() -> JevStickerSelectResult:
    return JevStickerSelectResult(
        selected_index=None,
        selected_key="none",
        degraded=True,
    )


def _format_sticker_candidate(index: int, cand: Mapping[str, Any]) -> str:
    """Format a compact 40~60 char candidate summary for Jev criteria.

    Priority: core action/scene description > OCR text > usage scenarios >
    emotion tags. Never includes DB IDs, file paths, similarity scores, or use
    counts.
    """
    parts: list[str] = []
    budget = _STICKER_CANDIDATE_MAX_CHARS

    def _append_part(piece: str, *, allow_truncate: bool = False) -> None:
        nonlocal budget
        text = piece.strip()
        if not text:
            return
        sep_cost = 1 if parts else 0
        if len(text) + sep_cost <= budget:
            parts.append(text)
            budget -= len(text) + sep_cost
        elif allow_truncate and budget > sep_cost + 4:
            allowed = budget - sep_cost
            parts.append(text[:allowed].rstrip("，、； "))
            budget = 0

    desc = str(cand.get("description") or "").strip()
    if desc:
        _append_part(desc[:36], allow_truncate=True)

    ocr = str(cand.get("ocr_text") or "").strip()
    if ocr:
        _append_part(f"配字:{ocr[:16]}", allow_truncate=True)

    for field, label, cap in (
        ("usage_scenarios", "场景", 2),
        ("emotion_tags", "情绪", 3),
    ):
        if budget <= 4:
            break
        vals = cand.get(field)
        if isinstance(vals, Sequence) and not isinstance(vals, str | bytes):
            clean = [str(v).strip() for v in vals if str(v).strip()][:cap]
            if not clean:
                continue
            sep_cost = 1 if parts else 0
            chosen_vals: list[str] = []
            for item in clean:
                candidate_piece = f"{label}:{'/'.join([*chosen_vals, item])}"
                if len(candidate_piece) + sep_cost <= budget:
                    chosen_vals.append(item)
                else:
                    break
            if chosen_vals:
                _append_part(f"{label}:{'/'.join(chosen_vals)}", allow_truncate=False)

    return "；".join(parts) if parts else f"候选表情 {index}"


def _parse_sticker_choice(
    raw_selected: Any,
    *,
    valid_keys: tuple[str, ...],
    protocol: DecisionProtocol,
) -> tuple[str, float | None] | None:
    if not isinstance(raw_selected, Mapping):
        return None
    if protocol == "openai_decision" and raw_selected.get("type") != "choice":
        return None
    valid_set = set(valid_keys)

    raw_choice = raw_selected.get("choice")
    choice_valid = isinstance(raw_choice, str) and raw_choice in valid_set
    if raw_choice is not None and not choice_valid:
        return None

    probs = raw_selected.get("probabilities")
    if probs is not None:
        if not isinstance(probs, Mapping):
            return None
        prob_map: dict[str, float] = {}
        for k, raw_p in probs.items():
            if not isinstance(k, str) or k not in valid_set:
                return None
            if isinstance(raw_p, bool) or not isinstance(raw_p, int | float):
                return None
            val = float(raw_p)
            if not math.isfinite(val) or val < 0.0 or val > 1.0:
                return None
            prob_map[k] = val
        if not prob_map:
            return None
        if sum(prob_map.values()) <= 0.0:
            return "none", prob_map.get("none", 0.0)

        prob_none = prob_map.get("none")
        cand_scores = [(k, p) for k, p in prob_map.items() if k != "none"]
        best_cand_key: str | None = None
        best_cand_prob = -1.0
        if cand_scores:
            best_cand_key, best_cand_prob = max(cand_scores, key=lambda item: item[1])

        # Whenever ``none`` wins or ties with the best candidate, return ``none``.
        if prob_none is not None and prob_none >= best_cand_prob:
            return "none", prob_none

        if choice_valid:
            assert isinstance(raw_choice, str)
            if raw_choice == "none":
                return "none", prob_none
            choice_prob = prob_map.get(raw_choice)
            if choice_prob is None:
                return "none", None
            if prob_none is not None and prob_none >= choice_prob:
                return "none", prob_none
            if best_cand_key is not None and best_cand_prob > choice_prob + 1e-6:
                return "none", None
            return raw_choice, choice_prob

        if best_cand_key is None:
            return "none", prob_none
        return best_cand_key, best_cand_prob

    if not choice_valid:
        return None
    assert isinstance(raw_choice, str)
    raw_conf = raw_selected.get("confidence")
    if raw_conf is not None:
        conf = _parse_probability(raw_conf)
        if conf is None:
            return None
        return raw_choice, conf
    return raw_choice, None


@dataclass(slots=True, frozen=True)
class _NormalizedDecisionResponse:
    """Internal normalized decision response payload."""

    answers: dict[str, Any]
    model: str
    input_tokens: int
    input_payload: dict[str, Any] | None = None
    raw_response: dict[str, Any] | None = None


@dataclass(slots=True, frozen=True)
class JevDecision:
    """Normalized outcome of a single System One / Jev evaluation call."""

    should_reply: bool
    effort: EffortLevel
    reply_probability: float | None = None
    high_effort_probability: float | None = None
    model: str = ""
    input_tokens: int = 0
    degraded: bool = False
    input_payload: dict[str, Any] | None = None
    raw_response: dict[str, Any] | None = None


@dataclass(slots=True, frozen=True)
class JevRerankResult:
    """Normalized outcome of a single-shot Jev memory reranking call."""

    ranked_indices: tuple[int, ...]
    scores: dict[int, float]
    model: str = ""
    input_tokens: int = 0
    degraded: bool = False


@dataclass(slots=True, frozen=True)
class JevContinuityResult:
    """Normalized outcome of a single-shot Jev episode continuity check."""

    should_continue: bool
    probability: float | None = None
    model: str = ""
    input_tokens: int = 0
    degraded: bool = False
    input_payload: dict[str, Any] | None = None
    raw_response: dict[str, Any] | None = None


@dataclass(slots=True, frozen=True)
class JevStickerSelectResult:
    """Normalized outcome of a single-shot Jev sticker selection call."""

    selected_index: int | None
    selected_key: str
    probability: float | None = None
    model: str = ""
    input_tokens: int = 0
    degraded: bool = False


@dataclass(slots=True, frozen=True)
class StillFitsResult:
    """Normalized outcome of a pre-send ``still_fits`` stale-reply check."""

    still_fits: bool
    probability: float | None = None
    model: str = ""
    input_tokens: int = 0
    degraded: bool = False
    input_payload: dict[str, Any] | None = None
    raw_response: dict[str, Any] | None = None
    error: str | None = None


@dataclass(slots=True, frozen=True)
class PostDraftResult:
    """Normalized outcome of a pre-send dual post-draft gate check."""

    still_fits: bool = True
    still_fits_prob: float | None = None
    meaningful: bool = True
    meaningful_prob: float | None = None
    model: str = ""
    input_tokens: int = 0
    degraded: bool = False
    input_payload: dict[str, Any] | None = None
    raw_response: dict[str, Any] | None = None
    error: str | None = None


class JevClient:
    """Async HTTP client for System One / Jev decision routing and reranking.

    Args:
        config: Dedicated :class:`spectra.config.JevConfig` instance.
        http_client: Optional externally managed :class:`httpx.AsyncClient`
            (e.g. for tests using :class:`httpx.MockTransport`). When omitted,
            a persistent client is created lazily for HTTP Keep-Alive reuse and
            closed by :meth:`close`.
    """

    def __init__(
        self,
        config: JevConfig,
        http_client: httpx.AsyncClient | None = None,
        *,
        usage_callback: UsageCallback | None = None,
    ) -> None:
        self._config = config
        self._closed = False
        self._usage_callback = usage_callback
        self._api_key = config.api_key.strip()
        self._profile: DecisionEndpointProfile = resolve_decision_profile(config)
        self._endpoint = self._profile.endpoint_url
        self._transport = ModelHttpTransport(
            http_client=http_client,
            default_timeout_sec=config.timeout_sec,
        )
        self._chat_transport: OpenAIChatTransport | None = None
        if self._profile.protocol == "openai_chat":
            compat = resolve_openai_compat(
                base_url=config.base_url,
                model=self._profile.model,
                custom_headers=config.custom_headers,
                extra_body=config.openai_chat_extra_body,
            )
            self._chat_transport = OpenAIChatTransport(
                profile=compat,
                model=self._profile.model,
                api_key=self._api_key,
                default_session="spectra:jev",
                transport=self._transport,
            )
            if self._chat_transport.endpoint_url:
                self._endpoint = self._chat_transport.endpoint_url

    def set_usage_callback(self, callback: UsageCallback | None) -> None:
        """Attach or replace the model usage telemetry callback."""
        self._usage_callback = callback

    @property
    def _http_client(self) -> httpx.AsyncClient | None:
        return self._transport.http_client

    @property
    def endpoint(self) -> str:
        """Return the resolved decision POST endpoint URL."""
        return self._endpoint

    @property
    def protocol(self) -> DecisionProtocol:
        """Return the resolved wire protocol."""
        return self._profile.protocol

    @property
    def profile(self) -> DecisionEndpointProfile:
        """Return the full resolved :class:`DecisionEndpointProfile`."""
        return self._profile

    @property
    def is_configured(self) -> bool:
        """Return whether this client has a usable Jev decision endpoint."""
        return bool(self._config.is_configured and self._endpoint)

    def _get_http_client(self) -> httpx.AsyncClient:
        return self._transport.get_http_client()

    async def close(self) -> None:
        """Close the owned HTTP client idempotently."""
        self._closed = True
        await self._transport.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def _post_decision(
        self,
        *,
        state: Mapping[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
        operation: str,
        debug_out: dict[str, Any] | None = None,
    ) -> _NormalizedDecisionResponse | None:
        if self._closed:
            logger.warning("JevClient.%s called after close(); degrading.", operation)
            return None

        if not self._config.is_configured or not self._endpoint:
            logger.warning("JevClient is not configured; degrading %s.", operation)
            return None

        headers = dict(self._profile.headers)
        if "content-type" not in {k.lower() for k in headers}:
            headers["Content-Type"] = "application/json"

        scene = _JEV_OPERATION_SCENES.get(operation, f"jev_{operation}")
        fallback_model = self._profile.model or self._config.model.strip() or "jev"
        started = time.monotonic()

        if self._profile.protocol == "openai_chat":
            return await self._post_openai_chat_decision(
                state=state,
                questions=questions,
                operation=operation,
                headers=headers,
                scene=scene,
                fallback_model=fallback_model,
                started=started,
                debug_out=debug_out,
            )

        async def _report_error() -> None:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            await emit_usage(
                self._usage_callback,
                UsageRecord(
                    kind="jev",
                    scene=scene,
                    model=fallback_model,
                    ok=False,
                    latency_ms=latency_ms,
                ),
            )

        try:
            payload = build_decision_payload(
                self._profile,
                state=state,
                questions=questions,
            )
        except Exception as exc:
            await _report_error()
            logger.warning(
                "Jev %s failed to build payload (%s: %s); degrading.",
                operation,
                type(exc).__name__,
                exc,
            )
            return None

        if debug_out is not None:
            debug_out["input_payload"] = payload

        resp = await self._transport.post_json(
            self._endpoint,
            payload,
            headers,
            timeout_sec=self._config.timeout_sec,
            retry_policy=_JEV_CONNECT_RETRY_POLICY,
            scene=scene,
            role_label=f"jev:{operation}",
            protocol=self._profile.protocol,
            model=fallback_model,
            secrets=(self._api_key,) if self._api_key else (),
        )
        if not resp.ok or resp.data is None:
            await _report_error()
            return None

        raw_response = resp.data
        if debug_out is not None:
            debug_out["raw_response"] = raw_response

        answers = normalize_decision_answers(
            raw_response, protocol=self._profile.protocol
        )
        if answers is None:
            await _report_error()
            logger.warning(
                "Jev %s response (%s) missing or invalid 'answers'; degrading.",
                operation,
                self._profile.protocol,
            )
            return None

        raw_model = raw_response.get("model")
        model = raw_model if isinstance(raw_model, str) else ""

        usage = resp.usage
        latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
        await emit_usage(
            self._usage_callback,
            UsageRecord(
                kind="jev",
                scene=scene,
                model=model.strip() or fallback_model,
                ok=True,
                input_tokens=usage.input_tokens,
                cached_tokens=usage.cached_tokens,
                output_tokens=usage.output_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                latency_ms=latency_ms,
            ),
        )

        return _NormalizedDecisionResponse(
            answers=answers,
            model=model,
            input_tokens=usage.input_tokens,
            input_payload=payload,
            raw_response=raw_response,
        )

    async def _post_openai_chat_decision(
        self,
        *,
        state: Mapping[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
        operation: str,
        headers: dict[str, str],
        scene: str,
        fallback_model: str,
        started: float,
        debug_out: dict[str, Any] | None = None,
    ) -> _NormalizedDecisionResponse | None:
        _ = headers  # Headers are built by OpenAIChatTransport with gateway profiles.

        async def _report_error() -> None:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            await emit_usage(
                self._usage_callback,
                UsageRecord(
                    kind="jev",
                    scene=scene,
                    model=fallback_model,
                    ok=False,
                    latency_ms=latency_ms,
                ),
            )

        assert self._chat_transport is not None
        system_prompt = _build_openai_chat_system_prompt(questions)
        try:
            user_content = json.dumps(
                dict(state) if isinstance(state, Mapping) else state,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        except Exception as exc:
            await _report_error()
            logger.warning(
                "Jev openai_chat %s failed to serialize state (%s); degrading.",
                operation,
                exc,
            )
            return None

        min_tokens = min(4096, max(64, len(questions) * 48 + 32))
        max_tokens = max(self._config.openai_chat_max_tokens, min_tokens)
        resp = await self._chat_transport.chat_completions(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=self._config.openai_chat_temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            extra_body=self._config.openai_chat_extra_body,
            timeout_sec=self._config.timeout_sec,
            retry_policy=_JEV_CONNECT_RETRY_POLICY,
            scene=scene,
            role_label=f"jev:{operation}",
            strip_response_format_on_400=True,
        )
        if debug_out is not None:
            debug_out["input_payload"] = resp.request_payload

        if not resp.ok or resp.data is None:
            await _report_error()
            return None

        raw_response = resp.data
        if debug_out is not None:
            debug_out["raw_response"] = raw_response

        content_text = resp.output_text
        if not content_text:
            await _report_error()
            logger.warning(
                "Jev openai_chat %s response missing assistant content; degrading.",
                operation,
            )
            return None

        parsed_obj = _parse_json_object_from_text(content_text)
        if parsed_obj is None:
            await _report_error()
            logger.warning(
                "Jev openai_chat %s assistant content is not a valid JSON object; "
                "degrading.",
                operation,
            )
            return None

        answers = _normalize_openai_chat_answers(parsed_obj, questions)
        if questions and not answers:
            await _report_error()
            logger.warning(
                "Jev openai_chat %s normalized answers are empty; degrading.",
                operation,
            )
            return None

        raw_model = raw_response.get("model")
        model = raw_model if isinstance(raw_model, str) else ""

        usage = resp.usage
        latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
        await emit_usage(
            self._usage_callback,
            UsageRecord(
                kind="jev",
                scene=scene,
                model=model.strip() or fallback_model,
                ok=True,
                input_tokens=usage.input_tokens,
                cached_tokens=usage.cached_tokens,
                output_tokens=usage.output_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                latency_ms=latency_ms,
            ),
        )

        return _NormalizedDecisionResponse(
            answers=answers,
            model=model,
            input_tokens=usage.input_tokens,
            input_payload=resp.request_payload,
            raw_response=raw_response,
        )

    async def evaluate(
        self,
        state: Mapping[str, Any],
        *,
        include_should_reply: bool,
        reply_threshold_override: float | None = None,
    ) -> JevDecision:
        """Evaluate chat context via Jev with single-shot timeout and safe fallback.

        Args:
            state: Structured conversation state dictionary containing
                ``bot_name``, ``recent_messages``, and ``latest_batch``.
            include_should_reply: When ``True``, asks both ``should_reply``
                (``noul``) and ``effort`` (``choice``). When ``False``, asks
                only ``effort`` and returns ``should_reply=True``.
            reply_threshold_override: Optional override for
                ``config.reply_threshold`` used when evaluating ``should_reply``.

        Returns:
            Normalized :class:`JevDecision`. Never raises on network, timeout,
            HTTP, or payload errors (``asyncio.CancelledError`` still
            propagates).
        """
        normalized = await self._post_decision(
            state=state,
            questions=_build_questions(
                include_should_reply=include_should_reply,
                prompts=self._config.prompts,
            ),
            operation="evaluate",
        )
        if normalized is None:
            return _degraded_decision(include_should_reply=include_should_reply)
        return self._parse_evaluate_answers(
            normalized,
            include_should_reply=include_should_reply,
            reply_threshold_override=reply_threshold_override,
        )

    async def rerank_memories(
        self,
        *,
        query: str,
        candidates: Sequence[str],
        threshold: float = 0.50,
        debug_out: dict[str, Any] | None = None,
    ) -> JevRerankResult:
        """Score candidate memories against ``query`` in a single Jev decision call.

        Args:
            query: Current user message or retrieval query.
            candidates: Candidate memory texts to evaluate in parallel.
            threshold: Minimum probability in ``[0.0, 1.0]`` required for an
                index to appear in ``ranked_indices``.

        Returns:
            :class:`JevRerankResult` with ``ranked_indices`` sorted by
            ``(-score, index)``. Never raises on network, timeout, HTTP, or
            response schema errors (``asyncio.CancelledError`` always
            propagates).

        Raises:
            ValueError: If ``threshold`` is boolean, non-numeric, non-finite,
                or outside ``[0.0, 1.0]``.
        """
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, int | float)
            or not math.isfinite(float(threshold))
            or not (0.0 <= float(threshold) <= 1.0)
        ):
            raise ValueError(
                f"threshold must be a finite float in [0.0, 1.0], got {threshold!r}."
            )
        threshold_val = float(threshold)

        cleaned_query = query.strip()
        if not cleaned_query or not candidates:
            return JevRerankResult(ranked_indices=(), scores={}, degraded=False)

        candidate_list = [str(c) for c in candidates]
        state = {"query": cleaned_query, "candidates": candidate_list}
        questions = _build_rerank_questions(
            len(candidate_list),
            prompts=self._config.prompts,
        )

        normalized = await self._post_decision(
            state=state,
            questions=questions,
            operation="rerank_memories",
            debug_out=debug_out,
        )
        if normalized is None:
            return _degraded_rerank()

        scores: dict[int, float] = {}
        for idx in range(len(candidate_list)):
            key = f"m{idx}"
            if key not in normalized.answers:
                logger.warning(
                    "Jev rerank response missing %r answer; degrading.",
                    key,
                )
                return _degraded_rerank()
            raw_answer = normalized.answers[key]
            prob = _parse_predicate_answer(
                raw_answer,
                protocol=self._profile.protocol,
            )
            if prob is None:
                logger.warning(
                    "Jev rerank response has invalid %r value %r; degrading.",
                    key,
                    raw_answer,
                )
                return _degraded_rerank()
            scores[idx] = prob

        ranked = tuple(
            sorted(
                (i for i, score in scores.items() if score >= threshold_val),
                key=lambda i: (-scores[i], i),
            )
        )
        return JevRerankResult(
            ranked_indices=ranked,
            scores=scores,
            model=normalized.model,
            input_tokens=normalized.input_tokens,
            degraded=False,
        )

    async def evaluate_continuity(
        self,
        state: Mapping[str, Any],
        *,
        threshold: float = 0.55,
    ) -> JevContinuityResult:
        """Evaluate whether ``new_messages`` continues the previous episode.

        Args:
            state: Structured continuity state dictionary containing
                ``chat_type``, ``idle_minutes``, ``previous_tail``, and
                ``new_messages``.
            threshold: Minimum probability in ``[0.0, 1.0]`` required to
                continue the current episode.

        Returns:
            Normalized :class:`JevContinuityResult`. Never raises on network,
            timeout, HTTP, or response schema errors (``asyncio.CancelledError``
            always propagates).

        Raises:
            ValueError: If ``threshold`` is boolean, non-numeric, non-finite,
                or outside ``[0.0, 1.0]``.
        """
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, int | float)
            or not math.isfinite(float(threshold))
            or not (0.0 <= float(threshold) <= 1.0)
        ):
            raise ValueError(
                f"threshold must be a finite float in [0.0, 1.0], got {threshold!r}."
            )
        threshold_val = float(threshold)

        normalized = await self._post_decision(
            state=state,
            questions=_build_continuity_questions(prompts=self._config.prompts),
            operation="evaluate_continuity",
        )
        if normalized is None:
            return _degraded_continuity()

        if "should_continue" not in normalized.answers:
            logger.warning(
                "Jev continuity response missing 'should_continue' answer; degrading."
            )
            return _degraded_continuity()

        raw_answer = normalized.answers["should_continue"]
        prob = _parse_predicate_answer(
            raw_answer,
            protocol=self._profile.protocol,
        )
        if prob is None:
            logger.warning(
                "Jev continuity response has invalid 'should_continue' value %r; "
                "degrading.",
                raw_answer,
            )
            return _degraded_continuity()

        return JevContinuityResult(
            should_continue=prob >= threshold_val,
            probability=prob,
            model=normalized.model,
            input_tokens=normalized.input_tokens,
            degraded=False,
            input_payload=normalized.input_payload,
            raw_response=normalized.raw_response,
        )

    async def select_sticker(
        self,
        *,
        query: str,
        reply_text: str,
        candidates: Sequence[Mapping[str, Any]],
        recent_messages: Sequence[str] = (),
        instructions: str | None = None,
        none_criteria: str | None = None,
        debug_out: dict[str, Any] | None = None,
    ) -> JevStickerSelectResult:
        """Select the best matching sticker candidate or ``none`` via Jev."""
        if not candidates:
            return JevStickerSelectResult(selected_index=None, selected_key="none")

        criteria: dict[str, str] = {
            f"c{idx}": _format_sticker_candidate(idx, cand)
            for idx, cand in enumerate(candidates)
        }
        criteria["none"] = _prompt_or_default(
            none_criteria, DEFAULT_STICKER_JEV_NONE_CRITERIA
        )
        valid_keys = tuple(criteria.keys())

        recent_trimmed = [
            trimmed[:_STICKER_RECENT_MSG_MAX_CHARS]
            for m in recent_messages
            if (trimmed := str(m).strip())
        ][-_STICKER_RECENT_MSG_LIMIT:]
        state = {
            "query": query.strip()[:_STICKER_QUERY_MAX_CHARS],
            "reply_text": reply_text.strip()[:_STICKER_REPLY_MAX_CHARS],
            "recent_messages": recent_trimmed,
        }
        questions = {
            "selected": {
                "type": "choice",
                "instructions": _prompt_or_default(
                    instructions, DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS
                ),
                "criteria": criteria,
            }
        }

        normalized = await self._post_decision(
            state=state,
            questions=questions,
            operation="select_sticker",
            debug_out=debug_out,
        )
        if normalized is None:
            return _degraded_sticker_select()

        raw_selected = normalized.answers.get("selected")
        parsed = _parse_sticker_choice(
            raw_selected,
            valid_keys=valid_keys,
            protocol=self._profile.protocol,
        )
        if parsed is None:
            logger.warning(
                "Jev select_sticker response has invalid 'selected' value %r; "
                "degrading.",
                raw_selected,
            )
            return _degraded_sticker_select()

        chosen_key, prob = parsed
        if chosen_key == "none":
            return JevStickerSelectResult(
                selected_index=None,
                selected_key="none",
                probability=prob,
                model=normalized.model,
                input_tokens=normalized.input_tokens,
                degraded=False,
            )

        selected_idx = int(chosen_key[1:])
        return JevStickerSelectResult(
            selected_index=selected_idx,
            selected_key=chosen_key,
            probability=prob,
            model=normalized.model,
            input_tokens=normalized.input_tokens,
            degraded=False,
        )

    async def evaluate_sticker_collect(
        self,
        *,
        caption: str,
        ocr_text: str = "",
        category: str = "sticker",
        persona_style: str = "",
        speaker_count: int = 1,
        seen_count: int = 1,
        threshold: float = 0.55,
        debug_out: dict[str, Any] | None = None,
    ) -> JevStickerCollectResult:
        """Judge via pure-text Jev ``noul`` whether a group sticker is worth saving.

        Fails closed (``should_collect=False, degraded=True``) whenever Jev is
        unconfigured or degraded so spam is never collected blindly.
        """
        cap = (caption or "").strip()
        ocr = (ocr_text or "").strip()
        if not self.is_configured or (not cap and not ocr):
            return JevStickerCollectResult(should_collect=False, degraded=True)

        state: dict[str, Any] = {
            "category": (category or "sticker").strip(),
            "caption": cap,
            "ocr_text": ocr,
            "speaker_count": max(1, int(speaker_count)),
            "seen_count": max(1, int(seen_count)),
        }
        if persona_style and persona_style.strip():
            state["persona_style"] = persona_style.strip()[:300]

        questions = {
            "collect": {
                "type": "noul",
                "instructions": (
                    "判断这张在群聊中多次出现的表情包是否值得被 Bot 自动收藏"
                    "进常用表情库。优先收藏情绪清晰、有趣/实用、能自然用于"
                    "日常聊天回应且符合角色调性的通用表情包；拒绝无意义截图、"
                    "广告水印、低俗擦边、纯文字文档、特定人名隐私或几乎无法"
                    "复用的图片。"
                ),
                "criteria": {
                    "true": (
                        "画面和情绪鲜明、好玩或实用，适合 Bot 日常在群聊中复用回应，"
                        "且与角色风格不违和。"
                    ),
                    "false": (
                        "普通截图/照片、广告或水印严重、低俗/不适内容、含义模糊、"
                        "仅针对特定人名或无法在日常对话中复用。"
                    ),
                },
            }
        }
        try:
            normalized = await self._post_decision(
                state=state,
                questions=questions,
                operation="evaluate_sticker_collect",
                debug_out=debug_out,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Jev evaluate_sticker_collect failed (%s); failing closed.",
                exc,
            )
            return JevStickerCollectResult(should_collect=False, degraded=True)

        if normalized is None or "collect" not in normalized.answers:
            return JevStickerCollectResult(should_collect=False, degraded=True)

        prob = _parse_predicate_answer(
            normalized.answers["collect"],
            protocol=self._profile.protocol,
        )
        if prob is None:
            return JevStickerCollectResult(should_collect=False, degraded=True)

        return JevStickerCollectResult(
            should_collect=prob >= threshold,
            probability=prob,
            model=normalized.model,
            input_tokens=normalized.input_tokens,
            degraded=False,
        )

    async def evaluate_diary_worth(
        self,
        sessions: Sequence[Mapping[str, Any]],
        *,
        instructions: str,
        true_desc: str,
        false_desc: str,
    ) -> dict[int, float] | None:
        """Score session digests for diary worthiness in one batched Jev call.

        Returns ``{index: probability}`` on success or ``None`` when
        unconfigured, empty, or degraded so callers can fall back cleanly.
        """
        if not sessions or not self.is_configured:
            return None

        template = _prompt_or_default(
            instructions,
            DEFAULT_DIARY_JEV_WORTH_INSTRUCTIONS,
        )
        true_criteria = _prompt_or_default(true_desc, DEFAULT_DIARY_JEV_WORTH_TRUE)
        false_criteria = _prompt_or_default(false_desc, DEFAULT_DIARY_JEV_WORTH_FALSE)
        questions = {
            f"s{i}": {
                "type": "noul",
                "instructions": template.replace("{index}", str(i)),
                "criteria": {
                    "true": true_criteria,
                    "false": false_criteria,
                },
            }
            for i in range(len(sessions))
        }
        normalized = await self._post_decision(
            state={"sessions": [dict(item) for item in sessions]},
            questions=questions,
            operation="evaluate_diary_worth",
        )
        if normalized is None:
            return None

        scores: dict[int, float] = {}
        for idx in range(len(sessions)):
            key = f"s{idx}"
            if key not in normalized.answers:
                logger.warning(
                    "Jev evaluate_diary_worth missing %r answer; degrading.",
                    key,
                )
                return None
            raw_answer = normalized.answers[key]
            prob = _parse_predicate_answer(
                raw_answer,
                protocol=self._profile.protocol,
            )
            if prob is None:
                logger.warning(
                    "Jev evaluate_diary_worth invalid %r value %r; degrading.",
                    key,
                    raw_answer,
                )
                return None
            scores[idx] = prob
        return scores

    def _parse_evaluate_answers(
        self,
        normalized: _NormalizedDecisionResponse,
        *,
        include_should_reply: bool,
        reply_threshold_override: float | None = None,
    ) -> JevDecision:
        answers = normalized.answers
        reply_probability: float | None = None
        if include_should_reply:
            if "should_reply" not in answers:
                logger.warning("Jev response missing 'should_reply' answer; degrading.")
                return _degraded_decision(include_should_reply=True)
            raw_sr = answers["should_reply"]
            reply_probability = _parse_predicate_answer(
                raw_sr,
                protocol=self._profile.protocol,
            )
            if reply_probability is None:
                logger.warning(
                    "Jev response has invalid 'should_reply' value %r; degrading.",
                    raw_sr,
                )
                return _degraded_decision(include_should_reply=True)
            threshold = (
                self._config.reply_threshold
                if reply_threshold_override is None
                else reply_threshold_override
            )
            should_reply = reply_probability >= threshold
        else:
            should_reply = True

        if "effort" not in answers:
            logger.warning("Jev response missing 'effort' answer; degrading.")
            return _degraded_decision(include_should_reply=include_should_reply)

        raw_effort = answers["effort"]
        if self._profile.protocol == "openai_decision":
            if (
                not isinstance(raw_effort, Mapping)
                or raw_effort.get("type") != "choice"
                or raw_effort.get("choice") not in ("default", "high")
                or not isinstance(raw_effort.get("probabilities"), Mapping)
                or set(raw_effort["probabilities"]) != {"default", "high"}
            ):
                logger.warning(
                    "OpenAI decision 'effort' answer is malformed %r; degrading.",
                    raw_effort,
                )
                return _degraded_decision(include_should_reply=include_should_reply)

        parsed_effort = self._parse_effort(raw_effort)
        if parsed_effort is None:
            logger.warning(
                "Jev response has invalid 'effort' value %r; degrading.",
                raw_effort,
            )
            return _degraded_decision(include_should_reply=include_should_reply)

        effort, high_effort_probability = parsed_effort
        return JevDecision(
            should_reply=should_reply,
            effort=effort,
            reply_probability=reply_probability,
            high_effort_probability=high_effort_probability,
            model=normalized.model,
            input_tokens=normalized.input_tokens,
            degraded=False,
            input_payload=normalized.input_payload,
            raw_response=normalized.raw_response,
        )

    def _parse_effort(
        self,
        raw_effort: Any,
    ) -> tuple[EffortLevel, float | None] | None:
        if not isinstance(raw_effort, Mapping):
            return None

        probabilities = raw_effort.get("probabilities")
        if probabilities is not None:
            if not isinstance(probabilities, Mapping):
                return None
            high_prob = _parse_probability(probabilities.get("high"))
            if high_prob is None:
                return None
            effort: EffortLevel = (
                "high" if high_prob >= self._config.high_effort_threshold else "default"
            )
            return effort, high_prob

        choice = raw_effort.get("choice")
        if choice not in ("default", "high"):
            return None

        raw_confidence = raw_effort.get("confidence")
        if raw_confidence is not None:
            confidence = _parse_probability(raw_confidence)
            if confidence is None:
                return None
            if choice == "high":
                effort = (
                    "high"
                    if confidence >= self._config.high_effort_threshold
                    else "default"
                )
                return effort, confidence
            return "default", None

        return ("high" if choice == "high" else "default"), None

    async def evaluate_still_fits(
        self,
        *,
        bot_name: str,
        original_batch: Sequence[str],
        draft_reply: str,
        new_messages: Sequence[str],
        recent_messages: Sequence[str] | None = None,
        threshold: float | None = None,
    ) -> StillFitsResult:
        """Check whether ``draft_reply`` still fits after ``new_messages`` arrived.

        Uses Fail-Open degradation (``still_fits=True``) on any network,
        timeout, or schema error so transient decision outages never drop valid
        replies.
        """
        raw_threshold = (
            self._config.still_fits_threshold if threshold is None else threshold
        )
        if (
            isinstance(raw_threshold, bool)
            or not isinstance(raw_threshold, int | float)
            or not math.isfinite(float(raw_threshold))
            or not (0.0 <= float(raw_threshold) <= 1.0)
        ):
            raise ValueError(
                "threshold must be a finite float in [0.0, 1.0], "
                f"got {raw_threshold!r}."
            )
        threshold_val = float(raw_threshold)

        state: dict[str, Any] = {
            "bot_name": bot_name.strip(),
            "original_batch": [str(m) for m in original_batch if str(m).strip()],
            "draft_reply": draft_reply.strip(),
            "new_messages": [str(m) for m in new_messages if str(m).strip()],
        }
        if recent_messages:
            cleaned_recent = [str(m) for m in recent_messages if str(m).strip()]
            if cleaned_recent:
                state["recent_messages"] = cleaned_recent

        bot_label = bot_name.strip() or "角色"
        questions: dict[str, dict[str, Any]] = {
            "still_fits": {
                "type": "noul",
                "instructions": _prompt_or_default(
                    self._config.still_fits_instructions,
                    DEFAULT_JEV_STILL_FITS_INSTRUCTIONS,
                ).replace("{bot_name}", bot_label),
                "criteria": {
                    "true": _prompt_or_default(
                        self._config.still_fits_true,
                        DEFAULT_JEV_STILL_FITS_TRUE,
                    ),
                    "false": _prompt_or_default(
                        self._config.still_fits_false,
                        DEFAULT_JEV_STILL_FITS_FALSE,
                    ),
                },
            }
        }

        debug_out: dict[str, Any] = {}
        try:
            normalized = await self._post_decision(
                state=state,
                questions=questions,
                operation="still_fits",
                debug_out=debug_out,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Jev still_fits raised %s (%s); failing open.",
                type(exc).__name__,
                exc,
            )
            return StillFitsResult(
                still_fits=True,
                probability=None,
                degraded=True,
                input_payload=debug_out.get("input_payload"),
                raw_response=debug_out.get("raw_response"),
                error=f"{type(exc).__name__}: {exc}",
            )

        if normalized is None:
            logger.warning("Jev still_fits returned no response; failing open.")
            return StillFitsResult(
                still_fits=True,
                probability=None,
                degraded=True,
                input_payload=debug_out.get("input_payload"),
                raw_response=debug_out.get("raw_response"),
                error="jev_request_failed",
            )

        if "still_fits" not in normalized.answers:
            logger.warning(
                "Jev still_fits response missing 'still_fits' answer; failing open."
            )
            return StillFitsResult(
                still_fits=True,
                probability=None,
                model=normalized.model,
                input_tokens=normalized.input_tokens,
                degraded=True,
                input_payload=normalized.input_payload,
                raw_response=normalized.raw_response,
                error="missing_still_fits_answer",
            )

        raw_answer = normalized.answers["still_fits"]
        prob = _parse_predicate_answer(
            raw_answer,
            protocol=self._profile.protocol,
        )
        if prob is None:
            logger.warning(
                "Jev still_fits response has invalid 'still_fits' value %r; "
                "failing open.",
                raw_answer,
            )
            return StillFitsResult(
                still_fits=True,
                probability=None,
                model=normalized.model,
                input_tokens=normalized.input_tokens,
                degraded=True,
                input_payload=normalized.input_payload,
                raw_response=normalized.raw_response,
                error="invalid_still_fits_answer",
            )

        return StillFitsResult(
            still_fits=prob >= threshold_val,
            probability=prob,
            model=normalized.model,
            input_tokens=normalized.input_tokens,
            degraded=False,
            input_payload=normalized.input_payload,
            raw_response=normalized.raw_response,
            error=None,
        )

    async def evaluate_post_draft(
        self,
        *,
        bot_name: str,
        original_batch: Sequence[str],
        draft_reply: str,
        new_messages: Sequence[str] = (),
        recent_messages: Sequence[str] | None = None,
        check_stale: bool = True,
        check_low_value: bool = True,
        still_fits_threshold: float | None = None,
        low_value_threshold: float | None = None,
    ) -> PostDraftResult:
        """Run pre-send stale and/or low-value checks in a single Jev request.

        When both ``check_stale`` and ``check_low_value`` are ``True``, asks
        both ``still_fits`` and ``meaningful`` in one HTTP round-trip. Always
        uses Fail-Open semantics on network, timeout, or schema errors.
        """
        if not check_stale and not check_low_value:
            return PostDraftResult()

        sf_raw = (
            self._config.still_fits_threshold
            if still_fits_threshold is None
            else still_fits_threshold
        )
        lv_raw = (
            self._config.low_value_threshold
            if low_value_threshold is None
            else low_value_threshold
        )
        for label, val in (
            ("still_fits_threshold", sf_raw),
            ("low_value_threshold", lv_raw),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, int | float)
                or not math.isfinite(float(val))
                or not (0.0 <= float(val) <= 1.0)
            ):
                raise ValueError(
                    f"{label} must be a finite float in [0.0, 1.0], got {val!r}."
                )
        sf_threshold = float(sf_raw)
        lv_threshold = float(lv_raw)

        state: dict[str, Any] = {
            "bot_name": bot_name.strip(),
            "original_batch": [str(m) for m in original_batch if str(m).strip()],
            "draft_reply": draft_reply.strip(),
        }
        cleaned_new = [str(m) for m in new_messages if str(m).strip()]
        if check_stale or cleaned_new:
            state["new_messages"] = cleaned_new
        if recent_messages:
            cleaned_recent = [str(m) for m in recent_messages if str(m).strip()]
            if cleaned_recent:
                state["recent_messages"] = cleaned_recent

        bot_label = bot_name.strip() or "角色"
        questions: dict[str, dict[str, Any]] = {}
        if check_stale:
            questions["still_fits"] = {
                "type": "noul",
                "instructions": _prompt_or_default(
                    self._config.still_fits_instructions,
                    DEFAULT_JEV_STILL_FITS_INSTRUCTIONS,
                ).replace("{bot_name}", bot_label),
                "criteria": {
                    "true": _prompt_or_default(
                        self._config.still_fits_true,
                        DEFAULT_JEV_STILL_FITS_TRUE,
                    ),
                    "false": _prompt_or_default(
                        self._config.still_fits_false,
                        DEFAULT_JEV_STILL_FITS_FALSE,
                    ),
                },
            }
        if check_low_value:
            questions["meaningful"] = {
                "type": "noul",
                "instructions": _prompt_or_default(
                    self._config.low_value_prompt,
                    DEFAULT_JEV_LOW_VALUE_PROMPT,
                ),
                "criteria": {
                    "true": DEFAULT_JEV_LOW_VALUE_TRUE,
                    "false": DEFAULT_JEV_LOW_VALUE_FALSE,
                },
            }

        debug_out: dict[str, Any] = {}
        try:
            normalized = await self._post_decision(
                state=state,
                questions=questions,
                operation="post_draft",
                debug_out=debug_out,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Jev post_draft raised %s (%s); failing open.",
                type(exc).__name__,
                exc,
            )
            return PostDraftResult(
                still_fits=True,
                still_fits_prob=None,
                meaningful=True,
                meaningful_prob=None,
                degraded=True,
                input_payload=debug_out.get("input_payload"),
                raw_response=debug_out.get("raw_response"),
                error=f"{type(exc).__name__}: {exc}",
            )

        if normalized is None:
            logger.warning("Jev post_draft returned no response; failing open.")
            return PostDraftResult(
                still_fits=True,
                still_fits_prob=None,
                meaningful=True,
                meaningful_prob=None,
                degraded=True,
                input_payload=debug_out.get("input_payload"),
                raw_response=debug_out.get("raw_response"),
                error="jev_request_failed",
            )

        still_fits = True
        still_fits_prob: float | None = None
        meaningful = True
        meaningful_prob: float | None = None
        degraded = False
        errors: list[str] = []

        if check_stale:
            if "still_fits" not in normalized.answers:
                logger.warning(
                    "Jev post_draft missing 'still_fits' answer; failing open."
                )
                degraded = True
                errors.append("missing_still_fits_answer")
            else:
                raw_sf = normalized.answers["still_fits"]
                prob_sf = _parse_predicate_answer(
                    raw_sf,
                    protocol=self._profile.protocol,
                )
                if prob_sf is None:
                    logger.warning(
                        "Jev post_draft invalid 'still_fits' value %r; failing open.",
                        raw_sf,
                    )
                    degraded = True
                    errors.append("invalid_still_fits_answer")
                else:
                    still_fits_prob = prob_sf
                    still_fits = prob_sf >= sf_threshold

        if check_low_value:
            if "meaningful" not in normalized.answers:
                logger.warning(
                    "Jev post_draft missing 'meaningful' answer; failing open."
                )
                degraded = True
                errors.append("missing_meaningful_answer")
            else:
                raw_lv = normalized.answers["meaningful"]
                prob_lv = _parse_predicate_answer(
                    raw_lv,
                    protocol=self._profile.protocol,
                )
                if prob_lv is None:
                    logger.warning(
                        "Jev post_draft invalid 'meaningful' value %r; failing open.",
                        raw_lv,
                    )
                    degraded = True
                    errors.append("invalid_meaningful_answer")
                else:
                    meaningful_prob = prob_lv
                    meaningful = prob_lv >= lv_threshold

        return PostDraftResult(
            still_fits=still_fits,
            still_fits_prob=still_fits_prob,
            meaningful=meaningful,
            meaningful_prob=meaningful_prob,
            model=normalized.model,
            input_tokens=normalized.input_tokens,
            degraded=degraded,
            input_payload=normalized.input_payload,
            raw_response=normalized.raw_response,
            error="; ".join(errors) if errors else None,
        )
