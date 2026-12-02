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
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

import httpx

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
    DEFAULT_JEV_REPLY_FALSE_CRITERIA,
    DEFAULT_JEV_REPLY_INSTRUCTIONS,
    DEFAULT_JEV_REPLY_TRUE_CRITERIA,
    DEFAULT_JEV_RERANK_FALSE_CRITERIA,
    DEFAULT_JEV_RERANK_INSTRUCTIONS,
    DEFAULT_JEV_RERANK_TRUE_CRITERIA,
    DEFAULT_STICKER_JEV_NONE_CRITERIA,
    DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS,
    JevConfig,
    JevPromptsConfig,
)
from spectra.providers import (
    DecisionEndpointProfile,
    DecisionProtocol,
    build_decision_payload,
    normalize_decision_answers,
    resolve_decision_endpoint,
    resolve_decision_profile,
)
from spectra.usage import UsageCallback, UsageRecord, emit_usage

logger = logging.getLogger(__name__)

EffortLevel = Literal["default", "high"]

_JEV_OPERATION_SCENES: dict[str, str] = {
    "evaluate": "jev_gate",
    "evaluate_continuity": "jev_continuity",
    "rerank_memories": "jev_rerank",
    "select_sticker": "jev_sticker",
    "evaluate_diary_worth": "jev_diary",
}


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


def _degraded_sticker_select() -> JevStickerSelectResult:
    return JevStickerSelectResult(selected_index=0, selected_key="c0", degraded=True)


def _format_sticker_candidate(index: int, cand: Mapping[str, Any]) -> str:
    parts = [s for s in (str(cand.get("description") or "").strip(),) if s]
    if ocr := str(cand.get("ocr_text") or "").strip():
        parts.append(f"配字:{ocr}")
    for field, label, cap in (
        ("emotion_tags", "情绪", 4),
        ("usage_scenarios", "场景", 3),
    ):
        vals = cand.get(field)
        if isinstance(vals, Sequence) and not isinstance(vals, str | bytes):
            clean = [str(v).strip() for v in vals if str(v).strip()][:cap]
            if clean:
                parts.append(f"{label}:{'/'.join(clean)}")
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

    probs = raw_selected.get("probabilities")
    if probs is not None:
        if not isinstance(probs, Mapping):
            return None
        scored: list[tuple[str, float]] = []
        for key in valid_keys:
            if key in probs:
                p = _parse_probability(probs[key])
                if p is None:
                    return None
                scored.append((key, p))
        if not scored:
            return None
        best_key, best_prob = max(scored, key=lambda item: item[1])
        return best_key, best_prob

    choice = raw_selected.get("choice")
    if not isinstance(choice, str) or choice not in valid_set:
        return None
    raw_conf = raw_selected.get("confidence")
    if raw_conf is not None:
        conf = _parse_probability(raw_conf)
        if conf is None:
            return None
        return choice, conf
    return choice, None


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
        self._http_client = http_client
        self._owns_client = http_client is None
        self._closed = False
        self._usage_callback = usage_callback
        self._profile: DecisionEndpointProfile = resolve_decision_profile(config)
        self._endpoint = self._profile.endpoint_url

    def set_usage_callback(self, callback: UsageCallback | None) -> None:
        """Attach or replace the model usage telemetry callback."""
        self._usage_callback = callback

    @property
    def endpoint(self) -> str:
        """Return the resolved decision POST endpoint URL."""
        return self._endpoint

    @property
    def protocol(self) -> DecisionProtocol:
        """Return the resolved wire protocol (``system_one`` or ``openai_decision``)."""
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
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=self._config.timeout_sec)
            self._owns_client = True
        return self._http_client

    async def close(self) -> None:
        """Close the owned HTTP client idempotently."""
        self._closed = True
        if self._owns_client and self._http_client is not None:
            client = self._http_client
            self._http_client = None
            await client.aclose()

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

        client = self._get_http_client()
        try:
            payload = build_decision_payload(
                self._profile,
                state=state,
                questions=questions,
            )
            if debug_out is not None:
                debug_out["input_payload"] = payload
            body_bytes = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
            response = await client.post(
                self._endpoint,
                content=body_bytes,
                headers=headers,
                timeout=self._config.timeout_sec,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await _report_error()
            logger.warning(
                "Jev %s request failed (%s: %s); degrading.",
                operation,
                type(exc).__name__,
                exc,
            )
            return None

        if response.status_code < 200 or response.status_code >= 300:
            await _report_error()
            logger.warning(
                "Jev %s returned HTTP %d; degrading.",
                operation,
                response.status_code,
            )
            return None

        try:
            data = response.json()
        except Exception as exc:
            await _report_error()
            logger.warning(
                "Jev %s returned invalid JSON (%s); degrading.",
                operation,
                exc,
            )
            return None

        if not isinstance(data, Mapping):
            await _report_error()
            logger.warning(
                "Jev %s response root is not a JSON object; degrading.", operation
            )
            return None

        raw_response = dict(data)
        if debug_out is not None:
            debug_out["raw_response"] = raw_response

        answers = normalize_decision_answers(data, protocol=self._profile.protocol)
        if answers is None:
            await _report_error()
            logger.warning(
                "Jev %s response (%s) missing or invalid 'answers'; degrading.",
                operation,
                self._profile.protocol,
            )
            return None

        raw_model = data.get("model")
        model = raw_model if isinstance(raw_model, str) else ""

        input_tokens = 0
        cached_tokens = 0
        output_tokens = 0
        reasoning_tokens = 0
        usage = data.get("usage")
        if isinstance(usage, Mapping):
            raw_tokens = usage.get("input_tokens")
            if raw_tokens is None:
                raw_tokens = usage.get("prompt_tokens")
            if (
                isinstance(raw_tokens, int)
                and not isinstance(raw_tokens, bool)
                and raw_tokens >= 0
            ):
                input_tokens = raw_tokens

            raw_out = usage.get("output_tokens")
            if raw_out is None:
                raw_out = usage.get("completion_tokens")
            if (
                isinstance(raw_out, int)
                and not isinstance(raw_out, bool)
                and raw_out >= 0
            ):
                output_tokens = raw_out

            raw_cached = usage.get("cached_tokens")
            if raw_cached is None:
                raw_cached = usage.get("cache_read_input_tokens")
            if (
                isinstance(raw_cached, int)
                and not isinstance(raw_cached, bool)
                and raw_cached >= 0
            ):
                cached_tokens = raw_cached

            raw_reason = usage.get("reasoning_tokens")
            if (
                isinstance(raw_reason, int)
                and not isinstance(raw_reason, bool)
                and raw_reason >= 0
            ):
                reasoning_tokens = raw_reason

        latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
        await emit_usage(
            self._usage_callback,
            UsageRecord(
                kind="jev",
                scene=scene,
                model=model.strip() or fallback_model,
                ok=True,
                input_tokens=input_tokens,
                cached_tokens=cached_tokens,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                latency_ms=latency_ms,
            ),
        )

        return _NormalizedDecisionResponse(
            answers=answers,
            model=model,
            input_tokens=input_tokens,
            input_payload=payload,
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

        state = {
            "query": query.strip(),
            "reply_text": reply_text.strip(),
            "recent_messages": [str(m) for m in recent_messages if str(m).strip()],
            "candidates": [dict(c) for c in candidates],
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
