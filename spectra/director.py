"""Single-shot structured group-chat Director LLM decision engine."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

import httpx
from tenacity import wait_exponential_jitter
from tenacity.wait import wait_base

from spectra.config import (
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    DirectorConfig,
    JevConfig,
    LLMConfig,
)
from spectra.jev import _parse_json_object_from_text
from spectra.model_transport import (
    ModelHttpTransport,
    OpenAIChatTransport,
    RetryPolicy,
)
from spectra.providers import resolve_openai_compat
from spectra.usage import UsageCallback, UsageRecord, emit_usage

logger = logging.getLogger(__name__)

Completeness = Literal["complete", "incomplete"]
TopicOp = Literal["assign", "promote_new", "none"]
Addressee = Literal["to_bot", "to_other", "open_to_group", "self_mutter"]
DirectorAction = Literal["reply", "wait", "ignore"]
EffortLevel = Literal["default", "high"]

_COMP_SET = frozenset({"complete", "incomplete"})
_OP_SET = frozenset({"assign", "promote_new", "none"})
_ADDR_SET = frozenset({"to_bot", "to_other", "open_to_group", "self_mutter"})
_ACT_SET = frozenset({"reply", "wait", "ignore"})

_SCHEMA_BLOCK = (
    "【严格 JSON 输出格式】\n"
    "必须只输出一个合法 JSON 对象，严禁输出 Markdown 代码块、解释文字或任何额外内容。\n"
    "根对象必须包含 `message_updates`（数组）与 `decision`（对象）：\n"
    '{"message_updates":['
    '{"msg_id":101,"completeness":"complete|incomplete",'
    '"topic_op":"assign|promote_new|none","topic_id":null,"summary_update":null,'
    '"title":null,"summary":null,"seed_msg_ids":[],'
    '"addressee":"to_bot|to_other|open_to_group|self_mutter"}'
    '],"decision":{"action":"reply|wait|ignore","target_msg_id":null,'
    '"should_quote":false,"reply_aspects":[],"effort":"default|high","reason":""}}'
)


@dataclass(slots=True, frozen=True)
class DirectorMessageUpdate:
    """Per-message semantic annotation and topic CRUD instruction."""

    msg_id: int
    completeness: Completeness = "complete"
    topic_op: TopicOp = "none"
    topic_id: int | None = None
    summary_update: str | None = None
    title: str | None = None
    summary: str | None = None
    seed_msg_ids: tuple[int, ...] = ()
    addressee: Addressee = "open_to_group"


@dataclass(slots=True, frozen=True)
class DirectorDecision:
    """Overall turn-level action decision produced by the Director."""

    action: DirectorAction = "ignore"
    target_msg_id: int | None = None
    should_quote: bool = False
    reply_aspects: tuple[str, ...] = ()
    effort: EffortLevel = "default"
    reason: str = ""


@dataclass(slots=True, frozen=True)
class DirectorResult:
    """Normalized outcome of a single Director evaluation call."""

    message_updates: list[DirectorMessageUpdate]
    decision: DirectorDecision
    input_payload: dict[str, Any] | None = None
    raw_response: dict[str, Any] | None = None
    latency_ms: float = 0.0
    degraded: bool = False
    error: str | None = None
    model: str = ""
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    error_body: str = ""
    reasoning_tokens: int = 0
    reasoning_content: str = ""
    finish_reason: str = ""


def _fail_closed(error: str, latency_ms: float = 0.0, **kw: Any) -> DirectorResult:
    return DirectorResult(
        [],
        DirectorDecision(action="ignore"),
        latency_ms=latency_ms,
        degraded=True,
        error=error,
        **kw,
    )


def _as_int(v: Any) -> int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v
    s = str(v).strip() if isinstance(v, str) else ""
    return int(s) if s and s.lstrip("-").isdigit() else None


def _as_str(v: Any) -> str | None:
    return None if v is None else (str(v).strip() or None)


def _as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return isinstance(v, str) and v.strip().lower() == "true"


def _parse_int_list(raw: Any) -> tuple[int, ...]:
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        return ()
    return tuple(dict.fromkeys(v for item in raw if (v := _as_int(item)) is not None))


def build_director_system_prompt(
    *,
    persona_card: str = "",
    group_profile: str = "",
    jargon_entries: Sequence[Any] = (),
    system_prompt: str = "",
    reply_criteria_prompt: str = "",
    topic_promote_min_messages: int = 3,
) -> str:
    """Build a strictly deterministic, Prefix-Cache-friendly ``system`` prompt."""
    rules = (system_prompt or "").strip() or DEFAULT_DIRECTOR_SYSTEM_PROMPT
    rules = rules.replace(
        "{topic_promote_min_messages}", str(max(2, int(topic_promote_min_messages)))
    )
    criteria = (
        reply_criteria_prompt or ""
    ).strip() or DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT

    sections: list[str] = []
    if p := (persona_card or "").strip():
        sections.append(f"【机器人人设精简卡】\n{p}")
    if g := (group_profile or "").strip():
        sections.append(f"【本群画像摘要】\n{g}")
    jlines: list[str] = []
    for entry in jargon_entries:
        if isinstance(entry, str) and entry.strip():
            jlines.append(f"- {entry.strip()}")
        elif isinstance(entry, Mapping) and (t := str(entry.get("term") or "").strip()):
            m = str(entry.get("meaning") or "").strip()
            jlines.append(f"- {t}：{m}" if m else f"- {t}")
    if jlines:
        sections.append("【本群核心黑话】\n" + "\n".join(jlines))
    sections.extend([rules, criteria, _SCHEMA_BLOCK])
    return "\n\n".join(sections)


def build_director_user_payload(
    *,
    active_topics: Sequence[Mapping[str, Any]] = (),
    unassigned_messages: Sequence[Mapping[str, Any]] = (),
    recent_messages: Sequence[Mapping[str, Any]] = (),
    recalled_memories: Sequence[Any] = (),
    pending_messages: Sequence[Mapping[str, Any]] = (),
    extra_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the compact dynamic JSON payload for the ``user`` message."""
    out: dict[str, Any] = {
        "active_topics": [dict(t) for t in active_topics],
        "unassigned_messages": [dict(m) for m in unassigned_messages],
        "recent_messages": [dict(m) for m in recent_messages],
        "recalled_memories": list(recalled_memories),
        "pending_messages": [dict(m) for m in pending_messages],
    }
    if extra_context:
        out.update({k: v for k, v in extra_context.items() if k not in out})
    return out


def parse_director_response(
    parsed: Mapping[str, Any],
) -> tuple[list[DirectorMessageUpdate], DirectorDecision] | None:
    """Validate and normalize a parsed Director JSON object, or return ``None``."""
    raw_dec = parsed.get("decision")
    if not isinstance(raw_dec, Mapping):
        return None
    act = str(raw_dec.get("action") or "").strip().lower()
    if act not in _ACT_SET:
        return None
    action: DirectorAction = act  # type: ignore[assignment]
    raw_asp = raw_dec.get("reply_aspects")
    if isinstance(raw_asp, Sequence) and not isinstance(raw_asp, str | bytes):
        aspects = tuple(t for item in raw_asp if (t := str(item).strip()))[:3]
    else:
        aspects = (
            (raw_asp.strip(),) if isinstance(raw_asp, str) and raw_asp.strip() else ()
        )
    is_reply = action == "reply"
    eff: EffortLevel = (
        "high"
        if str(raw_dec.get("effort") or "").strip().lower() == "high"
        else "default"
    )
    decision = DirectorDecision(
        action=action,
        target_msg_id=_as_int(raw_dec.get("target_msg_id")) if is_reply else None,
        should_quote=_as_bool(raw_dec.get("should_quote", False))
        if is_reply
        else False,
        reply_aspects=aspects if is_reply else (),
        effort=eff,
        reason=str(raw_dec.get("reason") or "").strip(),
    )
    raw_updates = parsed.get("message_updates")
    if raw_updates is None:
        return [], decision
    if not isinstance(raw_updates, list):
        return None

    updates: list[DirectorMessageUpdate] = []
    for item in raw_updates:
        if (
            not isinstance(item, Mapping)
            or (mid := _as_int(item.get("msg_id"))) is None
        ):
            return None
        comp = str(item.get("completeness") or "complete").strip().lower()
        op_raw = str(item.get("topic_op") or "none").strip().lower()
        addr = str(item.get("addressee") or "open_to_group").strip().lower()
        op: TopicOp = op_raw if op_raw in _OP_SET else "none"  # type: ignore[assignment]
        updates.append(
            DirectorMessageUpdate(
                msg_id=mid,
                completeness=comp if comp in _COMP_SET else "complete",  # type: ignore[arg-type]
                topic_op=op,
                topic_id=_as_int(item.get("topic_id")) if op == "assign" else None,
                summary_update=_as_str(item.get("summary_update"))
                if op == "assign"
                else None,
                title=_as_str(item.get("title")) if op == "promote_new" else None,
                summary=_as_str(item.get("summary")) if op == "promote_new" else None,
                seed_msg_ids=_parse_int_list(item.get("seed_msg_ids"))
                if op == "promote_new"
                else (),
                addressee=addr if addr in _ADDR_SET else "open_to_group",  # type: ignore[arg-type]
            )
        )
    return updates, decision


class DirectorClient:
    """Async OpenAI-compatible HTTP client for the group-chat Director engine."""

    def __init__(
        self,
        config: DirectorConfig,
        *,
        jev_config: JevConfig | None = None,
        llm_config: LLMConfig | None = None,
        http_client: httpx.AsyncClient | None = None,
        retry_wait: wait_base | None = None,
        usage_callback: UsageCallback | None = None,
    ) -> None:
        self._config = config
        self._closed = False
        self._usage_callback = usage_callback
        self._retry_wait = retry_wait or wait_exponential_jitter(initial=0.5, max=2.0)

        base_url, api_key, model, custom_headers = config.resolve_connection(
            jev=jev_config, llm=llm_config
        )
        self._compat = resolve_openai_compat(
            base_url=base_url,
            model=model,
            custom_headers=custom_headers,
            extra_body=config.extra_body,
        )
        self._transport = ModelHttpTransport(
            http_client=http_client,
            default_timeout_sec=config.timeout_sec,
        )
        self._chat_transport = OpenAIChatTransport(
            profile=self._compat,
            model=model,
            api_key=api_key,
            default_session="spectra:director",
            transport=self._transport,
        )
        self._endpoint = self._chat_transport.endpoint_url
        self._model = model

    def set_usage_callback(self, callback: UsageCallback | None) -> None:
        self._usage_callback = callback

    @property
    def _http_client(self) -> httpx.AsyncClient | None:
        return self._transport.http_client

    @property
    def endpoint(self) -> str:
        return self._endpoint

    @property
    def model(self) -> str:
        return self._model

    @property
    def is_configured(self) -> bool:
        return bool(self._endpoint and self._model)

    def _get_http_client(self) -> httpx.AsyncClient:
        return self._transport.get_http_client()

    async def close(self) -> None:
        self._closed = True
        await self._transport.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def _fail(self, started: float, error: str, **kw: Any) -> DirectorResult:
        ms = max(0.0, (time.monotonic() - started) * 1000.0)
        await emit_usage(
            self._usage_callback,
            UsageRecord(
                kind="jev",
                scene="director",
                model=kw.get("model") or self._model or "director",
                ok=False,
                input_tokens=int(kw.get("input_tokens") or 0),
                cached_tokens=int(kw.get("cached_tokens") or 0),
                output_tokens=int(kw.get("output_tokens") or 0),
                reasoning_tokens=int(kw.get("reasoning_tokens") or 0),
                latency_ms=ms,
            ),
        )
        return _fail_closed(error, ms, **kw)

    async def evaluate(
        self,
        *,
        persona_card: str = "",
        group_profile: str = "",
        jargon_entries: Sequence[Any] = (),
        active_topics: Sequence[Mapping[str, Any]] = (),
        unassigned_messages: Sequence[Mapping[str, Any]] = (),
        recent_messages: Sequence[Mapping[str, Any]] = (),
        recalled_memories: Sequence[Any] = (),
        pending_messages: Sequence[Mapping[str, Any]] = (),
        extra_context: Mapping[str, Any] | None = None,
    ) -> DirectorResult:
        """Run one structured Director call with strict Fail-Closed fallback."""
        started = time.monotonic()
        if self._closed or not self.is_configured:
            return _fail_closed("client_closed" if self._closed else "not_configured")

        cfg = self._config
        sys_prompt = build_director_system_prompt(
            persona_card=persona_card,
            group_profile=group_profile,
            jargon_entries=jargon_entries,
            system_prompt=cfg.system_prompt,
            reply_criteria_prompt=cfg.reply_criteria_prompt,
            topic_promote_min_messages=cfg.topic_promote_min_messages,
        )
        user_obj = build_director_user_payload(
            active_topics=active_topics,
            unassigned_messages=unassigned_messages,
            recent_messages=recent_messages,
            recalled_memories=recalled_memories,
            pending_messages=pending_messages,
            extra_context=extra_context,
        )
        try:
            user_str = json.dumps(
                user_obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
        except Exception as exc:
            return await self._fail(started, f"serialize_error:{type(exc).__name__}")

        resp = await self._chat_transport.chat_completions(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_str},
            ],
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            response_format={"type": "json_object"},
            reasoning_effort=cfg.reasoning_effort,
            extra_body=cfg.extra_body,
            timeout_sec=cfg.timeout_sec,
            retry_policy=RetryPolicy(
                max_retries=2,
                wait=self._retry_wait,
                retry_on_read_timeout=False,
            ),
            scene="director",
            role_label="director",
            strip_response_format_on_400=True,
        )
        if not resp.ok or resp.data is None:
            return await self._fail(
                started,
                resp.error_code or "request_error",
                input_payload=resp.request_payload,
                error_body=resp.error_body,
                model=resp.model or self._model,
            )

        raw = resp.data
        model = resp.model or self._model
        text = resp.output_text
        parsed = _parse_json_object_from_text(text) if text else None
        norm = parse_director_response(parsed) if parsed is not None else None
        if norm is None:
            err = (
                "missing_assistant_content"
                if not text
                else (
                    "invalid_decision_json"
                    if parsed is None
                    else "invalid_decision_schema"
                )
            )
            return await self._fail(
                started,
                err,
                input_payload=resp.request_payload,
                raw_response=raw,
                model=model,
                input_tokens=resp.usage.input_tokens,
                cached_tokens=resp.usage.cached_tokens,
                output_tokens=resp.usage.output_tokens,
                reasoning_tokens=resp.usage.reasoning_tokens,
                reasoning_content=resp.reasoning_content,
                finish_reason=resp.finish_reason,
            )

        updates, decision = norm
        in_tok = resp.usage.input_tokens
        cached_tok = resp.usage.cached_tokens
        out_tok = resp.usage.output_tokens
        r_tok = resp.usage.reasoning_tokens
        ms = max(0.0, (time.monotonic() - started) * 1000.0)
        await emit_usage(
            self._usage_callback,
            UsageRecord(
                "jev",
                "director",
                model,
                True,
                False,
                in_tok,
                cached_tok,
                out_tok,
                r_tok,
                ms,
            ),
        )
        return DirectorResult(
            updates,
            decision,
            resp.request_payload,
            raw,
            ms,
            False,
            None,
            model,
            in_tok,
            cached_tok,
            out_tok,
            "",
            r_tok,
            resp.reasoning_content,
            resp.finish_reason,
        )
