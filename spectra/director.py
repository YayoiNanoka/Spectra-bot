"""Single-shot structured group-chat Director LLM decision engine."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

import httpx

from spectra.config import (
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    DirectorConfig,
    JevConfig,
    LLMConfig,
)
from spectra.jev import (
    _extract_chat_message_text,
    _extract_jev_usage,
    _parse_json_object_from_text,
)
from spectra.providers import (
    OPENROUTER_REFERER,
    OPENROUTER_TITLE,
    build_provider_headers,
    resolve_decision_endpoint,
)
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
        usage_callback: UsageCallback | None = None,
    ) -> None:
        self._config = config
        self._http_client = http_client
        self._owns_client = http_client is None
        self._closed = False
        self._usage_callback = usage_callback

        base_url, api_key, model, custom_headers = config.resolve_connection(
            jev=jev_config, llm=llm_config
        )
        self._endpoint = resolve_decision_endpoint(base_url, protocol="openai_chat")
        self._model = model

        gw: dict[str, str] = {}
        try:
            host = (
                (httpx.URL(self._endpoint).host or "").lower().rstrip(".")
                if self._endpoint
                else ""
            )
        except httpx.InvalidURL:
            host = ""
        if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
            gw.update(
                {
                    "HTTP-Referer": OPENROUTER_REFERER,
                    "X-OpenRouter-Title": OPENROUTER_TITLE,
                }
            )
        if api_key:
            gw["Authorization"] = f"Bearer {api_key}"
        self._headers = build_provider_headers(custom_headers, gateway_headers=gw)
        self._headers.setdefault(
            "Content-Type", "application/json"
        ) if "content-type" not in {k.lower() for k in self._headers} else None

    def set_usage_callback(self, callback: UsageCallback | None) -> None:
        self._usage_callback = callback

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
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=self._config.timeout_sec)
            self._owns_client = True
        return self._http_client

    async def close(self) -> None:
        self._closed = True
        if self._owns_client and self._http_client is not None:
            client, self._http_client = self._http_client, None
            await client.aclose()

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

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_str},
            ],
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "response_format": {"type": "json_object"},
        }
        for k, v in (cfg.extra_body or {}).items():
            if k not in ("model", "messages"):
                payload[k] = copy.deepcopy(v)

        client = self._get_http_client()
        try:
            enc = lambda p: json.dumps(p, ensure_ascii=False, allow_nan=False).encode()  # noqa: E731
            resp = await client.post(
                self._endpoint,
                content=enc(payload),
                headers=self._headers,
                timeout=cfg.timeout_sec,
            )
            if resp.status_code == 400 and "response_format" in payload:
                low = resp.text.lower()
                rem = cfg.timeout_sec - (time.monotonic() - started)
                if ("response_format" in low or "json_object" in low) and rem > 0.1:
                    payload = {
                        k: v for k, v in payload.items() if k != "response_format"
                    }
                    resp = await client.post(
                        self._endpoint,
                        content=enc(payload),
                        headers=self._headers,
                        timeout=rem,
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Director request failed (%s: %s).", type(exc).__name__, exc)
            return await self._fail(
                started, f"request_error:{type(exc).__name__}", input_payload=payload
            )

        if not (200 <= resp.status_code < 300):
            return await self._fail(
                started, f"http_{resp.status_code}", input_payload=payload
            )
        try:
            data = resp.json()
        except Exception:
            return await self._fail(started, "invalid_http_json", input_payload=payload)
        if not isinstance(data, Mapping):
            return await self._fail(
                started, "non_object_http_json", input_payload=payload
            )

        raw = dict(data)
        rm = data.get("model")
        model = rm.strip() if isinstance(rm, str) and rm.strip() else self._model
        text = _extract_chat_message_text(data)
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
                started, err, input_payload=payload, raw_response=raw, model=model
            )

        updates, decision = norm
        in_tok, cached_tok, out_tok, r_tok = _extract_jev_usage(data.get("usage"))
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
            payload,
            raw,
            ms,
            False,
            None,
            model,
            in_tok,
            cached_tok,
            out_tok,
        )
