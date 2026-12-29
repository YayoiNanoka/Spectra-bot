"""Single-shot structured group-chat Director LLM decision engine."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Self
from zoneinfo import ZoneInfo

import httpx
from tenacity import wait_exponential_jitter
from tenacity.wait import wait_base

from spectra.config import (
    DEFAULT_DIRECTOR_PERSONA_CARD,
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    DirectorConfig,
    JevConfig,
    LLMConfig,
    render_bot_identity_placeholders,
)
from spectra.model_transport import (
    ModelHttpTransport,
    OpenAIChatTransport,
    RetryPolicy,
)
from spectra.providers import resolve_openai_compat
from spectra.sanitizer import clean_assistant_text
from spectra.sessions import resolve_sender_identity_badge
from spectra.usage import UsageCallback, UsageRecord, emit_usage

logger = logging.getLogger(__name__)

Completeness = Literal["complete", "incomplete"]
TopicOp = Literal["assign", "promote_new", "none"]
Addressee = Literal["to_self", "open_to_group", "pair_private"]
DirectorAction = Literal["reply", "wait", "ignore"]
EffortLevel = Literal["default", "high"]
ReplyIntent = Literal["help", "humor", "care", "react"]

_COMP_SET = frozenset({"complete", "incomplete"})
_OP_SET = frozenset({"assign", "promote_new", "none"})
_ADDR_MAP: dict[str, Addressee] = {
    "to_self": "to_self",
    "to_bot": "to_self",
    "open_to_group": "open_to_group",
    "self_mutter": "open_to_group",
    "pair_private": "pair_private",
    "to_other": "pair_private",
}
_ACT_SET = frozenset({"reply", "wait", "ignore"})
_INTENT_SET = frozenset({"help", "humor", "care", "react"})
_INTENT_ALIASES: dict[str, ReplyIntent] = {"engage": "react"}
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _is_empty_json_value(value: Any) -> bool:
    return (
        value is None
        or (isinstance(value, str) and not value.strip())
        or (isinstance(value, (list, dict)) and not value)
    )


def _merge_duplicate_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Preserve non-null/non-empty values when an LLM emits duplicate JSON keys."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if (
            key in out
            and not _is_empty_json_value(out[key])
            and _is_empty_json_value(value)
        ):
            continue
        out[key] = value
    return out


_DIRECTOR_JSON_DECODER = json.JSONDecoder(object_pairs_hook=_merge_duplicate_json_pairs)


def _parse_director_json_object(text: str) -> dict[str, Any] | None:
    """Parse Director JSON while guarding against duplicate-key clobbering."""
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned, object_pairs_hook=_merge_duplicate_json_pairs)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        try:
            parsed = json.loads(
                candidate, object_pairs_hook=_merge_duplicate_json_pairs
            )
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    start = cleaned.find("{")
    while start != -1:
        try:
            obj, _ = _DIRECTOR_JSON_DECODER.raw_decode(cleaned, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start = cleaned.find("{", start + 1)
    return None


_SCHEMA_BLOCK = (
    "【严格 JSON 输出格式】\n"
    "必须只输出一个合法 JSON 对象，严禁输出 Markdown 代码块、解释文字或任何额外内容。\n"
    "输入约定：布尔字段缺省即 `false`；`reply_to` 为所引用消息的 `#id`。\n"
    "根对象包含 `message_updates`（数组）与 `decision`（对象）：\n"
    '- `message_updates` 采用稀疏输出：只输出 `topic_op` 为 `"assign"` 或 '
    '`"promote_new"` 的条目，未列出的消息默认视为 `"none"`'
    '（无任何话题变更时输出 `"message_updates":[]`）；'
    "省略值为 `null` 或空数组 `[]` 的键。\n"
    '  - `assign`：{"msg_id":101,"topic_op":"assign","topic_id":1}；'
    "仅在话题出现实质新进展或明显转折时才附加 `summary_update`，否则省略该键。\n"
    '  - `promote_new`：{"msg_id":101,"topic_op":"promote_new","title":"简短标题",'
    '"summary":"一句话摘要","seed_msg_ids":[98,99,101]}。\n'
    "- `message_updates` 仅针对本批 `pending_messages` 输出；"
    '严禁对 `unassigned_msg_ids` 中的历史未归类消息输出 `topic_op="none"`'
    "（历史散消息仅在被 `promote_new` 纳入 `seed_msg_ids` 时引用）。\n"
    "- 若输入包含 `just_sent_self_replies`，那是你在处理上一批期间刚发出的回复"
    "（可能晚于整批或穿插在本批 `pending_messages` 之间，"
    "请结合各条 `id` 与 `note` 判断时序），"
    "仅作防复读与时序参考（不要为其输出 `message_updates`）；"
    "对早于该回复的同话题/同图内容请勿重复发言，也勿把早于它的消息误判为在回复你刚才这句。\n"
    "- 非 `reply`（`wait`/`ignore`）时 `decision` 只填 3 个字段："
    '{"addressee":"to_self|open_to_group|pair_private",'
    '"reason":"≤30字先写角度或忽略理由","action":"wait|ignore"}\n'
    '- 仅当 `action == "reply"` 时 `decision` 填完整交接单：'
    '{"addressee":"to_self|open_to_group|pair_private",'
    '"reason":"≤30字必须写出原文之外的新角度","action":"reply",'
    '"target_msg_id":101,"should_quote":false,"effort":"low|high",'
    '"reply_brief":{"intent":"help|humor|care|react","focus":"","avoid":""}}\n'
    "- `reply_brief.focus` 选填：15~35 字内指出具体客观事实或反差焦点，"
    '严禁代写台词或句式，无明确焦点留空 `""`；`avoid` 90% 留空。'
)


@dataclass(slots=True, frozen=True)
class ReplyBrief:
    """Structured Director -> Speaker handoff brief."""

    intent: ReplyIntent = "react"
    direction: str = ""
    avoid: str = ""
    focus: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-compatible dictionary."""
        return {
            "intent": self.intent,
            "direction": self.direction,
            "focus": self.focus,
            "avoid": self.avoid,
        }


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
    addressee: Addressee = "open_to_group"
    reply_brief: ReplyBrief | None = None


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


def _normalize_addressee(raw: Any, default: Addressee = "open_to_group") -> Addressee:
    key = str(raw or "").strip().lower()
    return _ADDR_MAP.get(key, default)


def _parse_reply_brief(
    raw_brief: Any,
    aspects: tuple[str, ...],
) -> ReplyBrief | None:
    if isinstance(raw_brief, Mapping):
        raw_intent = str(raw_brief.get("intent") or "").strip().lower()
        mapped_intent = _INTENT_ALIASES.get(raw_intent, raw_intent)
        known_intent = mapped_intent in _INTENT_SET
        intent: ReplyIntent = (
            mapped_intent if known_intent else "react"  # type: ignore[assignment]
        )
        direction = str(raw_brief.get("direction") or "").strip()
        focus = str(raw_brief.get("focus") or "").strip()[:80]
        avoid = str(raw_brief.get("avoid") or "").strip()
        if direction or focus or avoid or known_intent:
            return ReplyBrief(
                intent=intent,
                direction=direction,
                avoid=avoid,
                focus=focus,
            )
    if aspects:
        return ReplyBrief(intent="react", direction="；".join(aspects), avoid="")
    return None


def build_director_system_prompt(
    *,
    persona_card: str = "",
    group_profile: str = "",
    system_prompt: str = "",
    reply_criteria_prompt: str = "",
    topic_promote_min_messages: int = 3,
    bot_name: str = "Spectra",
    bot_aliases: Sequence[str] = (),
) -> str:
    """Build a strictly deterministic, Prefix-Cache-friendly ``system`` prompt."""
    rules = (system_prompt or "").strip() or DEFAULT_DIRECTOR_SYSTEM_PROMPT
    rules = rules.replace(
        "{topic_promote_min_messages}", str(max(2, int(topic_promote_min_messages)))
    )
    rules = render_bot_identity_placeholders(
        rules, bot_name=bot_name, bot_aliases=bot_aliases
    )
    criteria = (
        reply_criteria_prompt or ""
    ).strip() or DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    criteria = render_bot_identity_placeholders(
        criteria, bot_name=bot_name, bot_aliases=bot_aliases
    )
    card = (persona_card or "").strip() or DEFAULT_DIRECTOR_PERSONA_CARD
    card = render_bot_identity_placeholders(
        card, bot_name=bot_name, bot_aliases=bot_aliases
    )

    sections: list[str] = [f"【角色内核卡】\n{card}"]
    if g := (group_profile or "").strip():
        sections.append(f"【这个群的氛围与熟人】\n{g}")
    sections.extend([rules, criteria, _SCHEMA_BLOCK])
    return "\n\n".join(sections)


def build_director_history_messages(
    history_messages: Sequence[Mapping[str, Any]],
    *,
    tz: ZoneInfo | None = None,
    owner_ids: AbstractSet[str] = frozenset(),
    bot_user_ids: AbstractSet[str] = frozenset(),
) -> list[dict[str, str]]:
    """Build immutable Stage-2 alternating ``user``/``assistant`` chat turns."""
    turns: list[dict[str, str]] = []
    for item in history_messages:
        role = str(item.get("role") or "user").strip().lower()
        raw_content = str(item.get("content") or "")
        if role == "assistant":
            formatted = clean_assistant_text(raw_content)
            if not formatted or not turns:
                continue
            turn_role = "assistant"
        else:
            content = (
                raw_content.replace("[图片识别中]", "[图片]")
                .replace("[表情包识别中]", "[表情包]")
                .strip()
            )
            if not content:
                continue
            mid = _as_int(item.get("id"))
            sender = str(item.get("sender_name") or "").strip() or "群友"
            ts = _as_int(item.get("created_at"))
            uid = str(item.get("user_id") or "").strip()
            s_role = str(item.get("sender_role") or "").strip()
            badge = resolve_sender_identity_badge(
                user_id=uid,
                sender_role=s_role,
                owner_ids=owner_ids,
                bot_user_ids=bot_user_ids,
                is_group=True,
            )
            prefix_parts: list[str] = []
            if ts is not None and ts > 0:
                dt = (
                    datetime.fromtimestamp(ts, tz=tz)
                    if tz is not None
                    else datetime.fromtimestamp(ts)
                )
                prefix_parts.append(f"[{dt.strftime('%H:%M')}]")
            if mid is not None:
                prefix_parts.append(f"#{mid}")
            if badge:
                prefix_parts.append(badge)
            prefix_parts.append(f"{sender}:")
            formatted = f"{' '.join(prefix_parts)} {content}"
            turn_role = "user"
        if turns and turns[-1]["role"] == turn_role:
            turns[-1]["content"] = f"{turns[-1]['content']}\n{formatted}"
        else:
            turns.append({"role": turn_role, "content": formatted})
    return turns


format_director_history_turns = build_director_history_messages


def build_director_user_payload(
    *,
    active_topics: Sequence[Mapping[str, Any]] = (),
    unassigned_msg_ids: Sequence[int] = (),
    unassigned_messages: Sequence[Mapping[str, Any]] = (),
    recalled_memories: Sequence[Any] = (),
    matched_jargon: Sequence[Mapping[str, Any]] = (),
    group_rhythm: Mapping[str, Any] | None = None,
    pending_messages: Sequence[Mapping[str, Any]] = (),
    just_sent_self_replies: Sequence[Mapping[str, Any]] = (),
    active_other_members: Sequence[str] = (),
    active_other_bots: Sequence[str] = (),
    extra_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the compact Stage-3 dynamic JSON payload for the final ``user`` turn."""
    out: dict[str, Any] = {
        "active_topics": [dict(t) for t in active_topics],
        "unassigned_msg_ids": [
            v for raw in unassigned_msg_ids if (v := _as_int(raw)) is not None
        ],
        "pending_messages": [dict(m) for m in pending_messages],
    }
    if active_other_members:
        out["active_other_members"] = [
            s for s in (str(x or "").strip() for x in active_other_members) if s
        ]
    if active_other_bots:
        out["active_other_bots"] = list(
            dict.fromkeys(
                s for s in (str(x or "").strip() for x in active_other_bots) if s
            )
        )
    if just_sent_self_replies:
        out["just_sent_self_replies"] = [dict(r) for r in just_sent_self_replies]
    if unassigned_messages:
        out["unassigned_messages"] = [dict(m) for m in unassigned_messages]
    if matched_jargon:
        out["matched_jargon"] = [dict(j) for j in matched_jargon]
    if recalled_memories:
        out["recalled_memories"] = list(recalled_memories)
    if group_rhythm:
        out["group_rhythm"] = dict(group_rhythm)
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
    raw_updates = parsed.get("message_updates")
    updates: list[DirectorMessageUpdate] = []
    if raw_updates is not None:
        if not isinstance(raw_updates, list):
            return None
        for item in raw_updates:
            if (
                not isinstance(item, Mapping)
                or (mid := _as_int(item.get("msg_id"))) is None
            ):
                return None
            comp = str(item.get("completeness") or "complete").strip().lower()
            op_raw = str(item.get("topic_op") or "none").strip().lower()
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
                    summary=_as_str(item.get("summary"))
                    if op == "promote_new"
                    else None,
                    seed_msg_ids=_parse_int_list(item.get("seed_msg_ids"))
                    if op == "promote_new"
                    else (),
                    addressee=_normalize_addressee(item.get("addressee")),
                )
            )

    target_id = _as_int(raw_dec.get("target_msg_id")) if is_reply else None
    fallback_addr: Addressee = "open_to_group"
    if updates:
        prim = next(
            (u for u in updates if target_id is not None and u.msg_id == target_id),
            updates[0],
        )
        fallback_addr = prim.addressee
    dec_addr = (
        _normalize_addressee(raw_dec.get("addressee"), fallback_addr)
        if raw_dec.get("addressee") is not None
        else fallback_addr
    )
    reply_brief = (
        _parse_reply_brief(raw_dec.get("reply_brief"), aspects) if is_reply else None
    )
    decision = DirectorDecision(
        action=action,
        target_msg_id=target_id,
        should_quote=_as_bool(raw_dec.get("should_quote", False))
        if is_reply
        else False,
        reply_aspects=aspects if is_reply else (),
        effort=eff,
        reason=str(raw_dec.get("reason") or "").strip(),
        addressee=dec_addr,
        reply_brief=reply_brief,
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
                kind="director",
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
        history_messages: Sequence[Mapping[str, Any]] = (),
        active_topics: Sequence[Mapping[str, Any]] = (),
        unassigned_msg_ids: Sequence[int] = (),
        unassigned_messages: Sequence[Mapping[str, Any]] = (),
        recalled_memories: Sequence[Any] = (),
        matched_jargon: Sequence[Mapping[str, Any]] = (),
        group_rhythm: Mapping[str, Any] | None = None,
        pending_messages: Sequence[Mapping[str, Any]] = (),
        just_sent_self_replies: Sequence[Mapping[str, Any]] = (),
        active_other_members: Sequence[str] = (),
        active_other_bots: Sequence[str] = (),
        extra_context: Mapping[str, Any] | None = None,
        session_key: str | None = None,
        tz: ZoneInfo | None = None,
        bot_name: str = "Spectra",
        bot_aliases: Sequence[str] = (),
        owner_ids: AbstractSet[str] = frozenset(),
        bot_user_ids: AbstractSet[str] = frozenset(),
    ) -> DirectorResult:
        """Run one structured 3-segment Director call with Fail-Closed fallback."""
        started = time.monotonic()
        if self._closed or not self.is_configured:
            return _fail_closed("client_closed" if self._closed else "not_configured")

        cfg = self._config
        sys_prompt = build_director_system_prompt(
            persona_card=persona_card or cfg.persona_card,
            group_profile=group_profile,
            system_prompt=cfg.system_prompt,
            reply_criteria_prompt=cfg.reply_criteria_prompt,
            topic_promote_min_messages=cfg.topic_promote_min_messages,
            bot_name=bot_name,
            bot_aliases=bot_aliases,
        )
        history_turns = build_director_history_messages(
            history_messages,
            tz=tz,
            owner_ids=owner_ids,
            bot_user_ids=bot_user_ids,
        )
        user_obj = build_director_user_payload(
            active_topics=active_topics,
            unassigned_msg_ids=unassigned_msg_ids,
            unassigned_messages=unassigned_messages,
            recalled_memories=recalled_memories,
            matched_jargon=matched_jargon,
            group_rhythm=group_rhythm,
            pending_messages=pending_messages,
            just_sent_self_replies=just_sent_self_replies,
            active_other_members=active_other_members,
            active_other_bots=active_other_bots,
            extra_context=extra_context,
        )
        try:
            user_str = json.dumps(
                user_obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
        except Exception as exc:
            return await self._fail(started, f"serialize_error:{type(exc).__name__}")

        messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        if history_turns:
            messages.extend(dict(t) for t in history_turns)
            if messages[-1]["role"] == "user":
                messages[-1]["content"] = (
                    f"{messages[-1]['content']}\n\n【当前场控台状态 JSON】\n{user_str}"
                )
            else:
                messages.append({"role": "user", "content": user_str})
        else:
            messages.append({"role": "user", "content": user_str})
        resp = await self._chat_transport.chat_completions(
            messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            response_format={"type": "json_object"},
            reasoning_effort=cfg.reasoning_effort,
            extra_body=cfg.extra_body,
            timeout_sec=cfg.timeout_sec,
            session_key=session_key,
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
        parsed = _parse_director_json_object(text) if text else None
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
                "director",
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
