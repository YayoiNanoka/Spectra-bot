"""MVP orchestrator wiring NapCat, Gate, Prompts, Sessions, LLM, and Trace."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import random
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, Self
from zoneinfo import ZoneInfo

from spectra.affinity import AffinitySnapshot, resolve_user_affinity
from spectra.character_detective import CharacterDetective
from spectra.character_kb import CharacterKB
from spectra.config import (
    DEFAULT_CRITIC_GATE_PROMPT,
    DEFAULT_DIRECTOR_PERSONA_CARD,
    DEFAULT_STICKER_USAGE_PROMPT,
    HOT_RELOAD_ACCESS_FIELDS,
    HOT_RELOAD_AFFINITY_FIELDS,
    HOT_RELOAD_DIRECTOR_FIELDS,
    HOT_RELOAD_GATE_FIELDS,
    HOT_RELOAD_JEV_FIELDS,
    HOT_RELOAD_LLM_FIELDS,
    HOT_RELOAD_NAPCAT_FIELDS,
    HOT_RELOAD_SESSION_FIELDS,
    HOT_RELOAD_SLEEP_FIELDS,
    HOT_RELOAD_STICKERS_FIELDS,
    AppConfig,
    call_adapter_is_dry_run,
    last_completed_sleep_end_ts,
    parse_hhmm,
    render_bot_identity_placeholders,
)
from spectra.consolidation import MemoryConsolidator
from spectra.db import Database
from spectra.diary import (
    DailyDiaryRecord,
    DiaryManager,
    DiaryStore,
    build_read_diary_tool,
    diary_date_for_dt,
)
from spectra.director import DirectorClient, DirectorDecision, DirectorResult
from spectra.director_batch import (
    _NON_STICKER_MEDIA_MARKER_RE,
    DirectorLane,
    _strip_low_signal_noise,
    advance_director_deadline,
    classify_director_lane,
    is_low_signal_message,
    message_mentions_bot_name,
)
from spectra.embedding import EmbeddingClient
from spectra.gate import (
    EntryGate,
    GateDecision,
    ReplyKind,
    _contains_refusal_keyword,
)
from spectra.image_inspector import ImageInspector, build_inspect_image_tool
from spectra.jev import JevClient
from spectra.kb import (
    KBRecallResult,
    KBWebDistiller,
    KBWebDistillReport,
    KnowledgeBase,
)
from spectra.llm import LLMClient, LLMClientPool, ToolSpec
from spectra.memory import (
    MemorySearchHit,
    MemoryStore,
    build_recall_memory_tool,
    format_jargon_reminder,
    format_mid_episode_user_reminder,
)
from spectra.messages import (
    MessageRecord,
    MessageStore,
    _is_sticker_media_item,
    is_pure_sticker_content,
    render_assistant_history,
)
from spectra.model_calls import ModelCallStore
from spectra.model_transport import (
    collect_config_secrets,
    get_current_persona_id,
    get_current_session_key,
    model_call_scope,
    register_global_model_call_observer,
    sanitize_error_body,
    sanitize_payload_for_trace,
    sanitize_text_for_trace,
    unregister_global_model_call_observer,
)
from spectra.napcat import (
    VISION_PENDING_IMAGE_TAG,
    VISION_PENDING_STICKER_TAG,
    GroupMutedError,
    GroupRecallEvent,
    InboundMessage,
    InboundPokeEvent,
    NapCatAdapter,
    OutboundSticker,
    SendResult,
    UnmuteAnchor,
    resolve_outbound_reply_segments,
    sanitize_outbound_reply_text,
    send_reply_with_result,
)
from spectra.napcat_webui import NapCatWebUIClient
from spectra.owner_channel import (
    OwnerChannel,
    OwnerDeliveryResult,
    OwnerInboundEvent,
    OwnerMessageKind,
    OwnerOutboundMessage,
    OwnerPriority,
    QQOwnerTransport,
)
from spectra.owner_identity import OwnerIdentity, OwnerIdentityCache
from spectra.personas import EffectivePersona, PersonaStore
from spectra.poke import (
    POKE_INBOUND_ACTION_TEXT,
    POKE_OUTBOUND_ACTION_TEXT,
    PokeManager,
    build_send_poke_tool,
)
from spectra.proactive import ProactiveChatScheduler
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.prompts import DEFAULT_SPEAKER_SYSTEM_PROMPT, PromptLoader
from spectra.reply_refs import (
    ReplyRefHit,
    ReplyRefStore,
    format_reply_refs_critic_hint,
    format_reply_refs_reminder,
)
from spectra.sanitizer import clean_assistant_text, normalize_literal_newlines
from spectra.sessions import (
    ClosedEpisode,
    SessionStore,
    extract_bot_user_ids_from_profile_snapshot,
    filter_recalled_memories_for_window,
    format_content_with_duplicate_image_tags,
    format_director_dynamic_reminder,
)
from spectra.signature import SignatureManager, build_set_signature_tool
from spectra.sticker_collector import StickerCollector
from spectra.stickers import (
    StickerRecord,
    StickerStore,
    build_collect_sticker_tool,
    extract_sticker_queries,
    load_sticker_base64_uri,
)
from spectra.topics import ArchivedTopic, TopicStore
from spectra.trace import (
    TraceEntry,
    TraceLogger,
    TracePayloadStore,
    compute_cache_hit_rate,
    extract_tool_steps,
    new_trace_id,
)
from spectra.usage import (
    UsageRecord,
    UsageStore,
    is_global_usage_scene,
    normalize_usage_session_key,
)
from spectra.vision import ImageCaptioner, resolve_media_cache_dir
from spectra.wd_tagger import WdTaggerEngine
from spectra.web_search import (
    WebSearchContext,
    WebSearchToolkit,
    web_search_context,
)

logger = logging.getLogger(__name__)

_NIGHTLY_RESET_WINDOW_MINUTES = 60
BEDTIME_GOODNIGHT_ACTIVE_WINDOW_SEC = 1800
_BEDTIME_GOODNIGHT_CONTEXT_LIMIT = 12
_BEDTIME_GOODNIGHT_PROMPT_TEMPLATE = (
    "现在是当地时间 {now_str}，快到你准备睡觉的时间（{sleep_start}）了。\n"
    "下面是刚才这个群里的最近几条聊天记录：\n"
    "{recent_chat}\n\n"
    "请保持你的人设语气，结合刚才大家聊的氛围，自然、简短地跟群里道一声晚安"
    "（1~2 句即可，像真正在聊天的群友困了准备去睡一样，不要突然总结复盘，"
    "也不要出现任何 AI/系统/定时器自指措辞）。"
)


@dataclass(slots=True, frozen=True)
class BedtimeGoodnightReport:
    """Summary returned by :meth:`SpectraBot.run_bedtime_goodnight_once`."""

    sleep_date: str
    sent_groups: tuple[str, ...] = ()
    skipped_groups: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class NightlyResetReport:
    """Summary returned by :meth:`SpectraBot.run_nightly_context_reset_once`."""

    cleanup_date: str
    groups_reset: int
    episodes_closed: int
    closed_episodes: tuple[ClosedEpisode, ...] = ()


def _format_mute_duration(duration_sec: int) -> str:
    """Format a mute duration in seconds as a natural concise Chinese phrase."""
    if duration_sec <= 0:
        return ""
    if duration_sec >= 86400 and duration_sec % 86400 == 0:
        return f"{duration_sec // 86400}天"
    if duration_sec >= 3600 and duration_sec % 3600 == 0:
        return f"{duration_sec // 3600}小时"
    if duration_sec >= 60 and duration_sec % 60 == 0:
        return f"{duration_sec // 60}分钟"
    if duration_sec >= 60:
        mins, secs = divmod(duration_sec, 60)
        return f"{mins}分{secs}秒"
    return f"{duration_sec}秒"


_DIRECTOR_HISTORY_MAX_MESSAGES = 60
_DIRECTOR_HISTORY_KEEP_MESSAGES = 20
_DIRECTOR_UNASSIGNED_MAX_AGE_SEC = 3600
_DIRECTOR_WAIT_TIMEOUT_SEC = 15.0


@dataclass(slots=True)
class _DirectorGroupState:
    """Per-group sliding-debounce deadlines and ``director_wait`` held state."""

    first_arrival: float | None = None
    deadline: float | None = None
    max_deadline: float | None = None
    lane: DirectorLane = "slow"
    wake_event: asyncio.Event = field(default_factory=asyncio.Event)
    pending_fast_cont_ids: set[int] = field(default_factory=set)
    held_batch: tuple[InboundMessage, ...] = ()
    held_wait_timer: asyncio.Task[None] | None = None
    wait_timeout_due: bool = False


def _merge_director_batches(
    held: Sequence[InboundMessage],
    incoming: Sequence[InboundMessage],
) -> tuple[InboundMessage, ...]:
    """Merge ``held`` and ``incoming``, deduplicating and sorting by ``db_id``."""
    merged: list[InboundMessage] = []
    seen: set[int] = set()
    for msg in (*held, *incoming):
        if msg.db_id not in seen:
            seen.add(msg.db_id)
            merged.append(msg)
    return tuple(sorted(merged, key=lambda m: m.db_id))


_GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT = DEFAULT_SPEAKER_SYSTEM_PROMPT

_NO_REPLY_STRIP_CHARS = " \t\r\n`\"'“”‘’.,。!！?？*"


def _is_msg_at_other_only(msg: InboundMessage) -> bool:
    """Return True iff ``msg`` starts with ``@other`` without mentioning bot."""
    return bool(msg.starts_with_at_other) and not bool(msg.is_mentioned_bot)


def _slim_director_group_rhythm(rhythm: Mapping[str, Any]) -> dict[str, Any]:
    """Return the slim Stage-3 ``group_rhythm`` dict for Director."""
    out: dict[str, Any] = {
        "hourly_remaining": int(rhythm.get("hourly_remaining", 0)),
    }
    sec_since = rhythm.get("sec_since_last_reply")
    if sec_since is not None:
        out["sec_since_last_reply"] = sec_since
    if rhythm.get("in_unanswered_backoff"):
        out["in_unanswered_backoff"] = True
        backoff_rem = rhythm.get("backoff_remaining_sec")
        if backoff_rem is not None:
            out["backoff_remaining_sec"] = backoff_rem
    return out


def _build_director_active_topic(topic: Any, *, current_seq: int) -> dict[str, Any]:
    """Return a slim Stage-3 ``active_topics`` item for Director."""
    item: dict[str, Any] = {
        "id": topic.id,
        "title": topic.title,
        "summary": topic.summary,
        "participants": list(topic.participants)[-4:],
    }
    if topic.last_msg_seq is not None:
        item["msgs_since_last"] = max(0, current_seq - topic.last_msg_seq)
    if topic.bot_reply_count > 0:
        item["self_participated"] = True
    if topic.last_bot_seq is not None:
        item["msgs_since_self_reply"] = max(0, current_seq - topic.last_bot_seq)
    return item


def _collect_active_other_members(
    history_rows: Sequence[MessageRecord],
    batch: Sequence[InboundMessage],
    *,
    self_id: str,
    bot_name: str,
    bot_aliases: Sequence[str] = (),
) -> list[str]:
    """Extract deduplicated other-member names (len >= 2) from recent messages."""
    sid = str(self_id or "").strip()
    excluded_cf = {
        s.casefold()
        for raw in (bot_name, *bot_aliases)
        if (s := str(raw or "").strip())
    }
    seen_cf: set[str] = set()
    names: list[str] = []

    def _add(role: str, user_id: str, sender_name: str) -> None:
        if role != "user":
            return
        if sid and str(user_id or "").strip() == sid:
            return
        name = str(sender_name or "").strip()
        if len(name) < 2:
            return
        cf = name.casefold()
        if cf in excluded_cf or cf in seen_cf:
            return
        seen_cf.add(cf)
        names.append(name)

    for r in history_rows:
        _add(r.role, r.user_id, r.sender_name)
    for m in batch:
        _add("user", m.user_id, m.sender_name)
    return names


def _compile_identity_pattern(term: str) -> re.Pattern[str]:
    """Compile an ASCII-word-boundary-safe, case-insensitive pattern for ``term``."""
    escaped = re.escape(term)
    prefix = (
        r"(?<![A-Za-z0-9_])"
        if (term[0].isascii() and (term[0].isalnum() or term[0] == "_"))
        else ""
    )
    suffix = (
        r"(?![A-Za-z0-9_])"
        if (term[-1].isascii() and (term[-1].isalnum() or term[-1] == "_"))
        else ""
    )
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


def _resolve_identity_mentions(
    text: str,
    *,
    starts_with_at_other: bool,
    is_mentioned_bot: bool,
    bot_name: str,
    bot_aliases: Sequence[str] = (),
    active_other_members: Sequence[str] = (),
    self_id: str = "",
) -> tuple[bool, list[str]]:
    """Resolve bot vs other-member mentions via ASCII boundaries & longest-span-wins.

    Strips leading ``[回复 ...]`` quote headers and non-bot ``@name(qq)`` tokens
    before scanning names so quoted headers or peer nicknames cannot false-match.
    """
    if not text:
        return False, []
    body = _strip_leading_reply_prefix(text)
    if not body:
        return False, []
    sid = str(self_id or "").strip()
    bot_scan_text = _AT_USER_MENTION_RE.sub(
        lambda m: (
            m.group(0)
            if (sid and m.group(2).strip() == sid)
            else (" " * len(m.group(0)))
        ),
        body,
    )
    spans: list[tuple[int, int, bool, str]] = []
    if not starts_with_at_other and bot_scan_text.strip():
        seen_bot: set[str] = set()
        for raw in (bot_name, *bot_aliases):
            cleaned = str(raw or "").strip()
            if len(cleaned) < 2:
                continue
            cf = cleaned.casefold()
            if cf in seen_bot:
                continue
            seen_bot.add(cf)
            for m in _compile_identity_pattern(cleaned).finditer(bot_scan_text):
                spans.append((m.start(), m.end(), True, cleaned))
    for raw in active_other_members:
        cleaned = str(raw or "").strip()
        if len(cleaned) < 2:
            continue
        for m in _compile_identity_pattern(cleaned).finditer(body):
            spans.append((m.start(), m.end(), False, cleaned))
    if not spans:
        return False, []
    surviving = [
        sp
        for sp in spans
        if not any(
            os <= sp[0] and sp[1] <= oe and (oe - os) > (sp[1] - sp[0])
            for os, oe, _, _ in spans
        )
    ]
    mentions_bot = any(is_bot for _, _, is_bot, _ in surviving)
    if is_mentioned_bot or mentions_bot:
        return mentions_bot, []
    other_names: list[str] = []
    seen_other: set[str] = set()
    for _, _, is_bot, name in surviving:
        if is_bot:
            continue
        cf = name.casefold()
        if cf not in seen_other:
            seen_other.add(cf)
            other_names.append(name)
    return False, other_names


def _compute_mentions_bot_name(
    msg: InboundMessage,
    *,
    bot_name: str,
    bot_aliases: Sequence[str] = (),
    active_other_members: Sequence[str] = (),
) -> bool:
    """Return True if ``msg`` (not ``@other``) explicitly contains bot name/alias."""
    mentions_bot, _ = _resolve_identity_mentions(
        str(msg.content or ""),
        starts_with_at_other=bool(msg.starts_with_at_other),
        is_mentioned_bot=bool(msg.is_mentioned_bot),
        bot_name=bot_name,
        bot_aliases=bot_aliases,
        active_other_members=active_other_members,
        self_id=str(msg.self_id or ""),
    )
    return mentions_bot


def _compute_mentioned_other_names(
    msg: InboundMessage,
    *,
    mentions_bot_name: bool,
    active_other_members: Sequence[str],
    bot_name: str = "",
    bot_aliases: Sequence[str] = (),
) -> list[str]:
    """Return other active member names mentioned when not addressing bot."""
    if msg.is_mentioned_bot or mentions_bot_name or not active_other_members:
        return []
    _, other_names = _resolve_identity_mentions(
        str(msg.content or ""),
        starts_with_at_other=bool(msg.starts_with_at_other),
        is_mentioned_bot=bool(msg.is_mentioned_bot),
        bot_name=bot_name,
        bot_aliases=bot_aliases,
        active_other_members=active_other_members,
        self_id=str(msg.self_id or ""),
    )
    return other_names


_AT_OTHER_STRONG_WINDOW_SEC = 30
_AT_OTHER_WEAK_WINDOW_SEC = 60
_AT_OTHER_UNRELATED_CLEAR_COUNT = 2
_AT_BOT_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])@Bot(?![A-Za-z0-9_])", re.IGNORECASE)
_AT_USER_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])@([^@\n]+?)\(([A-Za-z0-9_-]+)\)"
)
_NON_SUBSTANTIVE_RE = re.compile(
    r"[\s\.,!?;:\"'`~\-_=+\(\)\[\]\{\}<>/\\|@#$%^&*"
    r"，。！？、；：“”‘’（）【】《》…—～·]+"
)


@dataclass(slots=True, frozen=True)
class _AtOtherFollowupInfo:
    """Inherited ``@other`` followup metadata for a pending group message."""

    target_qq: str
    target_name: str
    gap_sec: int
    is_strong: bool


@dataclass(slots=True, frozen=True)
class _FollowupTimelineItem:
    """Normalized chronological group message for ``continues_at_other`` scans."""

    db_id: int
    role: str
    user_id: str
    sender_name: str
    content: str
    created_at: int
    platform_message_id: str | None = None
    reply_to_message_id: str | None = None
    is_mentioned_bot: bool = False


def _strip_leading_reply_prefix(text: str) -> str:
    """Strip leading ``[回复 ...]`` blocks (supporting nested brackets)."""
    s = str(text or "").lstrip()
    while s.startswith("[回复"):
        depth = 0
        end_idx = -1
        for idx, ch in enumerate(s):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end_idx = idx
                    break
        if end_idx == -1:
            break
        s = s[end_idx + 1 :].lstrip()
    return s


def _extract_leading_reply_name(text: str) -> str | None:
    """Extract the quoted sender name from a leading ``[回复 name...]`` prefix."""
    s = str(text or "").lstrip()
    if not s.startswith("[回复 "):
        return None
    depth = 0
    end_idx = -1
    for idx, ch in enumerate(s):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end_idx = idx
                break
    if end_idx == -1:
        return None
    header = s[4:end_idx]
    colon = header.find(":")
    if colon != -1:
        header = header[:colon]
    name = header.strip()
    return name or None


def _is_substantive_group_message(text: str) -> bool:
    """Return True if ``text`` has >= 2 non-whitespace/non-punctuation chars."""
    body = _strip_leading_reply_prefix(text)
    cleaned = _NON_SUBSTANTIVE_RE.sub("", body)
    return len(cleaned) >= 2


def _parse_at_other_targets(
    content: str,
    *,
    self_id: str,
) -> tuple[list[tuple[str, str]], bool]:
    """Parse non-bot ``@name(qq)`` targets and whether message is pure ``@other``."""
    body = _strip_leading_reply_prefix(content)
    if not body:
        return [], False
    sid = str(self_id or "").strip()
    targets: list[tuple[str, str]] = []
    seen_qq: set[str] = set()
    spans: list[tuple[int, int]] = []
    for match in _AT_USER_MENTION_RE.finditer(body):
        name = match.group(1).strip()
        qq = match.group(2).strip()
        if not qq or (sid and qq == sid):
            continue
        spans.append((match.start(), match.end()))
        if qq not in seen_qq:
            seen_qq.add(qq)
            targets.append((qq, name or qq))
    if not targets:
        return [], False
    # Pure @other iff stripping all @other spans and punctuation leaves nothing.
    pieces: list[str] = []
    cursor = 0
    for start, end in spans:
        pieces.append(body[cursor:start])
        cursor = end
    pieces.append(body[cursor:])
    remainder = _NON_SUBSTANTIVE_RE.sub("", "".join(pieces))
    return targets, (len(remainder) == 0)


def _message_mentions_bot_identity(
    content: str,
    *,
    is_mentioned_bot: bool,
    self_id: str = "",
    bot_name: str,
    bot_aliases: Sequence[str] = (),
    active_other_members: Sequence[str] = (),
) -> bool:
    """Return True if a message explicitly ``@Bot`` or names the bot/aliases."""
    if is_mentioned_bot:
        return True
    body = _strip_leading_reply_prefix(content)
    if not body:
        return False
    if _AT_BOT_TOKEN_RE.search(body):
        return True
    sid = str(self_id or "").strip()
    # Strip non-bot @name(qq) mentions before substring name matching so a
    # peer nickname containing bot_name/bot_aliases never false-matches Bot.
    body_without_at_other = _AT_USER_MENTION_RE.sub(
        lambda m: m.group(0) if (sid and m.group(2).strip() == sid) else " ",
        body,
    )
    mentions_bot, _ = _resolve_identity_mentions(
        body_without_at_other,
        starts_with_at_other=False,
        is_mentioned_bot=False,
        bot_name=bot_name,
        bot_aliases=bot_aliases,
        active_other_members=active_other_members,
    )
    return mentions_bot


def _is_reply_outside_at_other_pair(
    *,
    reply_to_message_id: str | None,
    content: str,
    sender_name: str,
    sender_user_id: str,
    self_id: str,
    target_qq_set: frozenset[str],
    target_name_cf: frozenset[str],
    replied_authors: Mapping[str, tuple[str, str]],
) -> bool:
    """Return True if an explicit reply targets Bot or a third party."""
    if not reply_to_message_id:
        return False
    replied = replied_authors.get(reply_to_message_id)
    if replied is not None:
        r_role, r_uid = replied
        if r_role == "assistant" or (self_id and r_uid == self_id):
            return True
        return r_uid not in target_qq_set and r_uid != sender_user_id
    r_name = _extract_leading_reply_name(content)
    sender_cf = str(sender_name or "").strip().casefold()
    if r_name and (
        r_name.casefold() in target_name_cf
        or r_name in target_qq_set
        or (sender_cf and r_name.casefold() == sender_cf)
    ):
        return False
    return True


def _compute_at_other_followups(
    history_rows: Sequence[MessageRecord],
    batch: Sequence[InboundMessage],
    *,
    self_id: str,
    bot_name: str,
    bot_aliases: Sequence[str] = (),
    active_other_members: Sequence[str] = (),
    replied_authors: Mapping[str, tuple[str, str]] = {},
) -> dict[int, _AtOtherFollowupInfo]:
    """Compute stateless two-tier ``continues_at_other`` inheritance for ``batch``.

    Scans ``history_rows`` plus earlier items in ``batch`` (no in-memory dict).
    Strong tier: prior pure ``@other`` by same user within 0..30s.
    Weak tier: prior text + ``@other`` within 0..60s, or pure ``@other`` within 31..60s.
    """
    sid = str(self_id or "").strip()
    timeline_by_id: dict[int, _FollowupTimelineItem] = {}
    for r in history_rows:
        timeline_by_id[r.id] = _FollowupTimelineItem(
            db_id=r.id,
            role=r.role,
            user_id=str(r.user_id or ""),
            sender_name=str(r.sender_name or ""),
            content=str(r.content or ""),
            created_at=int(r.created_at),
            platform_message_id=r.platform_message_id,
            reply_to_message_id=r.reply_to_message_id,
            is_mentioned_bot=False,
        )
    for m in batch:
        timeline_by_id[m.db_id] = _FollowupTimelineItem(
            db_id=m.db_id,
            role="user",
            user_id=str(m.user_id or ""),
            sender_name=str(m.sender_name or ""),
            content=str(m.content or ""),
            created_at=int(m.timestamp),
            platform_message_id=m.message_id or None,
            reply_to_message_id=m.reply_to_message_id,
            is_mentioned_bot=bool(m.is_mentioned_bot),
        )
    timeline = [timeline_by_id[k] for k in sorted(timeline_by_id)]

    results: dict[int, _AtOtherFollowupInfo] = {}
    for m in batch:
        if m.is_mentioned_bot or m.starts_with_at_other:
            continue
        if _message_mentions_bot_identity(
            str(m.content or ""),
            is_mentioned_bot=False,
            self_id=sid,
            bot_name=bot_name,
            bot_aliases=bot_aliases,
            active_other_members=active_other_members,
        ):
            continue
        m_targets, _ = _parse_at_other_targets(str(m.content or ""), self_id=sid)
        if m_targets:
            # Rule 3: M itself @-mentions another user -> single-message rule.
            continue

        u_id = str(m.user_id or "")
        m_ts = int(m.timestamp)
        between: list[_FollowupTimelineItem] = []

        for e in reversed(timeline):
            if e.db_id >= m.db_id:
                continue
            gap_sec = m_ts - e.created_at
            if gap_sec > _AT_OTHER_WEAK_WINDOW_SEC:
                break
            if gap_sec < 0:
                if e.role == "user" and e.user_id == u_id:
                    break
                continue

            if e.role == "user" and e.user_id == u_id:
                if _message_mentions_bot_identity(
                    e.content,
                    is_mentioned_bot=e.is_mentioned_bot,
                    self_id=sid,
                    bot_name=bot_name,
                    bot_aliases=bot_aliases,
                    active_other_members=active_other_members,
                ):
                    # Rule 5: U explicitly addressed Bot in between -> clear.
                    break
                e_targets, e_is_pure = _parse_at_other_targets(e.content, self_id=sid)
                if e_targets:
                    target_qq, target_name = e_targets[0]
                    target_qq_set = frozenset(qq for qq, _ in e_targets)
                    target_name_cf = frozenset(name.casefold() for _, name in e_targets)
                    # Rule 2: M explicitly replied to third party or Bot -> clear.
                    if _is_reply_outside_at_other_pair(
                        reply_to_message_id=m.reply_to_message_id,
                        content=str(m.content or ""),
                        sender_name=str(m.sender_name or ""),
                        sender_user_id=u_id,
                        self_id=sid,
                        target_qq_set=target_qq_set,
                        target_name_cf=target_name_cf,
                        replied_authors=replied_authors,
                    ):
                        break

                    # Rule 4: check intervening messages between prev and M.
                    unrelated_substantive = 0
                    cleared = False
                    for b in between:
                        if b.role == "user" and b.user_id == u_id:
                            if _is_reply_outside_at_other_pair(
                                reply_to_message_id=b.reply_to_message_id,
                                content=b.content,
                                sender_name=b.sender_name,
                                sender_user_id=u_id,
                                self_id=sid,
                                target_qq_set=target_qq_set,
                                target_name_cf=target_name_cf,
                                replied_authors=replied_authors,
                            ):
                                cleared = True
                                break
                            continue
                        if b.role == "user" and b.user_id in target_qq_set:
                            # Original @other target replied -> do NOT clear!
                            continue
                        if _is_substantive_group_message(b.content):
                            unrelated_substantive += 1
                            if unrelated_substantive >= _AT_OTHER_UNRELATED_CLEAR_COUNT:
                                cleared = True
                                break
                    if not cleared:
                        is_strong = e_is_pure and (
                            0 <= gap_sec <= _AT_OTHER_STRONG_WINDOW_SEC
                        )
                        results[m.db_id] = _AtOtherFollowupInfo(
                            target_qq=target_qq,
                            target_name=target_name,
                            gap_sec=gap_sec,
                            is_strong=is_strong,
                        )
                    break
                between.append(e)
            else:
                between.append(e)
    return results


def _select_recall_queries(
    target: InboundMessage,
    batch: Sequence[InboundMessage],
) -> list[str]:
    """Select the focus message plus at most one distinct-topic/speaker query.

    Avoids concatenating an entire multi-topic group batch into a single
    embedding query (which dilutes cosine similarity across unrelated threads).
    """
    focus_msg: InboundMessage | None = target if target.content.strip() else None
    if focus_msg is None:
        for msg in reversed(batch):
            if msg.content.strip():
                focus_msg = msg
                break
    if focus_msg is None:
        return []

    focus_text = focus_msg.content.strip()
    focus_key = focus_text.casefold()
    focus_user = str(focus_msg.user_id).strip()
    focus_reply = focus_msg.reply_to_message_id

    # Prefer a message from a different speaker or replying to a different thread,
    # skipping pure stickers when substantive text is available.
    secondary_diff_thread: str | None = None
    secondary_diff_speaker: str | None = None
    for msg in reversed(batch):
        if msg.db_id == focus_msg.db_id:
            continue
        text = msg.content.strip()
        if not text or text.casefold() == focus_key:
            continue
        if msg.is_pure_sticker:
            continue
        user = str(msg.user_id).strip()
        is_diff_speaker = bool(user and user != focus_user)
        is_diff_reply = bool(
            msg.reply_to_message_id
            and msg.reply_to_message_id != focus_reply
            and msg.reply_to_message_id != focus_msg.message_id
        )
        if is_diff_speaker and is_diff_reply and secondary_diff_thread is None:
            secondary_diff_thread = text
            break
        if is_diff_reply and secondary_diff_thread is None:
            secondary_diff_thread = text
        elif is_diff_speaker and secondary_diff_speaker is None:
            secondary_diff_speaker = text

    secondary = secondary_diff_thread or secondary_diff_speaker
    if secondary:
        return [focus_text, secondary]
    return [focus_text]


def _recall_hit_sort_key(
    hit: MemorySearchHit,
) -> tuple[int, float, float, int, int]:
    """Ranking key for deduplicating merged multi-query memory recall hits."""
    has_vec = 1 if hit.vector_score is not None else 0
    score = hit.vector_score if hit.vector_score is not None else 0.0
    return (
        has_vec,
        score,
        hit.item.confidence,
        hit.item.updated_at,
        hit.item.id,
    )


_CRITIC_CODE_FENCE_RE = re.compile(
    r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE
)
_CRITIC_VERDICT_FALLBACK_RE = re.compile(
    r'"verdict"\s*:\s*"(PASS|DROP)"', re.IGNORECASE
)
_CRITIC_REASON_FALLBACK_RE = re.compile(r'"reason"\s*:\s*"([^"\r\n]{1,60})"', re.DOTALL)


def _parse_critic_gate_verdict(raw_text: str) -> tuple[str | None, str]:
    """Parse ``{"verdict": "PASS"|"DROP", "reason": "..."}`` from Critic output."""
    cleaned = str(raw_text or "").strip()
    if not cleaned:
        return None, ""
    candidates: list[str] = [cleaned]
    for match in _CRITIC_CODE_FENCE_RE.finditer(cleaned):
        inner = match.group(1).strip()
        if inner:
            candidates.append(inner)
    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            parsed = None
            start = cand.find("{")
            while start != -1:
                try:
                    obj, _ = decoder.raw_decode(cand, start)
                    if isinstance(obj, dict):
                        parsed = obj
                        break
                except json.JSONDecodeError:
                    pass
                start = cand.find("{", start + 1)
        if isinstance(parsed, Mapping):
            raw_v = str(parsed.get("verdict") or "").strip().upper()
            if raw_v in {"PASS", "DROP"}:
                reason = str(parsed.get("reason") or "").strip()[:60]
                return raw_v, reason
    m_v = _CRITIC_VERDICT_FALLBACK_RE.search(cleaned)
    if m_v is not None:
        m_r = _CRITIC_REASON_FALLBACK_RE.search(cleaned)
        return m_v.group(1).upper(), (m_r.group(1).strip()[:60] if m_r else "")
    head_upper = cleaned.splitlines()[0].strip().upper()
    if head_upper in {"PASS", "DROP"}:
        return head_upper, ""
    return None, ""


_MEDIA_TAG_PREFIXES: tuple[str, ...] = (
    "图片",
    "梗图",
    "表情包",
    "动画表情",
    "擦边/色图",
    "视频",
    "语音",
    "文件",
    "分享卡片",
    "卡片消息",
    "卡片图片",
    "转发",
    "合并转发",
)


def _extract_media_sha256s(media: Sequence[Any] | None) -> tuple[str, ...]:
    """Extract normalized non-sticker ``sha256`` strings from media items."""
    if not media:
        return ()
    seen: set[str] = set()
    result: list[str] = []
    for item in media:
        if not isinstance(item, Mapping) or _is_sticker_media_item(item):
            continue
        sha = str(item.get("sha256") or "").strip().lower()
        if sha and sha not in seen:
            seen.add(sha)
            result.append(sha)
    return tuple(result)


def _strip_top_level_media_tags(text: str) -> str:
    """Remove top-level ``[图片...]`` / ``[梗图...]`` / etc. tags from ``text``."""
    if not text or "[" not in text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "[":
            out.append(text[i])
            i += 1
            continue
        depth = 0
        end = -1
        for j in range(i, n):
            ch = text[j]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end < 0:
            out.append(text[i])
            i += 1
            continue
        inner = text[i + 1 : end].strip()
        if any(inner.startswith(prefix) for prefix in _MEDIA_TAG_PREFIXES):
            i = end + 1
            continue
        out.append(text[i : end + 1])
        i = end + 1
    return "".join(out)


def _has_meaningful_text_besides_media(content: str) -> bool:
    """Return ``True`` if ``content`` carries non-noise text outside media tags."""
    stripped_tags = _strip_top_level_media_tags(str(content or ""))
    return bool(_strip_low_signal_noise(stripped_tags))


def _is_rich_media_record(content: str, media: Sequence[Any] | None) -> bool:
    """Return ``True`` if a message carries non-sticker rich media."""
    if media and any(not _is_sticker_media_item(item) for item in media):
        return True
    return bool(_NON_STICKER_MEDIA_MARKER_RE.search(str(content or "")))


_NO_REPLY_BRACKETED_HEAD_RE = re.compile(
    r"^(?:[\s`*_'\"“”‘’~]+)?\[\s*NO_REPLY\s*\]",
    re.IGNORECASE,
)
_NO_REPLY_BARE_LINE_RE = re.compile(
    r"^(?:[\s`*_'\"“”‘’~]+)?NO_REPLY(?:[\s`*_'\"“”‘’~.:：,，;；!！。\-—(（\[【]*)$",
    re.IGNORECASE,
)
_NO_REPLY_BARE_DELIM_RE = re.compile(
    r"^(?:[\s`*_'\"“”‘’~]+)?NO_REPLY(?:[`*_'\"“”‘’~]+)?\s*[:：\-—(（]",
    re.IGNORECASE,
)


def _is_speaker_no_reply(text: str) -> bool:
    """Return True if the speaker output is a ``[NO_REPLY]`` / ``NO_REPLY`` abstention.

    Matches exact abstentions as well as leading ``[NO_REPLY]`` tokens or
    standalone first-line ``NO_REPLY`` with optional markdown styling or brief
    trailing rationale, while avoiding false positives on normal discussion
    sentences like ``NO_REPLY 是什么意思？``.
    """
    stripped = str(text or "").strip()
    if not stripped:
        return False
    cleaned = stripped.strip(_NO_REPLY_STRIP_CHARS).strip()
    if cleaned and cleaned.upper() in {"[NO_REPLY]", "NO_REPLY"}:
        return True
    if _NO_REPLY_BRACKETED_HEAD_RE.match(stripped):
        return True
    first_line = stripped.splitlines()[0].strip()
    if _NO_REPLY_BARE_LINE_RE.match(first_line):
        return True
    return bool(_NO_REPLY_BARE_DELIM_RE.match(first_line))


_SERVICE_TAIL_RE = re.compile(
    r"要不要|要不(?!然|是)|(?:^|[，,；;。！？\s])不如|想(?!多了).{0,6}的话|"
    r"愿意.{0,6}吗|需要我|要我.{0,6}吗|"
    r"我再.{0,4}[说讲]|卡在哪|(?<!不知道)是哪[种个一]|想停在哪|你那边.{0,8}[什哪]"
)
_EITHER_OR_TAIL_RE = re.compile(r"是[^，。！？?\n]{1,12}还是[^，。！？?\n]{1,12}")
_SHADOW_TAIL_QUESTION_RE = re.compile(r"[？?][~～!！…\s]*$")
_RHETORICAL_TRAIL_RE = re.compile(r"[~～!！…\s]+$")
_FORBIDDEN_RHETORICAL_RE = re.compile(
    r"要不要|准备|打算|什么时候|哪里|哪个|哪种|怎么[做办搞弄]|几[点个天]|"
    r"需要.{0,4}吗|愿意.{0,4}吗|方便.{0,4}吗|可以.{0,4}吗|有空吗|在干嘛|干嘛呢"
)


def _strip_sticker_markers(text: str) -> str:
    if not text:
        return ""
    cleaned, _ = extract_sticker_queries(text, max_queries=0)
    return cleaned


def is_allowed_rhetorical_question(text: str) -> bool:
    """Return True iff ``text`` is a natural rhetorical banter/teasing question."""
    if not text:
        return False
    cleaned = _strip_sticker_markers(text)
    cleaned = _RHETORICAL_TRAIL_RE.sub("", cleaned).strip()
    if not cleaned or cleaned[-1] not in {"?", "？"}:
        return False
    body = cleaned.rstrip("?？").strip()
    if not body or len(body) > 24:
        return False
    return _FORBIDDEN_RHETORICAL_RE.search(body) is None


def trim_initiation_tail_bubbles(
    text: str,
    *,
    intent: str | None,
    seg_cfg: Any,
    forward_threshold: int | None = None,
) -> tuple[str, list[str], bool]:
    """Strip trailing solicitation or disallowed question bubbles for ``initiation``.

    Returns ``(trimmed_text, trimmed_bubbles, shadow_tail_question)``.
    Never deletes the first bubble and stops at the first non-matching tail bubble.
    """
    if not text or "```" in text:
        stripped = _strip_sticker_markers(text) if text else ""
        return text, [], bool(stripped and _SHADOW_TAIL_QUESTION_RE.search(stripped))
    segments = resolve_outbound_reply_segments(
        text, seg_cfg, forward_threshold=forward_threshold
    )
    if not segments:
        return text, [], False
    norm_intent = (intent or "").strip().lower()
    is_humor = norm_intent == "humor"
    rhetorical_allowed = norm_intent in {"humor", "react", ""}
    trimmed_rev: list[str] = []
    while len(segments) > 1:
        raw_tail, clean_tail = segments[-1]
        matched = bool(_SERVICE_TAIL_RE.search(clean_tail))
        if not matched:
            stripped_raw = _strip_sticker_markers(raw_tail)
            if _SHADOW_TAIL_QUESTION_RE.search(stripped_raw):
                matched = not (
                    rhetorical_allowed and is_allowed_rhetorical_question(raw_tail)
                )
            elif not is_humor:
                matched = bool(_EITHER_OR_TAIL_RE.search(clean_tail))
        if not matched:
            break
        segments.pop()
        trimmed_rev.append(clean_tail)
    trimmed = list(reversed(trimmed_rev))
    final_text = "".join(raw for raw, _ in segments).strip() if trimmed else text
    tail_stripped = _strip_sticker_markers(final_text)
    shadow_q = bool(_SHADOW_TAIL_QUESTION_RE.search(tail_stripped))
    return final_text, trimmed, shadow_q


def _format_unmute_reminder(anchor: UnmuteAnchor, *, wrap_tag: bool = True) -> str:
    """Format a one-shot ephemeral ``<system-reminder>`` for post-unmute turns."""
    op = anchor.operator_name.strip() or "管理员"
    dur = _format_mute_duration(anchor.duration_sec)
    if dur:
        body = (
            f"【群状态提示】你此前在当前群被{op}禁言了{dur}，"
            "刚刚解除禁言并恢复发言；无需刻意强行提起或刷屏，"
            "如语境合适可按自身人设自然带出一句反应。"
        )
    else:
        body = (
            f"【群状态提示】你此前在当前群被{op}禁言，"
            "刚刚解除禁言并恢复发言；无需刻意强行提起或刷屏，"
            "如语境合适可按自身人设自然带出一句反应。"
        )
    if not wrap_tag:
        return body
    return f"<system-reminder>\n{body}\n</system-reminder>"


def _merge_tools(
    primary: Sequence[ToolSpec],
    secondary: Sequence[ToolSpec],
) -> tuple[ToolSpec, ...]:
    """Merge tool sequences, preserving order and primary precedence on collisions."""
    merged: list[ToolSpec] = []
    seen: set[str] = set()
    for spec in (*primary, *secondary):
        if spec.name in seen:
            continue
        seen.add(spec.name)
        merged.append(spec)
    return tuple(merged)


def _extract_tool_call_names(
    messages: Sequence[Mapping[str, Any]],
    *,
    start_index: int,
) -> list[str]:
    """Extract ordered tool names invoked during ``LLMClient.run_tool_loop``."""
    names: list[str] = []
    for msg in messages[start_index:]:
        if msg.get("role") != "assistant":
            continue
        raw_calls = msg.get("tool_calls")
        if not isinstance(raw_calls, list):
            continue
        for call in raw_calls:
            if not isinstance(call, Mapping):
                continue
            func = call.get("function")
            if isinstance(func, Mapping):
                name = func.get("name")
                if isinstance(name, str) and name:
                    names.append(name)
    return names


class SpectraBot:
    """Main async runtime orchestrating all Spectra-bot MVP subsystems.

    Accepts optional pre-built dependencies so both the production CLI and
    offline end-to-end tests exercise the exact same orchestration code path.

    Args:
        config: Validated root :class:`spectra.config.AppConfig`.
        db: Optional externally managed :class:`spectra.db.Database`.
        captioner: Optional externally managed :class:`spectra.vision.ImageCaptioner`.
        jev_client: Optional externally managed :class:`spectra.jev.JevClient`.
        llm_client: Optional externally managed :class:`spectra.llm.LLMClient`.
        adapter: Optional externally managed :class:`spectra.napcat.NapCatAdapter`.
        web_search: Optional externally managed
            :class:`spectra.web_search.WebSearchToolkit`. When omitted and
            ``config.web_search.enabled`` is ``True``, an owned toolkit is
            created in :meth:`start` and closed in :meth:`close`.
        embedding_client: Optional externally managed
            :class:`spectra.embedding.EmbeddingClient`.
        memory_store: Optional externally managed
            :class:`spectra.memory.MemoryStore`.
        consolidator: Optional externally managed
            :class:`spectra.consolidation.MemoryConsolidator`. When omitted and
            ``on_episode_closed`` is ``None`` while both ``config.memory.enabled``
            and ``config.memory.consolidation_enabled`` are ``True``, an owned
            consolidator is created in :meth:`start` and closed in :meth:`close`.
        on_episode_closed: Optional async callback invoked whenever short-episode
            segmentation closes a non-empty previous episode. Errors raised by
            this callback are logged and never disrupt live replies.
        tools: Optional sequence of :class:`spectra.llm.ToolSpec` exposed to the
            agent tool loop. Caller-provided tools take precedence over web
            search and built-in recall tools on name collisions.
        sleep_fn: Injectable async sleep function for gate debounce and
            segmented replies.
        clock_fn: Injectable monotonic clock function in seconds.
        rand_fn: Injectable uniform ``[0.0, 1.0)`` RNG for AstrBot probability
            fallback.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        db: Database | None = None,
        captioner: ImageCaptioner | None = None,
        character_kb: CharacterKB | None = None,
        wd_tagger: WdTaggerEngine | None = None,
        character_detective: CharacterDetective | None = None,
        image_inspector: ImageInspector | None = None,
        jev_client: JevClient | None = None,
        llm_client: LLMClient | None = None,
        adapter: NapCatAdapter | None = None,
        napcat_webui: NapCatWebUIClient | None = None,
        owner_channel: OwnerChannel | None = None,
        web_search: WebSearchToolkit | None = None,
        embedding_client: EmbeddingClient | None = None,
        memory_store: MemoryStore | None = None,
        kb_store: KnowledgeBase | None = None,
        persona_store: PersonaStore | None = None,
        reply_ref_store: ReplyRefStore | None = None,
        sticker_store: StickerStore | None = None,
        poke_manager: PokeManager | None = None,
        proactive_scheduler: ProactiveChatScheduler | None = None,
        diary_store: DiaryStore | None = None,
        diary_manager: DiaryManager | None = None,
        signature_manager: SignatureManager | None = None,
        on_daily_diary_created: (
            Callable[[DailyDiaryRecord], Awaitable[None]] | None
        ) = None,
        consolidator: MemoryConsolidator | None = None,
        profile_synthesizer: ProfileSynthesisManager | None = None,
        on_episode_closed: Callable[[ClosedEpisode], Awaitable[None]] | None = None,
        on_nightly_group_reset: (
            Callable[[str, ClosedEpisode | None, int], Awaitable[None] | None] | None
        ) = None,
        director_client: DirectorClient | None = None,
        topic_store: TopicStore | None = None,
        on_topic_archived: (
            Callable[[ArchivedTopic], Awaitable[None] | None] | None
        ) = None,
        tools: Sequence[ToolSpec] = (),
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        wall_clock_fn: Callable[[], float] = time.time,
        rand_fn: Callable[[], float] = random.random,
        vision_wait_timeout_sec: float = 8.0,
        gate_shadow_backoff_only: bool = False,
        model_call_max_rows: int | None = None,
        disable_background_schedulers: bool = False,
    ) -> None:
        self._config = config
        self._db = db
        self._owns_db = db is None
        self._captioner = captioner
        self._owns_captioner = captioner is None
        self._character_kb = character_kb
        self._wd_tagger = wd_tagger
        self._owns_wd_tagger = wd_tagger is None
        self._character_detective = character_detective
        self._owns_character_detective = character_detective is None
        self._image_inspector = image_inspector
        self._owns_image_inspector = image_inspector is None
        self._jev_client = jev_client
        self._owns_jev_client = jev_client is None
        self._llm_client = llm_client
        self._llm_pool: LLMClientPool | None = None
        self._owns_llm_client = llm_client is None
        self._adapter = adapter
        self._napcat_webui = napcat_webui
        self._owns_napcat_webui = napcat_webui is None
        self._web_search = web_search
        self._owns_web_search = web_search is None
        self._embedding_client = embedding_client
        self._owns_embedding_client = embedding_client is None
        self._memory_store = memory_store
        self._kb = kb_store
        self._kb_distiller: KBWebDistiller | None = None
        self._persona_store = persona_store
        self._reply_ref_store = reply_ref_store
        self._sticker_store = sticker_store
        self._sticker_collector: StickerCollector | None = None
        self._poke_manager = poke_manager
        self._proactive_scheduler = proactive_scheduler
        self._diary_store = diary_store
        self._diary_manager = diary_manager
        self._signature_manager = signature_manager
        self._on_daily_diary_created = on_daily_diary_created
        self._consolidator = consolidator
        self._owns_consolidator = consolidator is None
        self._profile_synthesizer = profile_synthesizer
        self._owns_profile_synthesizer = profile_synthesizer is None
        self._on_episode_closed = on_episode_closed
        self._on_nightly_group_reset = on_nightly_group_reset
        self._director_client = director_client
        self._owns_director_client = director_client is None
        self._topic_store = topic_store
        self._on_topic_archived = on_topic_archived
        self._director_queues: dict[str, list[InboundMessage]] = {}
        self._director_workers: dict[str, asyncio.Task[None]] = {}
        self._director_states: dict[str, _DirectorGroupState] = {}
        self._director_wait_timeout_sec: float = _DIRECTOR_WAIT_TIMEOUT_SEC
        self._vision_wait_timeout_sec: float = max(0.0, float(vision_wait_timeout_sec))
        self._director_window_start_id: dict[str, int] = {}
        self._pending_group_idle_reset: dict[str, str] = {}
        self._recalled_platform_ids: dict[tuple[str, str], float] = {}
        self._recalled_db_ids: dict[int, float] = {}
        self._recall_guard_ttl_sec: float = 180.0
        self._nightly_reset_lock = asyncio.Lock()
        self._nightly_kb_lock = asyncio.Lock()
        self._nightly_reset_task: asyncio.Task[None] | None = None
        self._nightly_config_changed = asyncio.Event()
        self._goodnight_lock = asyncio.Lock()
        self._goodnight_sent_groups: dict[str, set[str]] = {}
        self._base_tools: tuple[ToolSpec, ...] = _merge_tools(tools, ())
        self._tools: tuple[ToolSpec, ...] = self._base_tools
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._wall_clock_fn = wall_clock_fn
        self._rand_fn = rand_fn
        self._gate_shadow_backoff_only = bool(gate_shadow_backoff_only)
        self._model_call_max_rows: int | None = (
            int(model_call_max_rows) if model_call_max_rows is not None else None
        )
        self._disable_background_schedulers = bool(disable_background_schedulers)
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._robot_probe_inflight: set[tuple[str, str]] = set()
        self._robot_probe_persisted: set[str] = set()
        self._group_member_roles: dict[tuple[str, str], str] = {}

        self._message_store: MessageStore | None = None
        self._session_store: SessionStore | None = None
        self._usage_store: UsageStore | None = None
        self._prompt_loader: PromptLoader | None = None
        self._trace_logger: TraceLogger | None = None
        self._trace_payload_store: TracePayloadStore | None = None
        self._model_call_store: ModelCallStore | None = None
        self._registered_model_call_observer: Any = None
        self._registered_model_call_observer_token: int | None = None
        self._gate: EntryGate | None = None
        self._started_at: float | None = None
        self._owner_turn_lock = asyncio.Lock()
        self._owner_identity_cache = OwnerIdentityCache(clock_fn=self._clock_fn)
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._owns_owner_channel = owner_channel is None
        self._owner_channel: OwnerChannel = (
            owner_channel
            if owner_channel is not None
            else OwnerChannel(
                config=self._config,
                wall_clock_fn=self._wall_clock_fn,
            )
        )
        if self._adapter is not None and not any(
            t.name == "qq" for t in self._owner_channel.list_transports()
        ):
            self._owner_channel.register_transport(
                QQOwnerTransport(adapter=self._adapter, config=self._config),
                primary=(
                    self._owns_owner_channel
                    or self._owner_channel.get_primary_transport() is None
                ),
            )
        self._owner_channel.set_agent_turn_handler(self._run_owner_notify_turn)
        self._owner_channel.set_inbound_dispatcher(self._dispatch_owner_inbound)

        self._started = False
        self._closed = False
        self._shutdown_requested = False
        self._shutdown_event = asyncio.Event()

    @property
    def config(self) -> AppConfig:
        """Return the active :class:`AppConfig`."""
        return self._config

    @property
    def db(self) -> Database | None:
        """Return the active :class:`Database`, if initialized."""
        return self._db

    @property
    def message_store(self) -> MessageStore | None:
        """Return the active :class:`MessageStore`, if initialized."""
        return self._message_store

    @property
    def session_store(self) -> SessionStore | None:
        """Return the active :class:`SessionStore`, if initialized."""
        return self._session_store

    @property
    def usage_store(self) -> UsageStore | None:
        """Return the active :class:`UsageStore`, if initialized."""
        return self._usage_store

    async def _resolve_persona_id_for_session_key(self, session_key: str) -> str:
        """Best-effort resolve ``persona_id`` from an active ``session_key``."""
        skey = (session_key or "").strip()
        if not skey:
            return ""
        default_pid = (self._config.session.default_persona_id or "").strip()
        try:
            if skey.startswith("group:"):
                gid = skey[len("group:") :].strip()
                if gid and self._persona_store is not None:
                    eff = await self._persona_store.resolve_effective_persona(
                        group_id=gid,
                        user_id="",
                        default_persona_id=default_pid,
                    )
                    return (eff.persona_id or "").strip()
                return default_pid
            if skey.startswith("private:"):
                uid = skey[len("private:") :].strip()
                if uid and self._persona_store is not None:
                    eff = await self._persona_store.resolve_effective_persona(
                        group_id=None,
                        user_id=uid,
                        default_persona_id=default_pid,
                    )
                    return (eff.persona_id or "").strip()
                return default_pid
            if skey.startswith(("diary:", "diary-sub:", "diary-sup:", "signature:")):
                return default_pid
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug(
                "Failed to resolve persona_id for usage session_key=%r.",
                skey,
                exc_info=True,
            )
        return ""

    async def _record_usage_with_context(self, rec: UsageRecord) -> None:
        """Persist ``rec`` after enriching ``session_key`` and ``persona_id``."""
        if self._usage_store is None:
            return
        raw_skey = (rec.session_key or "").strip()
        resolved_skey = (
            normalize_usage_session_key(raw_skey)
            if raw_skey
            else normalize_usage_session_key(get_current_session_key())
        )
        if resolved_skey != rec.session_key:
            rec = replace(rec, session_key=resolved_skey)

        if (rec.persona_id or "").strip():
            await self._usage_store.record_safe(rec)
            return
        if is_global_usage_scene(rec.scene):
            await self._usage_store.record_safe(rec)
            return
        pid = (get_current_persona_id() or "").strip()
        if not pid:
            skey = (get_current_session_key() or "").strip()
            if skey:
                pid = await self._resolve_persona_id_for_session_key(skey)
        if pid:
            rec = replace(rec, persona_id=pid)
        await self._usage_store.record_safe(rec)

    @property
    def started_at(self) -> float | None:
        """Return the wall-clock timestamp when the bot finished starting."""
        return self._started_at

    def get_uptime_seconds(self) -> float | None:
        """Return elapsed seconds since :meth:`start` completed, or ``None``."""
        if self._started_at is None:
            return None
        return max(0.0, float(self._wall_clock_fn()) - self._started_at)

    @property
    def prompt_loader(self) -> PromptLoader | None:
        """Return the active :class:`PromptLoader`, if initialized."""
        return self._prompt_loader

    @property
    def persona_store(self) -> PersonaStore | None:
        """Return the active :class:`PersonaStore`, if initialized."""
        return self._persona_store

    @property
    def trace_logger(self) -> TraceLogger | None:
        """Return the active :class:`TraceLogger`, if initialized."""
        return self._trace_logger

    @property
    def trace_payload_store(self) -> TracePayloadStore | None:
        """Return the active :class:`TracePayloadStore`, if initialized."""
        return self._trace_payload_store

    def _bot_identity_names(self) -> tuple[str, ...]:
        """Return deduplicated configured bot name and aliases (stripped)."""
        seen: set[str] = set()
        out: list[str] = []
        for raw in (self._config.napcat.bot_name, *self._config.napcat.bot_aliases):
            s = str(raw or "").strip()
            if not s:
                continue
            cf = s.casefold()
            if cf not in seen:
                seen.add(cf)
                out.append(s)
        return tuple(out)

    def _render_identity_text(self, text: str) -> str:
        """Substitute ``{bot_name}`` and ``{bot_aliases}`` safely in ``text``."""
        return render_bot_identity_placeholders(
            text,
            bot_name=self._config.napcat.bot_name,
            bot_aliases=self._config.napcat.bot_aliases,
        )

    @property
    def model_call_store(self) -> ModelCallStore | None:
        """Return the active :class:`ModelCallStore`, if initialized."""
        return self._model_call_store

    @property
    def captioner(self) -> ImageCaptioner | None:
        """Return the active :class:`ImageCaptioner`, if enabled or injected."""
        return self._captioner

    @property
    def character_kb(self) -> CharacterKB | None:
        """Return the active :class:`CharacterKB`, if initialized."""
        return self._character_kb

    @property
    def wd_tagger(self) -> WdTaggerEngine | None:
        """Return the active :class:`WdTaggerEngine`, if initialized."""
        return self._wd_tagger

    @property
    def character_detective(self) -> CharacterDetective | None:
        """Return the active :class:`CharacterDetective`, if initialized."""
        return self._character_detective

    @property
    def image_inspector(self) -> ImageInspector | None:
        """Return the active :class:`ImageInspector`, if initialized."""
        return self._image_inspector

    @property
    def jev_client(self) -> JevClient | None:
        """Return the active :class:`JevClient`, if initialized."""
        return self._jev_client

    @property
    def llm_client(self) -> LLMClient | None:
        """Return the active :class:`LLMClient`, if initialized."""
        return self._llm_client

    @property
    def llm_pool(self) -> LLMClientPool | None:
        """Return the active :class:`LLMClientPool`, if initialized."""
        return self._llm_pool

    def _resolve_speaker_llm(self, session_key: str | None) -> tuple[str, LLMClient]:
        """Resolve the main Speaker :class:`LLMClient` for ``session_key``.

        Falls back directly to ``self._llm_client`` when resolved to the
        built-in ``"default"`` preset so unit tests injecting or replacing a
        mock client without preset overrides remain 100% compatible.
        """
        assert self._llm_client is not None
        preset_id, _ = self._config.llm.resolve_effective_preset(session_key)
        if preset_id == "default":
            return ("default", self._llm_client)
        if self._llm_pool is None:
            self._llm_pool = LLMClientPool(
                self._config.llm,
                base_client=self._llm_client,
                usage_callback=getattr(self._llm_client, "_usage_callback", None),
            )
        return self._llm_pool.resolve(session_key)

    @property
    def gate(self) -> EntryGate | None:
        """Return the active :class:`EntryGate`, if initialized."""
        return self._gate

    @property
    def adapter(self) -> NapCatAdapter | None:
        """Return the active :class:`NapCatAdapter`, if initialized."""
        return self._adapter

    @property
    def napcat_webui(self) -> NapCatWebUIClient | None:
        """Return the active :class:`NapCatWebUIClient`, if initialized."""
        return self._napcat_webui

    @property
    def owner_channel(self) -> OwnerChannel:
        """Return the unified :class:`OwnerChannel` orchestrator."""
        return self._owner_channel

    @property
    def web_search(self) -> WebSearchToolkit | None:
        """Return the active :class:`WebSearchToolkit`, if enabled or injected."""
        return self._web_search

    @property
    def embedding_client(self) -> EmbeddingClient | None:
        """Return the active :class:`EmbeddingClient`, if initialized."""
        return self._embedding_client

    @property
    def memory_store(self) -> MemoryStore | None:
        """Return the active :class:`MemoryStore`, if initialized."""
        return self._memory_store

    @property
    def kb_store(self) -> KnowledgeBase | None:
        """Return the active :class:`KnowledgeBase`, if initialized."""
        return self._kb

    @property
    def reply_ref_store(self) -> ReplyRefStore | None:
        """Return the active :class:`ReplyRefStore`, if initialized."""
        return self._reply_ref_store

    @property
    def sticker_store(self) -> StickerStore | None:
        """Return the active :class:`StickerStore`, if initialized."""
        return self._sticker_store

    @property
    def sticker_collector(self) -> StickerCollector | None:
        """Return the active :class:`StickerCollector`, if initialized."""
        return self._sticker_collector

    async def _get_active_persona_style_hint(
        self, group_id: str | None, user_id: str
    ) -> str:
        """Return a short persona name/style summary for sticker collect evaluation."""
        if self._persona_store is None:
            return ""
        try:
            eff = await self._persona_store.resolve_effective_persona(
                group_id=group_id,
                user_id=user_id,
                default_persona_id=self._config.session.default_persona_id,
            )
            name = (getattr(eff, "name", "") or "").strip()
            desc = (getattr(eff, "description", "") or "").strip()
            prompt = (getattr(eff, "system_prompt", "") or "").strip()
            parts = [p for p in (name, desc) if p]
            if parts:
                return " - ".join(parts)[:240]
            return prompt[:240]
        except Exception:
            return ""

    @property
    def poke_manager(self) -> PokeManager | None:
        """Return the active :class:`PokeManager`, if initialized."""
        return self._poke_manager

    @property
    def proactive_scheduler(self) -> ProactiveChatScheduler | None:
        """Return the active :class:`ProactiveChatScheduler`, if initialized."""
        return self._proactive_scheduler

    @property
    def diary_store(self) -> DiaryStore | None:
        """Return the active :class:`DiaryStore`, if initialized."""
        return self._diary_store

    @property
    def diary_manager(self) -> DiaryManager | None:
        """Return the active :class:`DiaryManager`, if initialized."""
        return self._diary_manager

    @property
    def signature_manager(self) -> SignatureManager | None:
        """Return the active :class:`SignatureManager`, if initialized."""
        return self._signature_manager

    @property
    def consolidator(self) -> MemoryConsolidator | None:
        """Return the active :class:`MemoryConsolidator`, if enabled or injected."""
        return self._consolidator

    @property
    def profile_synthesizer(self) -> ProfileSynthesisManager | None:
        """Return the active :class:`ProfileSynthesisManager`, if initialized."""
        return self._profile_synthesizer

    @property
    def topic_store(self) -> TopicStore | None:
        """Return the active group :class:`TopicStore`, if initialized."""
        return self._topic_store

    @property
    def director_client(self) -> DirectorClient | None:
        """Return the active :class:`DirectorClient`, if initialized."""
        return self._director_client

    @property
    def tools(self) -> tuple[ToolSpec, ...]:
        """Return the deduplicated tuple of tools registered for the LLM loop."""
        return self._tools

    async def apply_hot_config(self, new_config: AppConfig) -> None:
        """Hot-apply safe runtime configuration fields in place without restart.

        Subsystems (adapter, gate, owner channel, scheduler, diary) share
        references to ``self._config``, so in-place mutation propagates across
        the entire pipeline immediately.
        """
        old_webui_url = self._config.napcat.webui_url.strip().rstrip("/")
        old_webui_token = self._config.napcat.webui_token
        old_webui_timeout = float(self._config.napcat.webui_timeout_sec)
        old_dry_run = bool(self._config.napcat.dry_run)
        old_dry_run_groups = {
            str(g).strip() for g in self._config.napcat.dry_run_groups if str(g).strip()
        }
        old_dry_run_overrides = dict(self._config.napcat.dry_run_overrides)
        old_napcat_snapshot = self._config.napcat.model_copy(deep=True)
        old_nightly_enabled = self._config.sleep.nightly_context_reset_enabled
        old_nightly_time = self._config.sleep.nightly_context_reset_time
        old_sleep_enabled = self._config.sleep.enabled
        old_sleep_start = self._config.sleep.start_time
        old_sleep_end = self._config.sleep.end_time
        old_goodnight_enabled = self._config.sleep.goodnight_enabled
        old_goodnight_lead = self._config.sleep.goodnight_lead_minutes

        for field_name in HOT_RELOAD_NAPCAT_FIELDS:
            val = getattr(new_config.napcat, field_name)
            if isinstance(val, list):
                val = list(val)
            elif isinstance(val, dict):
                val = dict(val)
            setattr(self._config.napcat, field_name, val)
        if self._gate is not None:
            new_dry_run = bool(self._config.napcat.dry_run)
            new_dry_run_groups = {
                str(g).strip()
                for g in self._config.napcat.dry_run_groups
                if str(g).strip()
            }
            new_dry_run_overrides = dict(self._config.napcat.dry_run_overrides)
            if old_dry_run and not new_dry_run:
                still_dry_in_new = {
                    g
                    for g in new_dry_run_groups
                    if new_dry_run_overrides.get(f"group:{g}") is not False
                } | {
                    k.split(":", 1)[1]
                    for k, v in new_dry_run_overrides.items()
                    if k.startswith("group:") and v is True
                }
                already_live_in_old = {
                    k.split(":", 1)[1]
                    for k, v in old_dry_run_overrides.items()
                    if k.startswith("group:") and v is False
                }
                self._gate.clear_group_runtime_state(
                    None, exclude_groups=still_dry_in_new | already_live_in_old
                )
            else:
                candidate_gids = (
                    old_dry_run_groups
                    | {
                        k.split(":", 1)[1]
                        for k in old_dry_run_overrides
                        if k.startswith("group:")
                    }
                    | {
                        k.split(":", 1)[1]
                        for k, v in new_dry_run_overrides.items()
                        if k.startswith("group:") and v is False
                    }
                )
                for gid in candidate_gids:
                    if old_napcat_snapshot.is_dry_run(
                        gid
                    ) and not self._config.napcat.is_dry_run(gid):
                        self._gate.clear_group_runtime_state(gid)
        if self._poke_manager is not None:
            self._poke_manager._bot_name = self._config.napcat.bot_name
        old_access_snapshot = self._config.access.model_copy(deep=True)
        for field_name in HOT_RELOAD_ACCESS_FIELDS:
            val = getattr(new_config.access, field_name)
            if isinstance(val, list):
                val = list(val)
            setattr(self._config.access, field_name, val)

        newly_disabled_groups: set[str] = set()
        candidate_access_gids: set[str] = (
            {
                str(g).strip()
                for g in self._config.access.group_blacklist
                if str(g).strip()
            }
            | {
                str(g).strip()
                for g in old_access_snapshot.group_whitelist
                if str(g).strip()
            }
            | set(self._director_queues.keys())
            | set(self._director_states.keys())
            | set(self._director_workers.keys())
            | set(self._pending_group_idle_reset.keys())
        )
        for gid in candidate_access_gids:
            if old_access_snapshot.is_group_allowed(
                gid
            ) and not self._config.access.is_group_allowed(gid):
                newly_disabled_groups.add(gid)

        if self._gate is not None:
            if (
                old_access_snapshot.group_mode == "blacklist"
                and self._config.access.group_mode == "whitelist"
            ):
                allowed_wl = {
                    str(g).strip()
                    for g in self._config.access.group_whitelist
                    if str(g).strip()
                }
                self._gate.clear_group_runtime_state(None, exclude_groups=allowed_wl)
            else:
                for gid in newly_disabled_groups:
                    self._gate.clear_group_runtime_state(gid)

        for gid in newly_disabled_groups:
            self._director_queues.pop(gid, None)
            self._cancel_director_wait_timer(gid, clear_held=True)
            self._director_states.pop(gid, None)
            self._pending_group_idle_reset.pop(gid, None)
            worker = self._director_workers.pop(gid, None)
            if worker is not None and not worker.done():
                worker.cancel()

        dry_run_changed = (
            old_dry_run != bool(self._config.napcat.dry_run)
            or old_dry_run_groups
            != {
                str(g).strip()
                for g in self._config.napcat.dry_run_groups
                if str(g).strip()
            }
            or old_dry_run_overrides != dict(self._config.napcat.dry_run_overrides)
        )
        access_changed = old_access_snapshot != self._config.access
        if (
            (dry_run_changed or access_changed)
            and self._adapter is not None
            and hasattr(self._adapter, "mark_mute_sync_due")
        ):
            self._adapter.mark_mute_sync_due()

        self._owner_identity_cache.invalidate()
        if self._diary_manager is not None:
            self._diary_manager.invalidate_owner_identity_cache()
        if self._profile_synthesizer is not None:
            self._profile_synthesizer.invalidate_owner_identity_cache()
        for field_name in HOT_RELOAD_AFFINITY_FIELDS:
            setattr(
                self._config.affinity,
                field_name,
                getattr(new_config.affinity, field_name),
            )
        for field_name in HOT_RELOAD_GATE_FIELDS:
            val = getattr(new_config.gate, field_name)
            if isinstance(val, dict):
                val = dict(val)
            setattr(self._config.gate, field_name, val)
        for field_name in HOT_RELOAD_SESSION_FIELDS:
            setattr(
                self._config.session,
                field_name,
                getattr(new_config.session, field_name),
            )
        for field_name in HOT_RELOAD_JEV_FIELDS:
            setattr(
                self._config.jev,
                field_name,
                getattr(new_config.jev, field_name),
            )
        for field_name in HOT_RELOAD_SLEEP_FIELDS:
            setattr(
                self._config.sleep,
                field_name,
                getattr(new_config.sleep, field_name),
            )
        for field_name in HOT_RELOAD_DIRECTOR_FIELDS:
            setattr(
                self._config.director,
                field_name,
                getattr(new_config.director, field_name),
            )
        for field_name in HOT_RELOAD_STICKERS_FIELDS:
            setattr(
                self._config.stickers,
                field_name,
                getattr(new_config.stickers, field_name),
            )
        for field_name in HOT_RELOAD_LLM_FIELDS:
            val = getattr(new_config.llm, field_name)
            if field_name == "presets" and isinstance(val, dict):
                val = {k: v.model_copy(deep=True) for k, v in val.items()}
            elif isinstance(val, dict):
                val = dict(val)
            setattr(self._config.llm, field_name, val)
        if self._llm_pool is not None:
            await self._llm_pool.update_config(self._config.llm)
        if self._llm_client is not None and hasattr(
            self._llm_client, "reset_anthropic_compat_caches"
        ):
            self._llm_client.reset_anthropic_compat_caches()

        if (
            self._config.sleep.nightly_context_reset_enabled != old_nightly_enabled
            or self._config.sleep.nightly_context_reset_time != old_nightly_time
            or self._config.sleep.enabled != old_sleep_enabled
            or self._config.sleep.start_time != old_sleep_start
            or self._config.sleep.end_time != old_sleep_end
            or self._config.sleep.goodnight_enabled != old_goodnight_enabled
            or self._config.sleep.goodnight_lead_minutes != old_goodnight_lead
        ):
            self._nightly_config_changed.set()

        new_webui_url = self._config.napcat.webui_url.strip().rstrip("/")
        new_webui_token = self._config.napcat.webui_token
        new_webui_timeout = float(self._config.napcat.webui_timeout_sec)
        auth_changed = (
            new_webui_url != old_webui_url or new_webui_token != old_webui_token
        )
        client_changed = auth_changed or new_webui_timeout != old_webui_timeout

        if self._napcat_webui is not None and (
            client_changed
            or self._napcat_webui.config_signature
            != (new_webui_url, new_webui_token, new_webui_timeout)
        ):
            await self._napcat_webui.update_config(self._config.napcat)
        if auth_changed and self._adapter is not None:
            reset_fn = getattr(self._adapter, "reset_outage_reconnect_flag", None)
            if callable(reset_fn):
                reset_fn()
            elif hasattr(self._adapter, "_quick_login_attempted_in_outage"):
                self._adapter._quick_login_attempted_in_outage = False
        logger.info(
            "Hot-reloaded runtime config (dry_run=%s, dry_run_groups=%d, "
            "dry_run_overrides=%d, owner_qq=%s, napcat_webui_changed=%s)",
            self._config.napcat.dry_run,
            len(self._config.napcat.dry_run_groups),
            len(self._config.napcat.dry_run_overrides),
            bool(self._config.access.owner_qq.strip()),
            client_changed,
        )

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def start(self) -> None:
        """Initialize all subsystems and wire callbacks cleanly.

        If initialization fails partway through, all already-opened resources
        are closed before re-raising.
        """
        if self._started:
            return
        if self._closed:
            raise RuntimeError("SpectraBot has already been closed.")

        try:
            if self._db is None:
                self._db = Database(self._config.db.path)
            await self._db.connect()

            self._usage_store = UsageStore(self._db)
            await self._usage_store.init()
            usage_cb = self._record_usage_with_context

            self._message_store = MessageStore(self._db)
            await self._message_store.init()

            self._session_store = SessionStore(
                self._db,
                self._message_store,
                self._config.session,
            )
            await self._session_store.init()

            if self._topic_store is None:
                self._topic_store = TopicStore(self._db)
            await self._topic_store.init()

            if self._web_search is None and self._config.web_search.enabled:
                self._web_search = WebSearchToolkit(
                    self._config.web_search,
                    db=self._db,
                    wall_clock_fn=self._wall_clock_fn,
                )
            if self._web_search is not None and hasattr(self._web_search, "init"):
                await self._web_search.init()

            if self._character_kb is None:
                self._character_kb = CharacterKB(self._db)
            await self._character_kb.init()

            if self._wd_tagger is None:
                self._wd_tagger = WdTaggerEngine(
                    self._config.vision,
                    clock_fn=self._clock_fn,
                )

            if self._character_detective is None:
                self._character_detective = CharacterDetective(
                    self._config.vision,
                    self._character_kb,
                    web_search=self._web_search,
                    usage_callback=usage_cb,
                    wall_clock_fn=self._wall_clock_fn,
                )
            elif (
                hasattr(self._character_detective, "set_usage_callback")
                and getattr(self._character_detective, "_usage_callback", None) is None
            ):
                self._character_detective.set_usage_callback(usage_cb)

            if self._image_inspector is None:
                self._image_inspector = ImageInspector(
                    self._config.vision,
                    usage_callback=usage_cb,
                )
            elif (
                hasattr(self._image_inspector, "set_usage_callback")
                and getattr(self._image_inspector, "_usage_callback", None) is None
            ):
                self._image_inspector.set_usage_callback(usage_cb)

            if self._captioner is None and self._config.vision.enabled:
                self._captioner = ImageCaptioner(
                    self._db,
                    self._config.vision,
                    usage_callback=usage_cb,
                    wd_tagger=self._wd_tagger,
                    character_kb=self._character_kb,
                    character_detective=self._character_detective,
                )
            if self._captioner is not None:
                if (
                    hasattr(self._captioner, "set_usage_callback")
                    and getattr(self._captioner, "_usage_callback", None) is None
                ):
                    self._captioner.set_usage_callback(usage_cb)
                await self._captioner.init()

            self._prompt_loader = PromptLoader(self._config.session.prompts_dir)
            if self._persona_store is None:
                self._persona_store = PersonaStore(
                    self._db,
                    prompts_dir=self._config.session.prompts_dir,
                    prompt_loader=self._prompt_loader,
                )
            await self._persona_store.init()
            self._trace_logger = TraceLogger(self._config.trace)
            self._trace_payload_store = TracePayloadStore(
                self._db,
                time_fn=self._wall_clock_fn,
            )
            await self._trace_payload_store.init()
            self._model_call_store = (
                ModelCallStore(self._db.db_path)
                if self._model_call_max_rows is None
                else ModelCallStore(
                    self._db.db_path, max_rows=self._model_call_max_rows
                )
            )
            self._registered_model_call_observer = self._model_call_store.record
            self._registered_model_call_observer_token = (
                register_global_model_call_observer(
                    self._registered_model_call_observer
                )
            )

            if self._jev_client is None:
                self._jev_client = JevClient(
                    self._config.jev,
                    usage_callback=usage_cb,
                )
            elif (
                hasattr(self._jev_client, "set_usage_callback")
                and getattr(self._jev_client, "_usage_callback", None) is None
            ):
                self._jev_client.set_usage_callback(usage_cb)
            if self._llm_client is None:
                self._llm_client = LLMClient(
                    self._config.llm,
                    usage_callback=usage_cb,
                )
            elif (
                hasattr(self._llm_client, "set_usage_callback")
                and getattr(self._llm_client, "_usage_callback", None) is None
            ):
                self._llm_client.set_usage_callback(usage_cb)
            if self._llm_pool is None:
                self._llm_pool = LLMClientPool(
                    self._config.llm,
                    base_client=self._llm_client,
                    usage_callback=usage_cb,
                )
            if self._director_client is None:
                self._director_client = DirectorClient(
                    self._config.director,
                    jev_config=self._config.jev,
                    llm_config=self._config.llm,
                    usage_callback=usage_cb,
                )
            elif (
                hasattr(self._director_client, "set_usage_callback")
                and getattr(self._director_client, "_usage_callback", None) is None
            ):
                self._director_client.set_usage_callback(usage_cb)
            if self._embedding_client is None:
                self._embedding_client = EmbeddingClient(
                    self._config.embedding,
                    usage_callback=usage_cb,
                )
            elif (
                hasattr(self._embedding_client, "set_usage_callback")
                and getattr(self._embedding_client, "_usage_callback", None) is None
            ):
                self._embedding_client.set_usage_callback(usage_cb)
            if self._memory_store is None:
                self._memory_store = MemoryStore(
                    self._db,
                    self._config.memory,
                    embedding_client=self._embedding_client,
                    jev_client=self._jev_client,
                )
            await self._memory_store.init()
            if self._kb is None:
                self._kb = KnowledgeBase(
                    self._db,
                    self._config.kb,
                    embedding_client=self._embedding_client,
                    wall_clock_fn=self._wall_clock_fn,
                )
            await self._kb.init()
            if self._reply_ref_store is None:
                self._reply_ref_store = ReplyRefStore(
                    self._db,
                    embedding_client=self._embedding_client,
                    time_fn=self._wall_clock_fn,
                )
            await self._reply_ref_store.init()
            if (
                not self._disable_background_schedulers
                and self._config.embedding.is_configured
                and hasattr(self._reply_ref_store, "start_backfill_task")
            ):
                self._reply_ref_store.start_backfill_task()
            if self._kb_distiller is None:
                self._kb_distiller = KBWebDistiller(
                    self._kb,
                    self._db,
                    llm_client=self._llm_client,
                    web_search=self._web_search,
                    wall_clock_fn=self._wall_clock_fn,
                )
            self._kb.set_same_referent_checker(self._kb_distiller.check_same_referent)
            if hasattr(self._memory_store, "set_kb_store"):
                self._memory_store.set_kb_store(self._kb)
            if self._web_search is not None and hasattr(
                self._web_search, "set_search_evidence_callback"
            ):
                self._web_search.set_search_evidence_callback(
                    self._kb.record_search_evidence
                )
            if (
                not self._disable_background_schedulers
                and self._config.memory.enabled
                and self._config.embedding.is_configured
                and hasattr(self._memory_store, "start_reembed_task")
            ):
                self._memory_store.start_reembed_task()
            if self._sticker_store is None:
                self._sticker_store = StickerStore(
                    self._db,
                    self._config.stickers,
                    captioner=self._captioner,
                    embedding_client=self._embedding_client,
                    time_fn=self._wall_clock_fn,
                    timezone_getter=lambda: self._config.session.timezone,
                )
            await self._sticker_store.init()
            if self._sticker_collector is None:
                media_cache_dir = getattr(
                    self._captioner, "_media_cache_dir", None
                ) or resolve_media_cache_dir(self._db.db_path)
                self._sticker_collector = StickerCollector(
                    self._sticker_store,
                    db=self._db,
                    config_getter=lambda: self._config.stickers,
                    jev_client_getter=lambda: self._jev_client,
                    media_cache_dir=media_cache_dir,
                    message_store=self._message_store,
                    persona_style_getter=self._get_active_persona_style_hint,
                    time_fn=self._wall_clock_fn,
                )
            if (
                not self._disable_background_schedulers
                and self._config.stickers.enabled
                and self._config.embedding.is_configured
                and hasattr(self._sticker_store, "start_reembed_task")
            ):
                self._sticker_store.start_reembed_task()
            if (
                self._consolidator is None
                and self._on_episode_closed is None
                and self._config.memory.enabled
                and self._config.memory.consolidation_enabled
            ):
                self._consolidator = MemoryConsolidator(
                    config=self._config,
                    message_store=self._message_store,
                    session_store=self._session_store,
                    memory_store=self._memory_store,
                    llm_client=self._llm_client,
                    kb=self._kb,
                    clock_fn=self._clock_fn,
                    time_fn=self._wall_clock_fn,
                )
            if (
                self._profile_synthesizer is None
                and self._config.memory.enabled
                and self._config.memory.profile_synthesis_enabled
                and self._memory_store is not None
                and self._message_store is not None
                and self._llm_client is not None
            ):
                self._profile_synthesizer = ProfileSynthesisManager(
                    config=self._config,
                    message_store=self._message_store,
                    memory_store=self._memory_store,
                    llm_client=self._llm_client,
                    time_fn=self._wall_clock_fn,
                    sleep_fn=asyncio.sleep,
                )
                if not self._disable_background_schedulers:
                    self._profile_synthesizer.start()
            self._tools = _merge_tools(
                self._base_tools,
                self._web_search.build_tools() if self._web_search is not None else (),
            )

            self._gate = EntryGate(
                self._config,
                self._message_store,
                jev_client=self._jev_client,
                on_trigger=self._handle_trigger,
                on_decision=self._handle_decision,
                prepare_batch=self._prepare_private_batch,
                is_group_muted=self._is_group_muted,
                affinity_resolver=self._resolve_user_affinity,
                clock_fn=self._clock_fn,
                sleep_fn=self._sleep_fn,
                rand_fn=self._rand_fn,
                shadow_backoff_only=self._gate_shadow_backoff_only,
            )
            try:
                wall_now = float(self._wall_clock_fn())
                since_ts = int(wall_now - 3600.0)
                recent_assistant_ts = (
                    await self._message_store.get_recent_assistant_timestamps_by_group(
                        since_ts
                    )
                )
                recent_proactive_ts = (
                    await self._message_store.get_recent_proactive_timestamps_by_group(
                        since_ts
                    )
                )
                self._gate.hydrate_hourly_reply_timestamps(
                    recent_proactive_ts,
                    reply_timestamps=recent_assistant_ts,
                    wall_now=wall_now,
                )
            except Exception:
                logger.warning(
                    "Failed to hydrate gate hourly reply timestamps on startup.",
                    exc_info=True,
                )

            if self._poke_manager is None:
                self._poke_manager = PokeManager(
                    self._config.poke,
                    bot_name=self._config.napcat.bot_name,
                    affinity_config=self._config.affinity,
                    affinity_resolver=self._resolve_user_affinity,
                    is_owner_fn=self._config.access.is_owner,
                    is_sleep_blocked=self._is_sleep_blocked,
                    clock_fn=self._clock_fn,
                    rand_fn=self._rand_fn,
                )

            if self._napcat_webui is None:
                self._napcat_webui = NapCatWebUIClient(self._config.napcat)

            if self._adapter is None:
                self._adapter = NapCatAdapter(
                    self._config,
                    self._message_store,
                    captioner=self._captioner,
                    on_message=self._handle_inbound_message,
                    on_poke=self._handle_poke,
                    on_group_recall=self._handle_group_recall,
                    on_self_connected=self._handle_self_connected,
                    recent_works_provider=self._get_recent_works_for_group,
                    sleep_fn=self._sleep_fn,
                    wall_clock_fn=self._wall_clock_fn,
                    defer_vision=True,
                )
            elif isinstance(self._adapter, NapCatAdapter):
                if self._adapter._on_message is None:
                    self._adapter._on_message = self._handle_inbound_message
                if self._adapter._on_poke is None:
                    self._adapter._on_poke = self._handle_poke
                if self._adapter._on_group_recall is None:
                    self._adapter._on_group_recall = self._handle_group_recall
                if self._adapter._on_self_connected is None:
                    self._adapter._on_self_connected = self._handle_self_connected
            if isinstance(self._adapter, NapCatAdapter):
                await self._adapter.init_mute_store()
                if not self._disable_background_schedulers:
                    self._adapter.start_watchdog(self._napcat_webui)
            if self._profile_synthesizer is not None:
                self._profile_synthesizer.set_adapter(self._adapter)

            episode_enqueue = (
                self._on_episode_closed
                if self._on_episode_closed is not None
                else (
                    self._consolidator.enqueue
                    if self._consolidator is not None
                    else None
                )
            )
            self._owner_channel.configure(
                config=self._config,
                message_store=self._message_store,
                session_store=self._session_store,
                trace_logger=self._trace_logger,
                trace_payload_store=self._trace_payload_store,
                consolidator_enqueue=episode_enqueue,
            )
            has_qq = any(t.name == "qq" for t in self._owner_channel.list_transports())
            if self._owns_owner_channel or not has_qq:
                self._owner_channel.register_transport(
                    QQOwnerTransport(adapter=self._adapter, config=self._config),
                    primary=(
                        self._owns_owner_channel
                        or self._owner_channel.get_primary_transport() is None
                    ),
                )
            self._owner_channel.set_agent_turn_handler(self._run_owner_notify_turn)
            self._owner_channel.set_inbound_dispatcher(self._dispatch_owner_inbound)

            if self._diary_store is None:
                self._diary_store = DiaryStore(
                    self._db,
                    self._config,
                    wall_clock_fn=self._wall_clock_fn,
                )
            await self._diary_store.init()

            if self._proactive_scheduler is None:
                self._proactive_scheduler = ProactiveChatScheduler(
                    self._db,
                    self._config,
                    message_store=self._message_store,
                    session_store=self._session_store,
                    persona_store=self._persona_store,
                    llm_client=self._llm_client,
                    llm_client_resolver=self._resolve_speaker_llm,
                    adapter=self._adapter,
                    owner_channel=self._owner_channel,
                    memory_store=self._memory_store,
                    sticker_store=self._sticker_store,
                    jev_client=self._jev_client,
                    poke_manager=self._poke_manager,
                    diary_store=self._diary_store,
                    trace_logger=self._trace_logger,
                    trace_payload_store=self._trace_payload_store,
                    affinity_resolver=self._resolve_user_affinity,
                    session_lock_getter=self.get_session_lock,
                    consolidator_enqueue=episode_enqueue,
                    tools=self._tools,
                    sleep_fn=self._sleep_fn,
                    wall_clock_fn=self._wall_clock_fn,
                    rand_fn=self._rand_fn,
                )
            await self._proactive_scheduler.init()
            if (
                self._config.proactive.enabled
                and not self._disable_background_schedulers
            ):
                self._proactive_scheduler.start()

            if self._signature_manager is None:
                self._signature_manager = SignatureManager(
                    self._db,
                    self._config,
                    persona_store=self._persona_store,
                    llm_client=self._llm_client,
                    diary_store=self._diary_store,
                    adapter=self._adapter,
                    wall_clock_fn=self._wall_clock_fn,
                )
            await self._signature_manager.init()

            if self._diary_manager is None:
                self._diary_manager = DiaryManager(
                    self._db,
                    self._config,
                    diary_store=self._diary_store,
                    message_store=self._message_store,
                    persona_store=self._persona_store,
                    llm_client=self._llm_client,
                    memory_store=self._memory_store,
                    jev_client=self._jev_client,
                    adapter=self._adapter,
                    owner_channel=self._owner_channel,
                    on_daily_diary_created=self._handle_daily_diary_created,
                    sleep_fn=asyncio.sleep,
                    wall_clock_fn=self._wall_clock_fn,
                )
            if self._config.diary.enabled and not self._disable_background_schedulers:
                self._diary_manager.start()

            if self._session_store is not None:
                cur_sleep_date = self._config.sleep.goodnight_sleep_date(
                    self._now_local_dt(),
                    require_enabled=False,
                )
                if cur_sleep_date is not None:
                    sent = await self._session_store.list_goodnight_groups(
                        cur_sleep_date
                    )
                    if sent:
                        self._goodnight_sent_groups = {cur_sleep_date: sent}

            self._nightly_config_changed.clear()
            if not self._disable_background_schedulers:
                self._nightly_reset_task = asyncio.create_task(
                    self._nightly_reset_loop(),
                    name="spectra-nightly-group-reset",
                )

            if (
                not self._disable_background_schedulers
                and self._consolidator is not None
                and self._topic_store is not None
                and self._config.memory.enabled
                and self._config.memory.consolidation_enabled
            ):
                backfill_task = asyncio.create_task(
                    self._run_startup_topic_backfill(),
                    name="spectra-startup-topic-backfill",
                )
                self._bg_tasks.add(backfill_task)
                backfill_task.add_done_callback(self._bg_tasks.discard)

            self._started = True
            self._started_at = float(self._wall_clock_fn())
        except BaseException:
            await self.close()
            raise

    async def _run_startup_topic_backfill(self) -> None:
        """Backfill recent archived unconsolidated topics without blocking start()."""
        if self._consolidator is None or self._topic_store is None:
            return
        try:
            await self._consolidator.backfill_unconsolidated_topics(
                self._topic_store,
                max_age_days=7,
                limit=20,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Failed to backfill unconsolidated archived topics on startup.",
                exc_info=True,
            )

    async def _handle_daily_diary_created(self, daily: DailyDiaryRecord) -> None:
        """Sync QQ signature from a new daily diary then notify any external hook."""
        if self._signature_manager is not None:
            try:
                await self._signature_manager.update_from_diary(daily)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Failed to sync signature after daily diary (%s).",
                    daily.diary_date,
                )
        if self._on_daily_diary_created is not None:
            await self._on_daily_diary_created(daily)

    async def _get_recent_works_for_group(self, group_id: str | None) -> list[str]:
        """Return active topic titles for ``group_id`` as character-recall context."""
        if not group_id or self._topic_store is None:
            return []
        try:
            topics = await self._topic_store.list_active_topics(f"group:{group_id}")
        except Exception:
            return []
        return [t.title.strip() for t in topics if t.title and t.title.strip()]

    def _now_local_dt(self, now_ts: float | None = None) -> datetime:
        ts = self._wall_clock_fn() if now_ts is None else now_ts
        return datetime.fromtimestamp(ts, tz=ZoneInfo(self._config.session.timezone))

    def _last_completed_sleep_end_ts(self, now_ts: int | float) -> int | None:
        return last_completed_sleep_end_ts(
            self._config.sleep,
            now_ts,
            ZoneInfo(self._config.session.timezone),
        )

    def _mark_goodnight_sent_in_memory(self, sleep_date: str, group_id: str) -> None:
        gid = str(group_id)
        if sleep_date not in self._goodnight_sent_groups:
            self._goodnight_sent_groups = {sleep_date: {gid}}
        else:
            self._goodnight_sent_groups[sleep_date].add(gid)

    def _is_sleep_blocked(self, group_id: str | None, user_id: str) -> bool:
        now_dt = self._now_local_dt()
        chat_type = "group" if group_id is not None else "private"
        is_owner = self._config.access.is_owner(user_id)
        if self._config.sleep.should_sleep_block(
            chat_type,
            is_owner,
            now=now_dt,
        ):
            return True
        if group_id is not None and self._config.sleep.enabled:
            sleep_date = self._config.sleep.goodnight_sleep_date(
                now_dt,
                require_enabled=False,
            )
            if sleep_date is not None and str(
                group_id
            ) in self._goodnight_sent_groups.get(sleep_date, ()):
                return True
        return False

    async def _record_sleep_trace(self, msg: InboundMessage) -> None:
        """Write a lightweight filtered_sleep trace without calling any model."""
        if self._trace_logger is None and self._trace_payload_store is None:
            return
        session_key = (
            f"group:{msg.group_id}"
            if msg.group_id is not None
            else f"private:{msg.user_id}"
        )
        capture = bool(
            self._config.trace.capture_payloads
            and self._trace_payload_store is not None
        )
        dry_run = self._is_dry_run(
            msg.group_id,
            user_id=None if msg.group_id is not None else msg.user_id,
        )
        tid = new_trace_id()
        self._attach_batch_vision_calls((msg,), tid, session_key)
        entry = TraceEntry(
            timestamp=datetime.fromtimestamp(
                int(msg.timestamp), tz=ZoneInfo("UTC")
            ).isoformat(timespec="milliseconds"),
            session_key=session_key,
            group_id=msg.group_id,
            user_id=msg.user_id,
            batch_size=1,
            batch_db_ids=[msg.db_id],
            batch_mentioned=msg.is_mentioned_bot,
            should_reply=False,
            shadow=False,
            reason="filtered_sleep",
            effort="default",
            decision_latency_ms=0.0,
            reply_sent=False,
            total_latency_ms=0.0,
            dry_run=dry_run,
            trace_id=tid,
            has_payload=capture,
            source="sleep",
            skip_reason="filtered_sleep",
        )
        if self._trace_logger is not None:
            await self._trace_logger.write(entry)
        if capture and self._trace_payload_store is not None:
            payload = {
                "gate": {
                    "batch_db_ids": [msg.db_id],
                    "reason": "filtered_sleep",
                    "skip_reason": "filtered_sleep",
                    "source": "sleep",
                    "sleep_window": (
                        f"{self._config.sleep.start_time}-{self._config.sleep.end_time}"
                    ),
                }
            }
            try:
                await self._trace_payload_store.save_payload(
                    entry,
                    payload,
                    max_entries=self._config.trace.payload_max_entries,
                    created_at=int(msg.timestamp),
                )
            except Exception:
                logger.warning("Failed to save sleep trace payload.", exc_info=True)

    @staticmethod
    def _is_synthetic_poke(msg: InboundMessage) -> bool:
        return (
            not str(msg.message_id or "").strip()
            and msg.content == POKE_INBOUND_ACTION_TEXT
        )

    def _record_inbound_sender_role(self, msg: InboundMessage) -> None:
        """Update in-memory ``(group_id, user_id) -> role`` cache."""
        if self._is_synthetic_poke(msg):
            return
        gid = str(msg.group_id or "").strip()
        uid = str(msg.user_id or "").strip()
        if not gid or not uid:
            return
        role = str(getattr(msg, "sender_role", "") or "").strip().lower()
        key = (gid, uid)
        if role in ("owner", "admin"):
            self._group_member_roles[key] = role
        else:
            self._group_member_roles.pop(key, None)

    def _owner_ids(self) -> frozenset[str]:
        """Return the set of configured owner QQ IDs."""
        owner_qq = self._config.access.owner_qq.strip()
        return frozenset({owner_qq}) if owner_qq else frozenset()

    async def _resolve_owner_identity(self) -> OwnerIdentity:
        """Resolve cached owner display name and aliases for prompt anchoring."""
        return await self._owner_identity_cache.get(
            self._config.access,
            adapter=self._adapter,
            db=self._db,
            excluded_names=self._bot_identity_names(),
        )

    def _load_speaker_system_prompt(self) -> str:
        """Load and identity-render the shared Speaker system base prompt."""
        raw = (
            self._prompt_loader.load_speaker_system_prompt()
            if self._prompt_loader is not None
            else DEFAULT_SPEAKER_SYSTEM_PROMPT
        )
        return self._render_identity_text(raw).strip()

    def _resolve_target_identity_role(
        self,
        *,
        group_id: str | None,
        target_user_id: str | None,
        batch: Sequence[InboundMessage] = (),
    ) -> str:
        """Resolve platform identity: owner > group_owner > group_admin > ''."""
        uid = str(target_user_id or "").strip()
        if not uid:
            return ""
        if self._config.access.is_owner(uid):
            return "owner"
        gid = str(group_id or "").strip()
        if not gid:
            return ""
        for msg in reversed(batch):
            if self._is_synthetic_poke(msg):
                continue
            if (
                str(msg.group_id or "").strip() == gid
                and str(msg.user_id or "").strip() == uid
            ):
                role = str(getattr(msg, "sender_role", "") or "").strip().lower()
                if role == "owner":
                    return "group_owner"
                if role == "admin":
                    return "group_admin"
                return ""
        cached_role = self._group_member_roles.get((gid, uid), "")
        if cached_role == "owner":
            return "group_owner"
        if cached_role == "admin":
            return "group_admin"
        return ""

    async def _handle_inbound_message(self, msg: InboundMessage) -> None:
        """Record private user activity for proactive scheduling then submit to gate."""
        if msg.group_id is not None:
            self._record_inbound_sender_role(msg)
        if self._is_sleep_blocked(msg.group_id, msg.user_id):
            logger.debug(
                "Sleep window blocked inbound message (group=%s, user=%s, db_id=%d)",
                msg.group_id,
                msg.user_id,
                msg.db_id,
            )
            await self._record_sleep_trace(msg)
            return
        if msg.group_id is None and self._proactive_scheduler is not None:
            await self._proactive_scheduler.record_user_activity(
                msg.user_id,
                now_ts=int(msg.timestamp),
            )
        if msg.group_id is not None:
            self._schedule_member_robot_probe(
                msg.group_id,
                msg.user_id,
                self_id=msg.self_id,
            )
            if self._gate is not None and msg.is_mentioned_bot:
                sender_uid = str(msg.user_id or "").strip()
                sender_is_bot = False
                if sender_uid and self._memory_store is not None:
                    sender_is_bot = (
                        await self._memory_store.get_user_bot_flags([sender_uid])
                    ).get(sender_uid, False)
                if not sender_is_bot:
                    self._gate.record_group_engagement(msg.group_id)
            await self._submit_director_group_message(msg)
            return
        if self._gate is not None:
            await self._gate.submit(msg)

    def _schedule_member_robot_probe(
        self,
        group_id: str,
        user_id: str,
        *,
        self_id: str | None = None,
    ) -> None:
        """Fire-and-forget L0 ``is_robot`` probe for a group speaker (non-blocking)."""
        if self._adapter is None or self._memory_store is None:
            return
        gid = str(group_id or "").strip()
        uid = str(user_id or "").strip()
        sid = str(self_id or "").strip()
        if not gid or not uid or uid == sid or self._config.access.is_owner(uid):
            return
        probe_fn = getattr(self._adapter, "probe_member_is_robot", None)
        if not callable(probe_fn):
            return
        cached_fn = getattr(self._adapter, "get_cached_member_is_robot", None)
        if callable(cached_fn):
            hit, cached_val = cached_fn(gid, uid)
            if hit and (cached_val is not True or uid in self._robot_probe_persisted):
                return
        key = (gid, uid)
        if key in self._robot_probe_inflight:
            return
        self._robot_probe_inflight.add(key)

        async def _probe() -> None:
            try:
                is_robot = await probe_fn(gid, uid, self_id=sid or None)
                if is_robot is True and self._memory_store is not None:
                    await self._memory_store.set_user_bot_status(
                        uid,
                        is_bot=True,
                        reason="QQ官方机器人(协议is_robot=true)",
                        respect_lock=True,
                    )
                    self._robot_probe_persisted.add(uid)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug(
                    "Background is_robot probe failed (group=%s, user=%s): %s",
                    gid,
                    uid,
                    exc,
                )
            finally:
                self._robot_probe_inflight.discard(key)

        task = asyncio.create_task(_probe(), name=f"spectra-robot-probe-{gid}-{uid}")
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _dispatch_owner_inbound(self, event: OwnerInboundEvent) -> Any:
        """Route a non-QQ inbound owner event into the standard private chat flow."""
        content = event.content.strip()
        if not content:
            return None
        owner_qq = self._config.access.owner_qq.strip() or event.sender_id.strip()
        if not owner_qq:
            return None
        ts = int(event.timestamp) if event.timestamp > 0 else int(self._wall_clock_fn())
        sender_name = str(event.metadata.get("sender_name") or "").strip() or owner_qq
        platform_msg_id = str(event.metadata.get("message_id") or "").strip() or (
            f"{event.transport}:{ts}"
        )
        db_id = 0
        if self._message_store is not None:
            db_id = await self._message_store.append_message(
                group_id=None,
                user_id=owner_qq,
                sender_name=sender_name,
                role="user",
                content=content,
                created_at=ts,
                platform_message_id=platform_msg_id,
                reply_to_message_id=event.reply_to,
            )
        inbound = InboundMessage(
            db_id=db_id,
            message_id=platform_msg_id,
            self_id=str(event.metadata.get("self_id") or "owner_channel"),
            group_id=None,
            user_id=owner_qq,
            sender_name=sender_name,
            content=content,
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=ts,
            reply_to_message_id=event.reply_to,
        )
        await self._handle_inbound_message(inbound)
        return inbound

    def get_session_lock(self, session_key: str) -> asyncio.Lock:
        """Return the shared per-session ``asyncio.Lock`` for ``session_key``."""
        lock = self._session_locks.get(session_key)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_key] = lock
        return lock

    async def _run_owner_notify_turn(
        self,
        event_type: str,
        facts: dict[str, Any] | str,
        kind: OwnerMessageKind,
        metadata: dict[str, Any],
    ) -> OwnerDeliveryResult:
        """Compose and deliver an agent-mediated owner notification in private chat."""
        owner_qq = self._config.access.owner_qq.strip()
        turn_lock = (
            self.get_session_lock(f"private:{owner_qq}")
            if owner_qq
            else self._owner_turn_lock
        )
        async with turn_lock:
            if (
                not owner_qq
                or self._session_store is None
                or self._persona_store is None
                or self._llm_client is None
            ):
                return OwnerDeliveryResult(
                    ok=False,
                    transport="",
                    error="owner notify turn dependencies unavailable",
                    skipped=True,
                )

            started = self._clock_fn()
            now_ts = int(self._wall_clock_fn())
            session_key = f"private:{owner_qq}"
            persona = await self._persona_store.resolve_effective_persona(
                group_id=None,
                user_id=owner_qq,
                default_persona_id=self._config.session.default_persona_id,
            )
            effective_system_prompt = self._render_identity_text(persona.system_prompt)
            speaker_sys_prompt = self._load_speaker_system_prompt()
            if speaker_sys_prompt:
                effective_system_prompt = (
                    f"{effective_system_prompt}\n\n{speaker_sys_prompt}"
                    if effective_system_prompt
                    else speaker_sys_prompt
                )
            if (
                self._config.stickers.enabled
                and self._config.stickers.inject_system_prompt
                and self._sticker_store is not None
                and await self._sticker_store.has_enabled_stickers(
                    group_id=None,
                    user_id=owner_qq,
                )
            ):
                usage_prompt = (
                    self._config.stickers.prompts.usage_system_prompt.strip()
                    or DEFAULT_STICKER_USAGE_PROMPT
                )
                effective_system_prompt = (
                    f"{effective_system_prompt}\n\n{usage_prompt}"
                    if effective_system_prompt
                    else usage_prompt
                )

            owner_identity = await self._resolve_owner_identity()
            if self._config.memory.enabled and self._memory_store is not None:
                session = await self._session_store.get_or_create(
                    session_key, now=now_ts
                )
                if not session.profile_snapshot.strip():
                    rendered_profile = (
                        await self._memory_store.render_private_profile(
                            owner_qq,
                            excluded_aliases=self._bot_identity_names(),
                            is_owner=True,
                            owner_name=owner_identity.display_name,
                            owner_aliases=owner_identity.aliases,
                        )
                    ).strip()
                    if rendered_profile:
                        effective_system_prompt = (
                            f"{effective_system_prompt}\n\n{rendered_profile}"
                            if effective_system_prompt
                            else rendered_profile
                        )

            if (
                self._config.diary.enabled
                and self._config.diary.inject_fuzzy_impression
                and self._diary_store is not None
            ):
                today_dt = datetime.fromtimestamp(
                    now_ts,
                    tz=ZoneInfo(self._config.session.timezone),
                )
                today_date = diary_date_for_dt(
                    today_dt,
                    self._config.diary.settle_hour,
                    self._config.diary.settle_minute,
                )
                impression = await self._diary_store.render_fuzzy_impression(
                    group_id=None,
                    is_owner=True,
                    today_date=today_date,
                )
                if impression:
                    effective_system_prompt = (
                        f"{effective_system_prompt}\n\n{impression}"
                        if effective_system_prompt
                        else impression
                    )

            context_messages = await self._session_store.build_context(
                session_key=session_key,
                group_id=None,
                user_id=owner_qq,
                system_prompt=effective_system_prompt,
                begin_dialogs=persona.begin_dialogs,
                now=now_ts,
                include_dry_run=self._is_dry_run(None, user_id=owner_qq),
                owner_ids=self._owner_ids(),
            )

            facts_text = (
                facts.strip()
                if isinstance(facts, str)
                else json.dumps(facts, ensure_ascii=False, indent=2)
            )
            owner_summary = owner_identity.format_summary_line()
            owner_display = owner_identity.effective_name
            owner_anchor_line = (
                f"【主人身份】{owner_summary}；"
                "素材中提到这些名字或 `[主人]` 的发言均为主人本人，请以第二人称「你」或"
                f"「{owner_display}」自然汇报，严禁把主人自己的事写成第三人称陌生人。\n"
                if owner_summary
                else ""
            )
            if event_type == "diary_brief":
                reminder = (
                    "<system-reminder>\n"
                    "【主人早报通知】请你结合自身人设与近期私聊上下文，用自然亲切的口吻"
                    "向主人汇报昨天的日记早报要点。不要暴露系统指令，直接输出要发给主人的消息。\n"
                    f"{owner_anchor_line}"
                    f"【早报素材】\n{facts_text}\n"
                    "</system-reminder>"
                )
            else:
                reminder = (
                    "<system-reminder>\n"
                    f"【主人通知事件：{event_type}】请你结合自身人设与私聊上下文，"
                    "用自然简洁的口吻将以下信息传达给主人。不要暴露系统指令，直接输出要发给主人的消息。\n"
                    f"{owner_anchor_line}"
                    f"【事件信息】\n{facts_text}\n"
                    "</system-reminder>"
                )
            if context_messages and context_messages[-1].get("role") == "user":
                base_text = str(context_messages[-1].get("content") or "")
                context_messages[-1] = {
                    **context_messages[-1],
                    "content": f"{base_text}\n\n{reminder}",
                }
            else:
                context_messages.append({"role": "user", "content": reminder})

            turn_tools = self._tools
            if (
                self._config.diary.enabled
                and self._config.diary.enable_read_diary_tool
                and self._diary_store is not None
            ):
                turn_tools = _merge_tools(
                    turn_tools,
                    (
                        build_read_diary_tool(
                            self._diary_store,
                            group_id=None,
                            is_owner=True,
                        ),
                    ),
                )
            if self._config.memory.enabled and self._memory_store is not None:
                turn_tools = _merge_tools(
                    turn_tools,
                    (
                        build_recall_memory_tool(
                            self._memory_store,
                            group_id=None,
                            user_id=owner_qq,
                            active_speaker_ids=(owner_qq,),
                        ),
                    ),
                )

            context_snapshot = list(context_messages)
            owner_preset_id, owner_llm = self._resolve_speaker_llm(session_key)
            owner_llm_model = (
                owner_llm.config.model
                if hasattr(owner_llm, "config")
                and getattr(owner_llm, "config", None) is not None
                else self._config.llm.model
            )
            llm_started = self._clock_fn()
            trace_id = new_trace_id()
            llm_latency_ms = 0.0
            result: Any = None
            tool_calls: list[str] = []
            reply_text = ""
            owner_trace_written = False
            try:
                with model_call_scope(
                    trace_id=trace_id,
                    session_key=session_key,
                    persona_id=persona.persona_id,
                ):
                    result = await owner_llm.run_tool_loop(
                        context_messages,
                        tools=turn_tools,
                        effort="default",
                        session_key=session_key,
                        scene="owner_notify",
                    )
                    if getattr(result, "model", ""):
                        owner_llm_model = result.model
                    llm_latency_ms = max(0.0, (self._clock_fn() - llm_started) * 1000.0)
                    tool_calls = _extract_tool_call_names(
                        result.messages,
                        start_index=len(context_messages),
                    )
                    tool_steps = extract_tool_steps(
                        result.messages,
                        start_index=len(context_messages),
                    )

                    raw_reply = normalize_literal_newlines(
                        clean_assistant_text(result.content)
                    )
                    sticker_queries: list[str] = []
                    if self._config.stickers.enabled and raw_reply:
                        reply_text, sticker_queries = extract_sticker_queries(
                            raw_reply,
                            max_queries=self._config.stickers.max_stickers_per_turn,
                        )
                    else:
                        reply_text = raw_reply
                    reply_text = sanitize_outbound_reply_text(reply_text)

                    resolved_stickers: list[StickerRecord] = []
                    outbound_stickers: list[OutboundSticker] = []
                    sticker_load_failed_ids: list[int] = []
                    sticker_debug: list[dict[str, Any]] = []
                    if (
                        sticker_queries
                        and self._config.stickers.enabled
                        and self._sticker_store is not None
                    ):
                        prob_hit = (not reply_text) or (
                            self._rand_fn() < self._config.stickers.send_probability
                        )
                        if prob_hit:
                            recent_rows = (
                                await self._message_store.get_private_messages(
                                    owner_qq,
                                    limit=4,
                                    include_dry_run=self._is_dry_run(
                                        None, user_id=owner_qq
                                    ),
                                )
                                if self._message_store is not None
                                else []
                            )
                            resolved_stickers = (
                                await self._sticker_store.resolve_stickers_for_queries(
                                    sticker_queries,
                                    group_id=None,
                                    user_id=owner_qq,
                                    jev_client=self._jev_client,
                                    reply_text=reply_text,
                                    recent_messages=[
                                        text
                                        for r in recent_rows
                                        if (
                                            text := (
                                                render_assistant_history(
                                                    r.content, r.media
                                                )
                                                if r.role == "assistant"
                                                else r.content.strip()
                                            )
                                        )
                                    ],
                                    debug_out=sticker_debug
                                    if self._config.trace.capture_payloads
                                    else None,
                                )
                            )
                            for rec in resolved_stickers:
                                uri = await asyncio.to_thread(
                                    load_sticker_base64_uri,
                                    rec,
                                    storage_dir=self._config.stickers.storage_dir,
                                )
                                if uri is not None:
                                    outbound_stickers.append(
                                        OutboundSticker(
                                            file_uri=uri,
                                            description=rec.description,
                                            sticker_id=rec.id,
                                        )
                                    )
                                else:
                                    sticker_load_failed_ids.append(rec.id)

                if not reply_text and not outbound_stickers:
                    abort_err = "empty agent reply for owner notify"
                    owner_trace_written = True
                    if (
                        self._trace_logger is not None
                        or self._trace_payload_store is not None
                    ):
                        abort_entry = TraceEntry(
                            timestamp=datetime.fromtimestamp(
                                now_ts, tz=ZoneInfo("UTC")
                            ).isoformat(timespec="milliseconds"),
                            session_key=session_key,
                            group_id=None,
                            user_id=owner_qq,
                            batch_size=0,
                            batch_db_ids=[],
                            batch_mentioned=False,
                            should_reply=True,
                            shadow=False,
                            reason=kind,
                            effort="default",
                            decision_latency_ms=0.0,
                            llm_model=owner_llm_model,
                            steps=result.steps,
                            tool_calls=tool_calls,
                            input_other_tokens=result.usage.input_other,
                            input_cached_tokens=result.usage.input_cached,
                            output_tokens=result.usage.output,
                            reply_chars=0,
                            reply_sent=False,
                            llm_latency_ms=round(llm_latency_ms, 3),
                            total_latency_ms=round(
                                max(0.0, (self._clock_fn() - started) * 1000.0), 3
                            ),
                            error=abort_err,
                            dry_run=self._is_dry_run(None, user_id=owner_qq),
                            trace_id=trace_id,
                            reply_db_id=None,
                            persona_id=persona.persona_id,
                            has_payload=False,
                            source="owner_channel",
                        )
                        if self._trace_logger is not None:
                            try:
                                await self._trace_logger.write(abort_entry)
                            except Exception:
                                logger.warning(
                                    "Failed to write owner_notify abort trace.",
                                    exc_info=True,
                                )
                    return OwnerDeliveryResult(
                        ok=False,
                        transport="",
                        error=abort_err,
                    )

                raw_priority = str(metadata.get("priority") or "normal")
                priority: OwnerPriority = (
                    raw_priority
                    if raw_priority in ("low", "normal", "high")
                    else "normal"
                )  # type: ignore[assignment]
                channel_hint = metadata.get("channel_hint")
                delivery = await self._owner_channel.send_direct(
                    OwnerOutboundMessage(
                        kind=kind,
                        text=reply_text,
                        stickers=tuple(outbound_stickers),
                        priority=priority,
                        channel_hint=str(channel_hint)
                        if isinstance(channel_hint, str) and channel_hint
                        else None,
                        persist_to_history=True,
                        sync_session=True,
                        record_trace=False,
                        metadata=metadata,
                    )
                )
            except Exception as exc:
                if not owner_trace_written and self._trace_logger is not None:
                    owner_trace_written = True
                    err_msg = sanitize_error_body(
                        f"{type(exc).__name__}: {exc}",
                        secrets=collect_config_secrets(self._config, owner_llm),
                        max_len=500,
                    )
                    err_entry = TraceEntry(
                        timestamp=datetime.fromtimestamp(
                            now_ts, tz=ZoneInfo("UTC")
                        ).isoformat(timespec="milliseconds"),
                        session_key=session_key,
                        group_id=None,
                        user_id=owner_qq,
                        batch_size=0,
                        batch_db_ids=[],
                        batch_mentioned=False,
                        should_reply=True,
                        shadow=False,
                        reason=kind,
                        effort="default",
                        decision_latency_ms=0.0,
                        llm_model=owner_llm_model,
                        steps=getattr(result, "steps", 0),
                        tool_calls=tool_calls,
                        input_other_tokens=(
                            result.usage.input_other if result is not None else 0
                        ),
                        input_cached_tokens=(
                            result.usage.input_cached if result is not None else 0
                        ),
                        output_tokens=(
                            result.usage.output if result is not None else 0
                        ),
                        reply_chars=len(reply_text),
                        reply_sent=False,
                        llm_latency_ms=round(llm_latency_ms, 3),
                        total_latency_ms=round(
                            max(0.0, (self._clock_fn() - started) * 1000.0), 3
                        ),
                        error=err_msg,
                        dry_run=self._is_dry_run(None, user_id=owner_qq),
                        trace_id=trace_id,
                        reply_db_id=None,
                        persona_id=persona.persona_id,
                        has_payload=False,
                        source="owner_channel",
                    )
                    try:
                        await self._trace_logger.write(err_entry)
                    except Exception:
                        logger.warning(
                            "Failed to write error trace entry for owner_notify.",
                            exc_info=True,
                        )
                raise
            sent_sticker_ids = list(delivery.sent_sticker_ids) if delivery.ok else []
            failed_sticker_ids = [
                *sticker_load_failed_ids,
                *list(delivery.failed_sticker_ids),
            ]
            if (
                delivery.ok
                and not delivery.dry_run
                and sent_sticker_ids
                and self._sticker_store is not None
            ):
                try:
                    await self._sticker_store.record_used(sent_sticker_ids)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "Failed to record sticker usage after owner_notify delivery.",
                        exc_info=True,
                    )

            if self._trace_logger is not None or self._trace_payload_store is not None:
                capture = bool(
                    self._config.trace.capture_payloads
                    and self._trace_payload_store is not None
                )
                entry = TraceEntry(
                    timestamp=datetime.fromtimestamp(
                        now_ts, tz=ZoneInfo("UTC")
                    ).isoformat(timespec="milliseconds"),
                    session_key=session_key,
                    group_id=None,
                    user_id=owner_qq,
                    batch_size=0,
                    batch_db_ids=[],
                    batch_mentioned=False,
                    should_reply=True,
                    shadow=False,
                    reason=kind,
                    effort="default",
                    decision_latency_ms=0.0,
                    llm_model=owner_llm_model,
                    steps=result.steps,
                    tool_calls=tool_calls,
                    input_other_tokens=result.usage.input_other,
                    input_cached_tokens=result.usage.input_cached,
                    output_tokens=result.usage.output,
                    reply_chars=len(reply_text),
                    reply_sent=delivery.ok,
                    llm_latency_ms=round(llm_latency_ms, 3),
                    total_latency_ms=round(
                        max(0.0, (self._clock_fn() - started) * 1000.0), 3
                    ),
                    error=sanitize_error_body(
                        str(delivery.error or ""),
                        secrets=collect_config_secrets(self._config, owner_llm),
                        max_len=500,
                    ),
                    dry_run=delivery.dry_run,
                    trace_id=trace_id,
                    reply_db_id=delivery.message_db_id,
                    persona_id=persona.persona_id,
                    has_payload=capture,
                    source="owner_channel",
                )
                if self._trace_logger is not None:
                    try:
                        await self._trace_logger.write(entry)
                    except Exception:
                        logger.warning(
                            "Failed to write trace entry after owner_notify delivery.",
                            exc_info=True,
                        )
                if capture and self._trace_payload_store is not None:
                    payload = {
                        "gate": {
                            "source": "owner_channel",
                            "reason": kind,
                            "event_type": event_type,
                            "transport": delivery.transport,
                        },
                        "context": {
                            "persona_id": persona.persona_id,
                            "llm_input_messages": context_snapshot,
                        },
                        "llm": {
                            "model": owner_llm_model,
                            "model_preset_id": owner_preset_id,
                            "effort": "default",
                            "steps": result.steps,
                            "llm_latency_ms": round(llm_latency_ms, 3),
                            "input_other_tokens": result.usage.input_other,
                            "input_cached_tokens": result.usage.input_cached,
                            "output_tokens": result.usage.output,
                            "cache_hit_rate": compute_cache_hit_rate(
                                result.usage.input_other, result.usage.input_cached
                            ),
                            "tool_steps": tool_steps,
                            "raw_reply": raw_reply,
                            "reply_text": reply_text,
                        },
                        "delivery": {
                            "dry_run": delivery.dry_run,
                            "reply_db_id": delivery.message_db_id,
                            "transport": delivery.transport,
                            "sticker_queries": sticker_queries,
                            "sticker_debug": sticker_debug,
                            "stickers_sent": [
                                {
                                    "id": r.id,
                                    "description": r.description,
                                    "category": r.category,
                                }
                                for r in resolved_stickers
                                if r.id in sent_sticker_ids
                            ],
                            "stickers_failed": [
                                {
                                    "id": r.id,
                                    "description": r.description,
                                    "category": r.category,
                                }
                                for r in resolved_stickers
                                if r.id in failed_sticker_ids
                            ],
                            "error": (
                                sanitize_error_body(
                                    str(delivery.error or ""),
                                    secrets=collect_config_secrets(
                                        self._config, owner_llm
                                    ),
                                    max_len=500,
                                )
                                or None
                            ),
                        },
                    }
                    try:
                        await self._trace_payload_store.save_payload(
                            entry,
                            payload,
                            max_entries=self._config.trace.payload_max_entries,
                            created_at=now_ts,
                        )
                    except Exception:
                        logger.warning(
                            "Failed to save owner_channel notify trace payload.",
                            exc_info=True,
                        )
            return delivery

    async def _resolve_user_affinity(self, user_id: str) -> AffinitySnapshot:
        """Resolve pure behavioral-layer user affinity without creating empty rows."""
        return await resolve_user_affinity(
            user_id,
            memory_store=self._memory_store,
            access_config=self._config.access,
            affinity_config=self._config.affinity,
        )

    def _prune_recalled_guards(self, now: float) -> None:
        """Lazily evict expired entries from in-memory recall guard sets."""
        expired_pids = [
            key
            for key, expires_at in self._recalled_platform_ids.items()
            if expires_at <= now
        ]
        for key in expired_pids:
            self._recalled_platform_ids.pop(key, None)
        expired_db_ids = [
            mid
            for mid, expires_at in self._recalled_db_ids.items()
            if expires_at <= now
        ]
        for mid in expired_db_ids:
            self._recalled_db_ids.pop(mid, None)

    def _record_recalled_guard(
        self,
        group_id: str,
        platform_message_id: str,
        db_id: int | None,
    ) -> None:
        """Record a recalled message in the 180s in-memory pre-send guard."""
        now = self._clock_fn()
        self._prune_recalled_guards(now)
        expires_at = now + self._recall_guard_ttl_sec
        gid = str(group_id).strip()
        pid = str(platform_message_id).strip()
        if gid and pid:
            self._recalled_platform_ids[(gid, pid)] = expires_at
        if db_id is not None and int(db_id) > 0:
            self._recalled_db_ids[int(db_id)] = expires_at

    async def _is_message_recalled(
        self,
        *,
        group_id: str | None,
        db_id: int | None,
        platform_message_id: str | None,
    ) -> bool:
        """Return whether a target message was recalled (TTL guard + DB fallback)."""
        now = self._clock_fn()
        self._prune_recalled_guards(now)
        if db_id is not None and int(db_id) in self._recalled_db_ids:
            return True
        gid = str(group_id or "").strip()
        pid = str(platform_message_id or "").strip()
        if gid and pid and (gid, pid) in self._recalled_platform_ids:
            return True
        if db_id is not None and self._message_store is not None:
            try:
                rec = await self._message_store.get_message(int(db_id))
            except Exception:
                rec = None
            if rec is not None and rec.recalled:
                return True
        return False

    async def _handle_group_recall(self, event: GroupRecallEvent) -> None:
        """Silently scrub recalled group messages, purge queues, and arm guards."""
        gid = str(event.group_id or "").strip()
        pid = str(event.message_id or "").strip()
        if not gid or not pid:
            return

        recalled_rec: MessageRecord | None = None
        if self._message_store is not None:
            try:
                recalled_rec = await self._message_store.mark_message_recalled(
                    pid,
                    group_id=gid,
                )
            except Exception:
                logger.exception(
                    "Failed to mark recalled message in DB (group=%s, message_id=%s).",
                    gid,
                    pid,
                )

        # Bot recalling its own message: DB is already marked recalled; skip
        # inbound queue purge and user-recall guard tracking.
        if (
            event.self_id
            and event.operator_id == event.self_id
            and event.user_id == event.self_id
        ):
            return

        recalled_db_id = recalled_rec.id if recalled_rec is not None else None
        self._record_recalled_guard(gid, pid, recalled_db_id)

        def _matches_recalled(msg: InboundMessage) -> bool:
            if str(msg.message_id or "").strip() == pid:
                return True
            return recalled_db_id is not None and msg.db_id == recalled_db_id

        q = self._director_queues.get(gid)
        q_had_items = bool(q)
        if q:
            q[:] = [m for m in q if not _matches_recalled(m)]

        state = self._director_states.get(gid)
        if state is not None and state.held_batch:
            remaining_held = tuple(
                m for m in state.held_batch if not _matches_recalled(m)
            )
            state.held_batch = remaining_held
            if not remaining_held:
                self._cancel_director_wait_timer(gid, clear_held=True)
            elif not q:
                self._ensure_director_wait_timer(gid)
        if q_had_items and not q and state is not None:
            state.wake_event.set()

        logger.info(
            "Silently processed group_recall (group=%s, user=%s, operator=%s, "
            "message_id=%s, db_id=%s).",
            gid,
            event.user_id or "unknown",
            event.operator_id or "unknown",
            pid,
            recalled_db_id,
        )

    async def _handle_poke(self, event: InboundPokeEvent) -> None:
        """Route inbound poke events through :class:`PokeManager`."""
        if (
            self._poke_manager is None
            or self._adapter is None
            or self._message_store is None
        ):
            return
        if self._is_sleep_blocked(event.group_id, event.user_id):
            logger.debug(
                "Skipping inbound poke during sleep window (group=%s, user=%s)",
                event.group_id,
                event.user_id,
            )
            return
        if event.group_id is not None and self._is_group_muted(event.group_id):
            logger.debug(
                "Skipping inbound poke in muted group (group=%s, user=%s)",
                event.group_id,
                event.user_id,
            )
            return
        if (
            event.group_id is not None
            and self._gate is not None
            and event.target_id == event.self_id
            and event.user_id != event.self_id
        ):
            self._gate.record_group_engagement(event.group_id)
        details: dict[str, Any] = {}
        outcome = await self._poke_manager.handle_inbound_poke(
            event,
            adapter=self._adapter,
            message_store=self._message_store,
            gate=self._gate,
            submit_fn=(
                self._submit_director_group_message
                if event.group_id is not None
                else None
            ),
            details_out=details,
        )
        if outcome == "reversed":
            await self._record_poke_trace(event, details)
        elif outcome == "filtered_affinity_avoid":
            await self._record_poke_trace(
                event,
                details,
                reason="filtered_affinity_avoid",
                should_reply=False,
                reply_sent=False,
            )

    async def _record_poke_trace(
        self,
        event: InboundPokeEvent,
        details: Mapping[str, Any],
        *,
        reason: str = "reverse_poke",
        should_reply: bool = True,
        reply_sent: bool = True,
    ) -> None:
        if self._trace_logger is None and self._trace_payload_store is None:
            return
        session_key = (
            f"group:{event.group_id}"
            if event.group_id is not None
            else f"private:{event.user_id}"
        )
        inbound_id = details.get("inbound_db_id")
        reply_db_id = details.get("reply_db_id")
        batch_ids = [int(inbound_id)] if isinstance(inbound_id, int) else []
        capture = bool(
            self._config.trace.capture_payloads
            and self._trace_payload_store is not None
        )
        dry_run = self._is_dry_run(
            event.group_id,
            user_id=None if event.group_id is not None else event.user_id,
        )
        entry = TraceEntry(
            timestamp=datetime.fromtimestamp(
                int(event.timestamp), tz=ZoneInfo("UTC")
            ).isoformat(timespec="milliseconds"),
            session_key=session_key,
            group_id=event.group_id,
            user_id=event.user_id,
            batch_size=len(batch_ids),
            batch_db_ids=batch_ids,
            batch_mentioned=True,
            should_reply=should_reply,
            shadow=False,
            reason=reason,
            effort="default",
            decision_latency_ms=0.0,
            reply_sent=reply_sent,
            total_latency_ms=0.0,
            dry_run=dry_run,
            trace_id=new_trace_id(),
            reply_db_id=reply_db_id if isinstance(reply_db_id, int) else None,
            has_payload=capture,
            source="poke",
        )
        if self._trace_logger is not None:
            await self._trace_logger.write(entry)
        if capture and self._trace_payload_store is not None:
            payload = {
                "gate": {
                    "batch_db_ids": batch_ids,
                    "reason": reason,
                    "source": "poke",
                    "sender_name": details.get("sender_name"),
                },
                "delivery": {
                    "dry_run": dry_run,
                    "reply_db_id": entry.reply_db_id,
                    "poke_sent_targets": [event.user_id] if reply_sent else [],
                    "error": None,
                },
            }
            try:
                await self._trace_payload_store.save_payload(
                    entry,
                    payload,
                    max_entries=self._config.trace.payload_max_entries,
                    created_at=int(event.timestamp),
                )
            except Exception:
                logger.warning("Failed to save poke trace payload.", exc_info=True)

    def _handle_self_connected(self, self_id: str) -> None:
        """Optionally trigger background QQ favorite sticker sync on connect."""
        if (
            not self._config.stickers.enabled
            or not self._config.stickers.sync_qq_favorites_on_start
            or self._sticker_store is None
            or self._adapter is None
        ):
            return

        async def _run_sync() -> None:
            assert self._sticker_store is not None
            try:
                await self._sticker_store.sync_qq_favorites(
                    self._adapter,
                    self_id=self_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Background QQ favorite sticker sync failed (self_id=%s).",
                    self_id,
                )

        task = asyncio.create_task(_run_sync(), name=f"spectra-sticker-sync-{self_id}")
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _is_dry_run(
        self,
        group_id: str | None = None,
        *,
        user_id: str | None = None,
        session_key: str | None = None,
    ) -> bool:
        """Return whether outbound QQ actions are suppressed for a session."""
        return call_adapter_is_dry_run(
            self._adapter,
            self._config,
            group_id,
            user_id=user_id,
            session_key=session_key,
        )

    def _is_group_muted(self, group_id: str | None) -> bool:
        """Return whether ``group_id`` is muted and not bypassed by dry-run."""
        if group_id is None or self._is_dry_run(group_id):
            return False
        adapter_fn = getattr(self._adapter, "is_group_muted", None)
        if callable(adapter_fn):
            return bool(adapter_fn(group_id))
        return False

    @staticmethod
    def _build_gate_payload(
        decision: GateDecision,
        *,
        reply_kind: ReplyKind | None = None,
        would_backoff: bool | None = None,
    ) -> dict[str, Any]:
        jev = decision.jev
        payload: dict[str, Any] = {
            "batch_db_ids": [m.db_id for m in decision.messages],
            "reason": decision.reason,
            "effort": decision.effort,
            "effective_threshold": decision.effective_threshold,
            "jev_input": jev.input_payload if jev is not None else None,
            "jev_raw_response": jev.raw_response if jev is not None else None,
            "reply_probability": jev.reply_probability if jev is not None else None,
            "high_effort_probability": (
                jev.high_effort_probability if jev is not None else None
            ),
            "decision_latency_ms": round(decision.decision_latency_ms, 3),
        }
        if reply_kind is not None:
            payload["reply_kind"] = reply_kind
        if would_backoff is not None:
            payload["would_backoff"] = bool(would_backoff)
        return payload

    def _attach_batch_vision_calls(
        self,
        messages: Sequence[InboundMessage],
        trace_id: str,
        session_key: str,
    ) -> None:
        if self._model_call_store is None or not trace_id:
            return
        ids = [
            cid
            for msg in messages
            for cid in getattr(msg, "vision_call_ids", ())
            if isinstance(cid, int) and cid > 0
        ]
        if ids:
            self._model_call_store.attach_trace_id(ids, trace_id, session_key)

    async def _handle_decision(self, decision: GateDecision) -> None:
        """Record filtered and shadow decisions immediately to the trace log."""
        if decision.should_reply:
            return
        tid = (decision.trace_id or "").strip() or new_trace_id()
        self._attach_batch_vision_calls(decision.messages, tid, decision.session_key)
        if self._trace_logger is None and self._trace_payload_store is None:
            return
        capture = bool(
            self._config.trace.capture_payloads
            and self._trace_payload_store is not None
        )
        entry = TraceEntry.from_decision(
            decision,
            total_latency_ms=decision.decision_latency_ms,
            dry_run=self._is_dry_run(
                decision.group_id,
                user_id=None if decision.group_id is not None else decision.user_id,
            ),
            trace_id=tid,
            has_payload=capture,
            source="gate",
        )
        if self._trace_logger is not None:
            await self._trace_logger.write(entry)
        if capture and self._trace_payload_store is not None:
            try:
                await self._trace_payload_store.save_payload(
                    entry,
                    {"gate": self._build_gate_payload(decision)},
                    max_entries=self._config.trace.payload_max_entries,
                )
            except Exception:
                logger.warning("Failed to save filtered trace payload.", exc_info=True)

    async def _handle_trigger(self, decision: GateDecision) -> bool:
        """Serialize triggered turns per session key."""
        async with self.get_session_lock(decision.session_key):
            return await self._handle_trigger_locked(decision)

    async def _handle_trigger_locked(
        self,
        decision: GateDecision,
        *,
        director_ctx: dict[str, Any] | None = None,
    ) -> bool:
        """Execute context building, LLM tool loop, outbound send, and tracing."""
        trace_id = (decision.trace_id or "").strip() or new_trace_id()
        self._attach_batch_vision_calls(
            decision.messages, trace_id, decision.session_key
        )
        with model_call_scope(trace_id=trace_id, session_key=decision.session_key):
            return await self._handle_trigger_locked_body(
                decision,
                trace_id=trace_id,
                director_ctx=director_ctx,
            )

    async def _handle_trigger_locked_body(
        self,
        decision: GateDecision,
        *,
        trace_id: str,
        director_ctx: dict[str, Any] | None = None,
    ) -> bool:
        assert self._persona_store is not None
        assert self._session_store is not None
        assert self._llm_client is not None
        assert self._adapter is not None
        assert self._trace_logger is not None

        trigger_started = self._clock_fn()
        is_director = decision.group_id is not None
        should_quote_reply = (
            bool(director_ctx["should_quote"])
            if is_director and director_ctx is not None
            else True
        )
        auto_quoted_intervening: int | None = None
        auto_quote_reason: str | None = None
        reply_kind: ReplyKind | None = (
            director_ctx.get("reply_kind")
            if is_director and director_ctx is not None
            else None
        )
        would_backoff: bool | None = (
            bool(director_ctx.get("would_backoff", False))
            if is_director and director_ctx is not None
            else None
        )
        trimmed_tail: list[str] = []
        shadow_tail_question = False
        target_platform_msg_id = str(decision.reply_to_msg_id or "").strip()
        persona: EffectivePersona | None = None
        llm_model: str | None = None
        model_preset_id: str = "default"
        steps: int | None = None
        tool_calls: list[str] = []
        input_other_tokens: int | None = None
        input_cached_tokens: int | None = None
        output_tokens: int | None = None
        reply_chars: int | None = None
        reply_sent = False
        llm_latency_ms: float | None = None
        error: str | None = None
        episode_id: int | None = None
        new_episode: bool | None = None
        continuity_reason: str | None = None
        continuity_probability: float | None = None
        continuity_debug: dict[str, Any] | None = None
        matched_jargon_list: list[dict[str, str]] = []
        speaker_kb_res: KBRecallResult | None = None
        reply_ref_hits: list[ReplyRefHit] = []
        newcomer_profiles_injected: list[dict[str, str]] = []
        llm_input_messages: list[dict[str, Any]] = []
        tool_steps: list[dict[str, Any]] = []
        raw_reply_text: str | None = None
        final_reply_text: str | None = None
        sticker_queries: list[str] = []
        sticker_debug: list[dict[str, Any]] = []
        resolved_stickers: list[StickerRecord] = []
        sent_sticker_ids: list[int] = []
        failed_sticker_ids: list[int] = []
        sticker_nudge = False
        turns_since_last_sticker: int | None = None
        poke_sent_targets: list[str] = []
        collected_stickers: list[dict[str, Any]] = []
        inspect_image_calls: list[dict[str, Any]] = []
        image_observations: list[str] = []
        reply_db_id: int | None = None
        skip_reason: str | None = None
        muted_mid_send = False
        mute_error_detail: str | None = None
        stale_check_payload: dict[str, Any] | None = None
        critic_gate_payload: dict[str, Any] | None = None
        dir_active_topics: list[Any] = []
        dir_target_topic_id: int | None = None
        dir_reset_reason: str | None = None
        dir_compacted = False
        cancelled = False
        persona_scope = ExitStack()

        try:

            async def _load_profile() -> tuple[str, tuple[str, ...]]:
                if not self._config.memory.enabled or self._memory_store is None:
                    return "", ()
                owner_identity = await self._resolve_owner_identity()
                if decision.group_id is not None:
                    top_ids: list[str] = []
                    top_n = self._config.memory.group_top_active_users
                    if top_n > 0 and self._message_store is not None:
                        top_ref_ts = max(int(m.timestamp) for m in decision.messages)
                        window_days = self._config.memory.group_top_users_window_days
                        since_ts = max(0, top_ref_ts - window_days * 86400)
                        top_ids = await self._message_store.list_top_active_group_users(
                            decision.group_id,
                            since_ts=since_ts,
                            limit=top_n,
                            min_chars=self._config.memory.profile_min_message_chars,
                        )
                        self_id = str(decision.self_id).strip()
                        if self_id:
                            top_ids = [uid for uid in top_ids if uid != self_id]
                    return (
                        await self._memory_store.render_group_snapshot_with_top_users(
                            decision.group_id,
                            top_ids,
                            excluded_aliases=self._bot_identity_names(),
                            owner_qq=owner_identity.owner_qq,
                            owner_name=owner_identity.display_name,
                        )
                    )
                dm_excluded = (
                    self._bot_identity_names()
                    if str(decision.user_id).strip() != str(decision.self_id).strip()
                    else ()
                )
                is_owner_dm = self._config.access.is_owner(decision.user_id)
                return (
                    await self._memory_store.render_private_profile(
                        decision.user_id,
                        excluded_aliases=dm_excluded,
                        is_owner=is_owner_dm,
                        owner_name=(owner_identity.display_name if is_owner_dm else ""),
                        owner_aliases=(owner_identity.aliases if is_owner_dm else ()),
                    ),
                    (),
                )

            min_keep_id = min(m.db_id for m in decision.messages)
            up_to_id = max(m.db_id for m in decision.messages)
            batch_ts = max(int(m.timestamp) for m in decision.messages)
            session_dry_run = self._is_dry_run(
                decision.group_id,
                user_id=None if decision.group_id is not None else decision.user_id,
            )
            dir_target_sender: str | None = None
            dir_target_user_id: str | None = None
            dir_target_seq: int | None = None
            dir_target_db_id: int | None = None
            dir_target_timestamp: int | None = None

            if is_director:
                assert decision.group_id is not None
                assert self._topic_store is not None
                assert self._message_store is not None
                dir_active_topics = await self._topic_store.list_active_topics(
                    decision.session_key
                )
                recent_archived = await self._topic_store.list_recent_archived_topics(
                    decision.session_key,
                    limit=2,
                )
                t_msg = (
                    director_ctx["target_msg"]
                    if director_ctx is not None
                    else decision.messages[-1]
                )
                dir_target_db_id = t_msg.db_id
                trec = await self._message_store.get_message(t_msg.db_id)
                dir_target_sender = (
                    str(trec.sender_name).strip()
                    if trec is not None and str(trec.sender_name or "").strip()
                    else str(t_msg.sender_name or "").strip() or None
                )
                dir_target_user_id = (
                    str(trec.user_id).strip()
                    if trec is not None and str(trec.user_id or "").strip()
                    else str(t_msg.user_id or "").strip() or None
                )
                dir_target_seq = (
                    trec.group_seq
                    if trec is not None and trec.group_seq is not None
                    else None
                )
                dir_target_timestamp = (
                    int(trec.created_at) if trec is not None else int(t_msg.timestamp)
                )
                if not target_platform_msg_id and trec is not None:
                    target_platform_msg_id = str(trec.platform_message_id or "").strip()
                if await self._is_message_recalled(
                    group_id=decision.group_id,
                    db_id=dir_target_db_id,
                    platform_message_id=(
                        target_platform_msg_id or str(t_msg.message_id or "").strip()
                    ),
                ):
                    skip_reason = "cancelled_recalled"
                    logger.info(
                        "Pre-speaker recall guard cancelled reply "
                        "(session=%s, group=%s, db_id=%s, platform_id=%s).",
                        decision.session_key,
                        decision.group_id,
                        dir_target_db_id,
                        target_platform_msg_id or t_msg.message_id,
                    )
                    return False

            async def _load_known_bot_user_ids() -> list[str]:
                if self._memory_store is None:
                    return []
                return await self._memory_store.list_bot_user_ids()

            if is_director:
                dir_target_topic_id = trec.topic_id if trec is not None else None
                pending_idle_reason = (
                    self._pending_group_idle_reset.pop(decision.group_id, None)
                    if decision.group_id is not None
                    else None
                )
                sleep_wakeup_ts = (
                    self._last_completed_sleep_end_ts(batch_ts)
                    if batch_ts > 0
                    else None
                )
                ctx_state = await self._session_store.prepare_director_group_context(
                    session_key=decision.session_key,
                    group_id=decision.group_id,
                    batch_messages=decision.messages,
                    active_topics=dir_active_topics,
                    recent_archived_topics=recent_archived,
                    profile_loader=_load_profile,
                    known_bot_user_ids_loader=_load_known_bot_user_ids,
                    pending_idle_reset_reason=pending_idle_reason,
                    sleep_wakeup_ts=sleep_wakeup_ts,
                    now=batch_ts,
                    include_dry_run=session_dry_run,
                )
                active_session = ctx_state.session
                dir_reset_reason = ctx_state.reset_reason
                dir_compacted = ctx_state.compacted
                if (
                    ctx_state.reset_triggered
                    and ctx_state.reset_reason != "initial"
                    and decision.group_id is not None
                ):
                    self._director_window_start_id[decision.group_id] = (
                        active_session.window_start_id
                    )
                    if self._gate is not None:
                        self._gate.clear_group_continuation(decision.group_id)
                episode_id = active_session.episode_id
                continuity_reason = dir_reset_reason
            else:
                resolution = await self._session_store.resolve_episode(
                    session_key=decision.session_key,
                    group_id=decision.group_id,
                    user_id=decision.user_id,
                    batch_messages=decision.messages,
                    jev_client=self._jev_client,
                    profile_loader=_load_profile,
                    known_bot_user_ids_loader=_load_known_bot_user_ids,
                    advance_extracted_on_close=(
                        self._on_episode_closed is None and self._consolidator is None
                    ),
                    include_dry_run=session_dry_run,
                )
                active_session = resolution.session
                episode_id = active_session.episode_id
                new_episode = resolution.new_episode
                continuity_reason = resolution.reason
                continuity_probability = resolution.continuity_probability
                continuity_debug = resolution.continuity_debug

                if resolution.closed_episode is not None:
                    if self._on_episode_closed is not None:
                        try:
                            await self._on_episode_closed(resolution.closed_episode)
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            logger.exception(
                                "Unhandled exception in on_episode_closed callback "
                                "(session=%s, episode=%d)",
                                resolution.closed_episode.session_key,
                                resolution.closed_episode.episode_id,
                            )
                    elif self._consolidator is not None:
                        self._consolidator.enqueue(resolution.closed_episode)

            persona = await self._persona_store.resolve_effective_persona(
                group_id=decision.group_id,
                user_id=decision.user_id,
                default_persona_id=self._config.session.default_persona_id,
            )
            persona_scope.enter_context(model_call_scope(persona_id=persona.persona_id))
            effective_system_prompt = self._render_identity_text(persona.system_prompt)
            speaker_sys_prompt = self._load_speaker_system_prompt()
            if speaker_sys_prompt:
                effective_system_prompt = (
                    f"{effective_system_prompt}\n\n{speaker_sys_prompt}"
                    if effective_system_prompt
                    else speaker_sys_prompt
                )
            stickers_available = bool(
                self._config.stickers.enabled
                and self._sticker_store is not None
                and await self._sticker_store.has_enabled_stickers(
                    group_id=decision.group_id,
                    user_id=decision.user_id,
                )
            )
            if stickers_available and self._config.stickers.inject_system_prompt:
                usage_prompt = (
                    self._config.stickers.prompts.usage_system_prompt.strip()
                    or DEFAULT_STICKER_USAGE_PROMPT
                )
                effective_system_prompt = (
                    f"{effective_system_prompt}\n\n{usage_prompt}"
                    if effective_system_prompt
                    else usage_prompt
                )
            is_owner = decision.group_id is None and self._config.access.is_owner(
                decision.user_id
            )
            if (
                self._config.diary.enabled
                and self._config.diary.inject_fuzzy_impression
                and self._diary_store is not None
            ):
                today_dt = datetime.fromtimestamp(
                    batch_ts,
                    tz=ZoneInfo(self._config.session.timezone),
                )
                today_date = diary_date_for_dt(
                    today_dt,
                    self._config.diary.settle_hour,
                    self._config.diary.settle_minute,
                )
                impression = await self._diary_store.render_fuzzy_impression(
                    group_id=decision.group_id,
                    is_owner=is_owner,
                    today_date=today_date,
                )
                if impression:
                    effective_system_prompt = (
                        f"{effective_system_prompt}\n\n{impression}"
                        if effective_system_prompt
                        else impression
                    )
            context_messages: list[dict[str, Any]] = []
            prefix_len = 1
            if not is_director:
                private_identity_role = self._resolve_target_identity_role(
                    group_id=decision.group_id,
                    target_user_id=decision.user_id,
                    batch=decision.messages,
                )
                owner_ids = self._owner_ids()
                context_messages = await self._session_store.build_context(
                    session_key=decision.session_key,
                    group_id=decision.group_id,
                    user_id=decision.user_id,
                    system_prompt=effective_system_prompt,
                    begin_dialogs=persona.begin_dialogs,
                    up_to_id=up_to_id,
                    min_keep_id=min_keep_id,
                    now=batch_ts,
                    include_dry_run=session_dry_run,
                    target_identity_role=private_identity_role,
                    owner_ids=owner_ids,
                )
                if len(context_messages) == prefix_len:
                    fallback_content = self._session_store.format_inbound_batch(
                        decision.messages,
                        is_group=False,
                        owner_ids=owner_ids,
                    )
                    if fallback_content:
                        context_messages.append(
                            {"role": "user", "content": fallback_content}
                        )

            turn_tools = self._tools
            pending_injected_ids: list[str] = []
            if (
                self._config.poke.enabled
                and self._config.poke.enable_send_poke_tool
                and self._poke_manager is not None
            ):
                poke_tool = build_send_poke_tool(
                    self._poke_manager,
                    adapter=self._adapter,
                    group_id=decision.group_id,
                    user_id=decision.user_id,
                    self_id=decision.self_id,
                    on_sent=poke_sent_targets.append,
                )
                turn_tools = _merge_tools(turn_tools, (poke_tool,))
            if (
                self._config.stickers.enabled
                and self._config.stickers.allow_collect_tool
                and self._sticker_store is not None
                and self._sticker_collector is not None
            ):
                collect_tool = build_collect_sticker_tool(
                    self._sticker_store,
                    group_id=decision.group_id,
                    user_id=decision.user_id,
                    collector=self._sticker_collector,
                    on_result=collected_stickers.append,
                )
                turn_tools = _merge_tools(turn_tools, (collect_tool,))
            if self._image_inspector is not None and self._image_inspector.enabled:

                def _on_inspect_image_call(entry: dict[str, Any]) -> None:
                    inspect_image_calls.append(entry)
                    if entry.get("ok") and not entry.get("cached"):
                        obs = str(entry.get("observation") or "").strip()
                        if obs:
                            tgt = str(entry.get("target") or "").strip()
                            image_observations.append(f"{tgt}: {obs}" if tgt else obs)

                inspect_target_msg = (
                    director_ctx["target_msg"]
                    if isinstance(director_ctx, Mapping)
                    and "target_msg" in director_ctx
                    else (decision.messages[-1] if decision.messages else None)
                )
                inspect_tool = build_inspect_image_tool(
                    self._image_inspector,
                    message_store=self._message_store,
                    sticker_store=self._sticker_store,
                    adapter=self._adapter,
                    media_cache_dir=(
                        resolve_media_cache_dir(self._db.db_path)
                        if self._db is not None
                        else None
                    ),
                    group_id=decision.group_id,
                    user_id=decision.user_id,
                    self_id=decision.self_id,
                    session_key=decision.session_key,
                    session_dry_run=session_dry_run,
                    target_msg=inspect_target_msg,
                    up_to_id=up_to_id,
                    is_recalled_fn=self._is_message_recalled,
                    on_call=_on_inspect_image_call,
                )
                turn_tools = _merge_tools(turn_tools, (inspect_tool,))
            if (
                self._config.diary.enabled
                and self._config.diary.enable_read_diary_tool
                and self._diary_store is not None
            ):
                diary_tool = build_read_diary_tool(
                    self._diary_store,
                    group_id=decision.group_id,
                    is_owner=is_owner,
                )
                turn_tools = _merge_tools(turn_tools, (diary_tool,))
            if (
                self._config.signature.enabled
                and self._config.signature.enable_set_signature_tool
                and self._signature_manager is not None
            ):
                sig_tool = build_set_signature_tool(
                    self._signature_manager,
                    is_owner=self._config.access.is_owner(decision.user_id),
                )
                turn_tools = _merge_tools(turn_tools, (sig_tool,))
            dir_jargon_text = ""
            dir_newcomer_text = ""
            if (
                decision.group_id is not None
                and self._kb is not None
                and self._config.kb.enabled
            ):
                batch_text = "\n".join(m.content for m in decision.messages)
                cached_kb: KBRecallResult | None = (
                    director_ctx.get("kb_recall")
                    if isinstance(director_ctx, Mapping)
                    else None
                )
                if cached_kb is not None:
                    speaker_kb_res = cached_kb
                    if not is_director and speaker_kb_res.entities:
                        from spectra.kb import format_kb_for_speaker

                        dir_jargon_text = format_kb_for_speaker(
                            speaker_kb_res.entities,
                            max_cards=self._config.kb.max_inject_cards,
                            max_chars=self._config.kb.max_inject_chars,
                            wrap_tag=True,
                        )
                    else:
                        dir_jargon_text = speaker_kb_res.speaker_text
                else:
                    topic_key = (
                        f"{decision.group_id}:{dir_target_topic_id}"
                        if is_director and dir_target_topic_id is not None
                        else ""
                    )
                    try:
                        speaker_kb_res = await self._kb.recall(
                            decision.group_id,
                            batch_text,
                            topic_key=topic_key,
                            user_id=str(decision.user_id or ""),
                            wrap_speaker_tag=not is_director,
                        )
                        dir_jargon_text = speaker_kb_res.speaker_text
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.warning(
                            "Speaker KB recall failed (group=%s).",
                            decision.group_id,
                            exc_info=True,
                        )
                        speaker_kb_res = None
                        dir_jargon_text = ""
                matched_jargon_list = (
                    list(speaker_kb_res.director_items)
                    if speaker_kb_res is not None
                    else []
                )

            if self._config.memory.enabled and self._memory_store is not None:
                active_speaker_ids = await self._collect_active_speaker_ids(
                    decision=decision,
                    window_start_id=active_session.window_start_id,
                    up_to_id=up_to_id,
                )
                recall_tool = build_recall_memory_tool(
                    self._memory_store,
                    group_id=decision.group_id,
                    user_id=decision.user_id,
                    active_speaker_ids=active_speaker_ids,
                )
                turn_tools = _merge_tools(turn_tools, (recall_tool,))

                if decision.group_id is not None:
                    if self._kb is None or not self._config.kb.enabled:
                        batch_text = "\n".join(m.content for m in decision.messages)
                        matched_jargon = await self._memory_store.match_jargon_in_text(
                            decision.group_id,
                            batch_text,
                        )
                        matched_jargon_list = [
                            {"term": j.term, "meaning": j.meaning}
                            for j in matched_jargon
                        ]
                        dir_jargon_text = format_jargon_reminder(
                            matched_jargon, wrap_tag=not is_director
                        )

                    already_injected = set(active_session.injected_speaker_ids)
                    self_id = str(decision.self_id).strip()
                    newcomer_ids: list[str] = []
                    newcomer_names: dict[str, str] = {}
                    seen_newcomers: set[str] = set()
                    for msg in decision.messages:
                        uid = str(msg.user_id).strip()
                        if not uid or uid == self_id or uid in already_injected:
                            continue
                        if msg.sender_name and str(msg.sender_name).strip():
                            newcomer_names[uid] = str(msg.sender_name).strip()
                        if uid not in seen_newcomers:
                            seen_newcomers.add(uid)
                            newcomer_ids.append(uid)

                    owner_identity = (
                        await self._resolve_owner_identity()
                        if any(
                            self._config.access.is_owner(uid) for uid in newcomer_ids
                        )
                        else OwnerIdentity()
                    )
                    newcomer_entries: list[tuple[str, str]] = []
                    newly_injected_ids: list[str] = []
                    for uid in newcomer_ids:
                        entry = await self._memory_store.get_public_user_brief_entry(
                            uid,
                            fallback_name=newcomer_names.get(uid, ""),
                            excluded_aliases=self._bot_identity_names(),
                        )
                        if entry is not None:
                            label, brief = entry
                            if (
                                owner_identity.is_configured
                                and uid == owner_identity.owner_qq
                            ):
                                label = f"[主人] {label}"
                            newcomer_entries.append((label, brief))
                            newly_injected_ids.append(uid)

                    newcomer_reminder = format_mid_episode_user_reminder(
                        newcomer_entries, wrap_tag=not is_director
                    )
                    if newcomer_reminder:
                        dir_newcomer_text = newcomer_reminder
                        if newly_injected_ids:
                            pending_injected_ids = newly_injected_ids
                            newcomer_profiles_injected = [
                                {"user_id": uid, "label": label, "brief": brief}
                                for uid, (label, brief) in zip(
                                    newly_injected_ids, newcomer_entries, strict=False
                                )
                            ]
            else:
                dir_newcomer_text = ""

            dir_unmute_text = ""
            if decision.group_id is not None:
                consume_fn = getattr(self._adapter, "consume_unmute_anchor", None)
                anchor = consume_fn(decision.group_id) if callable(consume_fn) else None
                if anchor is not None:
                    dir_unmute_text = _format_unmute_reminder(
                        anchor, wrap_tag=not is_director
                    )

            reply_ref_hits: list[ReplyRefHit] = await self._recall_reply_refs(
                decision=decision,
                persona=persona,
                director_ctx=director_ctx,
                batch_ts=batch_ts,
            )
            dir_reply_refs_text = format_reply_refs_reminder(
                reply_ref_hits, wrap_tag=False
            )

            if is_director:
                assert decision.group_id is not None
                dir_res: DirectorResult | None = (
                    director_ctx["dir_res"] if director_ctx is not None else None
                )
                raw_recalled_memories: Sequence[str] = (
                    director_ctx.get("recalled_memories", ())
                    if director_ctx is not None
                    else ()
                )
                raw_recalled_hits: Sequence[Any] = (
                    director_ctx.get("recalled_memory_hits", ())
                    if director_ctx is not None
                    else ()
                )
                filtered_recalled_memories: Sequence[str] = raw_recalled_memories
                if raw_recalled_memories:
                    visible_texts: list[str] = []
                    needs_text_fallback = len(raw_recalled_hits) != len(
                        raw_recalled_memories
                    ) or any(
                        getattr(getattr(h, "item", h), "source_msg_start_id", None)
                        is None
                        and getattr(getattr(h, "item", h), "source_msg_end_id", None)
                        is None
                        for h in raw_recalled_hits
                    )
                    if needs_text_fallback:
                        visible_texts = (
                            await self._session_store.list_window_message_texts(
                                group_id=decision.group_id,
                                start_id=active_session.window_start_id,
                                up_to_id=up_to_id,
                                include_dry_run=session_dry_run,
                            )
                        )
                        if not visible_texts:
                            visible_texts = [
                                m.content
                                for m in decision.messages
                                if m.content.strip()
                            ]
                    filtered_recalled_memories = filter_recalled_memories_for_window(
                        raw_recalled_memories,
                        memory_hits=raw_recalled_hits,
                        group_id=decision.group_id,
                        window_start_id=active_session.window_start_id,
                        up_to_id=up_to_id,
                        visible_messages=visible_texts,
                    )
                dir_reply_brief = (
                    dir_res.decision.reply_brief if dir_res is not None else None
                )
                if (
                    stickers_available
                    and self._config.stickers.prompt_nudge_enabled
                    and dir_res is not None
                    and not dir_res.degraded
                    and dir_reply_brief is not None
                ):
                    if isinstance(dir_reply_brief, Mapping):
                        raw_intent = dir_reply_brief.get("intent")
                    else:
                        raw_intent = getattr(dir_reply_brief, "intent", "")
                    norm_intent = str(raw_intent or "").strip().lower()
                    if norm_intent == "engage":
                        norm_intent = "react"
                    if norm_intent in {"humor", "react", "care"}:
                        cooldown = self._config.stickers.prompt_nudge_cooldown_turns
                        count_fn = (
                            self._message_store.count_assistant_turns_since_last_sticker
                        )
                        turns_since_last_sticker = await count_fn(
                            group_id=decision.group_id,
                            user_id=decision.user_id,
                            include_dry_run=session_dry_run,
                            limit=max(20, cooldown + 2),
                        )
                        if (
                            turns_since_last_sticker is None
                            or turns_since_last_sticker >= cooldown
                        ):
                            prob = self._config.stickers.prompt_nudge_probability
                            if prob >= 1.0 or (prob > 0.0 and self._rand_fn() < prob):
                                sticker_nudge = True

                for batch_msg in decision.messages:
                    self._record_inbound_sender_role(batch_msg)
                target_identity_role = self._resolve_target_identity_role(
                    group_id=decision.group_id,
                    target_user_id=dir_target_user_id,
                    batch=decision.messages,
                )

                def _build_dynamic_reminder(
                    resolve_speaker: Callable[[Any, Any], str],
                ) -> str:
                    resolved_target = (
                        resolve_speaker(dir_target_sender, dir_target_user_id)
                        if dir_target_sender
                        else None
                    )
                    frozen_bot_ids = frozenset(
                        active_session.known_bot_user_ids
                    ) | extract_bot_user_ids_from_profile_snapshot(
                        active_session.profile_snapshot
                    )
                    raw_bot_pairs = (
                        director_ctx.get("active_other_bot_pairs", ())
                        if director_ctx is not None
                        else ()
                    )
                    unfrozen_active_bots: list[str] = []
                    for b_uid, b_name in raw_bot_pairs:
                        clean_uid = str(b_uid or "").strip()
                        if clean_uid and clean_uid not in frozen_bot_ids:
                            unfrozen_active_bots.append(
                                resolve_speaker(b_name, clean_uid)
                            )
                    return format_director_dynamic_reminder(
                        timestamp=batch_ts,
                        tz=ZoneInfo(self._config.session.timezone),
                        tz_name=self._config.session.timezone,
                        include_datetime=self._config.session.datetime_system_prompt,
                        newcomer_profiles_text=dir_newcomer_text,
                        jargon_text=dir_jargon_text,
                        unmute_text=dir_unmute_text,
                        active_topics=dir_active_topics,
                        target_topic_id=dir_target_topic_id,
                        target_sender=resolved_target,
                        target_seq=dir_target_seq,
                        target_timestamp=dir_target_timestamp,
                        target_identity_role=target_identity_role,
                        reply_brief=dir_reply_brief,
                        recalled_memories=filtered_recalled_memories,
                        reply_kind=reply_kind,
                        mentioned_other_names=(
                            director_ctx.get("mentioned_other_names", ())
                            if director_ctx is not None
                            else ()
                        ),
                        active_other_bots=(
                            director_ctx.get("active_other_bots", ())
                            if director_ctx is not None
                            else ()
                        ),
                        unfrozen_active_bots=unfrozen_active_bots,
                        director_degraded=(
                            bool(dir_res.degraded) if dir_res is not None else False
                        ),
                        director_bypassed=(
                            bool(
                                (director_ctx.get("director_payload") or {}).get(
                                    "bypassed_director"
                                )
                            )
                            if director_ctx is not None
                            else False
                        ),
                        sticker_nudge=sticker_nudge,
                        reply_refs_text=dir_reply_refs_text,
                    )

                context_messages = (
                    await self._session_store.build_director_group_messages(
                        session=active_session,
                        group_id=decision.group_id,
                        system_prompt=effective_system_prompt,
                        begin_dialogs=persona.begin_dialogs,
                        up_to_id=up_to_id,
                        dynamic_reminder=_build_dynamic_reminder,
                        fallback_batch=decision.messages,
                        include_dry_run=session_dry_run,
                        owner_ids=self._owner_ids(),
                    )
                )
            elif reply_ref_hits:
                priv_refs_reminder = format_reply_refs_reminder(
                    reply_ref_hits, wrap_tag=True
                )
                if priv_refs_reminder:
                    appended = False
                    for idx in range(len(context_messages) - 1, prefix_len - 1, -1):
                        if context_messages[idx].get("role") == "user":
                            base = str(context_messages[idx].get("content") or "")
                            context_messages[idx] = {
                                **context_messages[idx],
                                "content": f"{base}\n\n{priv_refs_reminder}",
                            }
                            appended = True
                            break
                    if not appended:
                        context_messages.append(
                            {"role": "user", "content": priv_refs_reminder}
                        )

            model_preset_id, speaker_llm = self._resolve_speaker_llm(
                decision.session_key
            )
            llm_model = (
                speaker_llm.config.model
                if hasattr(speaker_llm, "config")
                and getattr(speaker_llm, "config", None) is not None
                else self._config.llm.model
            )
            llm_input_messages = list(context_messages)
            llm_started = self._clock_fn()
            ws_ctx_token = web_search_context.set(
                WebSearchContext(
                    group_id=decision.group_id,
                    user_id=str(decision.user_id or ""),
                    msg_id=up_to_id,
                )
            )
            try:
                result = await speaker_llm.run_tool_loop(
                    context_messages,
                    tools=turn_tools,
                    effort=decision.effort,
                    session_key=decision.session_key,
                    scene="chat_reply",
                )
            finally:
                web_search_context.reset(ws_ctx_token)
                llm_latency_ms = max(0.0, (self._clock_fn() - llm_started) * 1000.0)
            if getattr(result, "model", ""):
                llm_model = result.model
            steps = result.steps
            tool_calls = _extract_tool_call_names(
                result.messages,
                start_index=len(context_messages),
            )
            tool_steps = extract_tool_steps(
                result.messages,
                start_index=len(context_messages),
            )
            input_other_tokens = result.usage.input_other
            input_cached_tokens = result.usage.input_cached
            output_tokens = result.usage.output

            raw_reply = normalize_literal_newlines(clean_assistant_text(result.content))
            raw_reply_text = raw_reply
            speaker_abstained = is_director and _is_speaker_no_reply(raw_reply)
            if not speaker_abstained:
                if self._config.stickers.enabled and raw_reply:
                    reply_text, sticker_queries = extract_sticker_queries(
                        raw_reply,
                        max_queries=self._config.stickers.max_stickers_per_turn,
                    )
                else:
                    reply_text = raw_reply
                reply_text = sanitize_outbound_reply_text(reply_text)
                if is_director and _is_speaker_no_reply(reply_text):
                    speaker_abstained = True

            def _record_initiation_drop_if_needed() -> None:
                if (
                    is_director
                    and reply_kind == "initiation"
                    and decision.group_id is not None
                    and self._gate is not None
                ):
                    drop_media = (
                        trec.media
                        if trec is not None and trec.media
                        else (
                            getattr(director_ctx["target_msg"], "media", ())
                            if isinstance(director_ctx, Mapping)
                            and "target_msg" in director_ctx
                            else ()
                        )
                    )
                    self._gate.record_initiation_drop(
                        decision.group_id,
                        target_user_id=dir_target_user_id or decision.user_id,
                        target_db_id=dir_target_db_id,
                        media_sha256s=_extract_media_sha256s(drop_media),
                        dry_run=session_dry_run,
                    )

            async def _record_poke_only_turn_if_needed() -> None:
                nonlocal reply_db_id
                if not poke_sent_targets or reply_db_id is not None:
                    return
                assistant_uid = (
                    decision.self_id
                    if decision.group_id is not None
                    else decision.user_id
                )
                reply_db_id = await self._message_store.append_message(
                    group_id=decision.group_id,
                    user_id=assistant_uid,
                    sender_name=self._config.napcat.bot_name,
                    role="assistant",
                    content=POKE_OUTBOUND_ACTION_TEXT,
                    created_at=batch_ts,
                    is_dry_run=session_dry_run,
                )
                await self._session_store.record_turn(
                    decision.session_key,
                    message_at=batch_ts,
                    message_id=reply_db_id,
                )
                if is_director and decision.group_id is not None:
                    if self._gate is not None:
                        self._gate.record_group_reply(
                            decision.group_id,
                            reply_kind=reply_kind,
                            proactive=not decision.batch_mentioned,
                            target_user_id=decision.user_id,
                            reply_db_id=reply_db_id,
                            dry_run=session_dry_run,
                        )
                    await self._session_store.record_group_reply_target(
                        decision.group_id,
                        is_dry_run=session_dry_run,
                        target_is_bot=bool(
                            director_ctx.get("target_is_bot", False)
                            if isinstance(director_ctx, Mapping)
                            else False
                        ),
                        replied_at=batch_ts,
                    )

            if speaker_abstained:
                skip_reason = "speaker_no_reply"
                sticker_queries = []
                final_reply_text = ""
                reply_chars = 0
                _record_initiation_drop_if_needed()
                if poke_sent_targets:
                    await _record_poke_only_turn_if_needed()
                    logger.warning(
                        "Speaker abstained with [NO_REPLY] after send_poke "
                        "(session=%s, group=%s, poke_sent_targets=%s).",
                        decision.session_key,
                        decision.group_id,
                        poke_sent_targets,
                    )
                else:
                    logger.info(
                        "Speaker abstained with [NO_REPLY] (session=%s, group=%s).",
                        decision.session_key,
                        decision.group_id,
                    )
                return False
            final_reply_text = reply_text

            if is_director and reply_kind == "initiation" and reply_text:
                brief_intent: str | None = None
                if director_ctx is not None:
                    d_res_for_trim = director_ctx.get("dir_res")
                    if (
                        d_res_for_trim is not None
                        and d_res_for_trim.decision.reply_brief is not None
                    ):
                        brief_intent = d_res_for_trim.decision.reply_brief.intent
                reply_text, trimmed_tail, shadow_tail_question = (
                    trim_initiation_tail_bubbles(
                        reply_text,
                        intent=brief_intent,
                        seg_cfg=self._config.napcat.segmented_reply,
                        forward_threshold=self._config.napcat.forward_threshold,
                    )
                )
                final_reply_text = reply_text

            draft_for_check = reply_text or " ".join(
                f"[表情意图:{q}]" for q in sticker_queries
            )
            if decision.group_id is not None:
                guard_db_id = (
                    dir_target_db_id
                    if dir_target_db_id is not None
                    else decision.messages[-1].db_id
                )
                guard_pid = (
                    target_platform_msg_id
                    or str(
                        (
                            director_ctx["target_msg"].message_id
                            if is_director and director_ctx is not None
                            else decision.messages[-1].message_id
                        )
                        or ""
                    ).strip()
                )
                if await self._is_message_recalled(
                    group_id=decision.group_id,
                    db_id=guard_db_id,
                    platform_message_id=guard_pid,
                ):
                    skip_reason = "cancelled_recalled"
                    reply_chars = len(reply_text)
                    await _record_poke_only_turn_if_needed()
                    logger.info(
                        "Pre-send recall guard cancelled reply "
                        "(session=%s, group=%s, db_id=%s, platform_id=%s).",
                        decision.session_key,
                        decision.group_id,
                        guard_db_id,
                        guard_pid,
                    )
                    return False
            if (
                is_director
                and reply_kind == "initiation"
                and draft_for_check
                and decision.group_id is not None
                and self._message_store is not None
            ):
                det_later_rows = await self._message_store.get_group_messages(
                    decision.group_id,
                    limit=50,
                    after_id=up_to_id,
                    include_dry_run=session_dry_run,
                )
                det_self_id = str(decision.self_id).strip()
                det_target_uid = str(decision.user_id).strip()
                det_new_assistant = [m for m in det_later_rows if m.role == "assistant"]
                det_other_users = [
                    m
                    for m in det_later_rows
                    if m.role == "user"
                    and str(m.user_id).strip() not in {det_target_uid, det_self_id}
                ]
                det_replied_to_target = (
                    [
                        m
                        for m in det_other_users
                        if str(m.reply_to_message_id or "").strip()
                        == target_platform_msg_id
                    ]
                    if target_platform_msg_id
                    else []
                )
                det_reason: str | None = None
                if det_new_assistant:
                    det_reason = "new_assistant_reply"
                elif len(det_other_users) >= 3:
                    det_reason = "other_users_moved_on"
                elif det_replied_to_target:
                    det_reason = "other_user_replied_to_target"
                if det_reason is not None:
                    skip_reason = "cancelled_stale_deterministic"
                    reply_chars = len(reply_text)
                    stale_check_payload = {
                        "triggered": True,
                        "deterministic": True,
                        "deterministic_reason": det_reason,
                        "new_assistant_ids": [m.id for m in det_new_assistant],
                        "other_user_message_count": len(det_other_users),
                        "other_user_message_ids": [m.id for m in det_other_users],
                        "replied_to_target_ids": [m.id for m in det_replied_to_target],
                        "cancelled": True,
                        "cancel_reason": "cancelled_stale_deterministic",
                        "draft_preview": draft_for_check[:200],
                    }
                    if poke_sent_targets:
                        stale_check_payload["poke_already_sent"] = True
                        await _record_poke_only_turn_if_needed()
                        logger.warning(
                            "Pre-send deterministic stale gate cancelled reply "
                            "(%s) after send_poke (session=%s, group=%s, "
                            "poke_sent_targets=%s).",
                            det_reason,
                            decision.session_key,
                            decision.group_id,
                            poke_sent_targets,
                        )
                    else:
                        logger.info(
                            "Pre-send deterministic stale gate cancelled reply "
                            "(%s, session=%s, group=%s).",
                            det_reason,
                            decision.session_key,
                            decision.group_id,
                        )
                    return False
            check_stale_candidate = self._config.jev.still_fits_enabled and not (
                decision.batch_mentioned and self._config.jev.still_fits_skip_direct
            )
            check_low_value = (
                self._config.jev.low_value_check_enabled
                and not decision.batch_mentioned
            )
            if (
                draft_for_check
                and decision.group_id is not None
                and (check_stale_candidate or check_low_value)
                and self._jev_client is not None
                and self._jev_client.is_configured
                and self._message_store is not None
            ):
                new_user_msgs: list[Any] = []
                later_assistant_msgs: list[Any] = []
                later_rows = await self._message_store.get_group_messages(
                    decision.group_id,
                    limit=20,
                    after_id=up_to_id,
                    include_dry_run=session_dry_run,
                )
                self_id_norm = str(decision.self_id).strip()
                if check_stale_candidate:
                    new_user_msgs = [
                        m
                        for m in later_rows
                        if m.role == "user" and str(m.user_id).strip() != self_id_norm
                    ]
                later_assistant_msgs = [
                    m
                    for m in later_rows
                    if m.role == "assistant"
                    and render_assistant_history(m.content, m.media)
                ]
                check_stale = check_stale_candidate and (
                    len(new_user_msgs) >= self._config.jev.still_fits_min_new_messages
                    or bool(later_assistant_msgs)
                )
                if check_stale or check_low_value:
                    sf_threshold = self._config.jev.still_fits_threshold
                    lv_threshold = self._config.jev.low_value_threshold
                    bot_name = self._config.napcat.bot_name
                    topic_titles = {t.id: t.title for t in dir_active_topics}
                    tid = dir_target_topic_id
                    orig_prefix = (
                        f"[话题:{topic_titles.get(tid, f'#{tid}')}] "
                        if tid is not None
                        else ""
                    )
                    original_batch = [
                        f"{orig_prefix}[{m.sender_name or m.user_id}]: {m.content}"
                        for m in decision.messages
                    ]
                    formatted_new_msgs = [
                        (
                            f"[话题:{topic_titles.get(m.topic_id, f'#{m.topic_id}')}] "
                            if m.topic_id is not None
                            else ""
                        )
                        + f"[{m.sender_name or m.user_id}]: {m.content}"
                        for m in new_user_msgs
                    ]
                    recent_for_check: list[str] = []
                    for ctx_msg in context_messages[prefix_len:-1][-6:]:
                        ctx_content = str(ctx_msg.get("content") or "").strip()
                        if not ctx_content:
                            continue
                        if ctx_msg.get("role") == "assistant":
                            recent_for_check.append(f"[{bot_name}(你)]: {ctx_content}")
                        else:
                            recent_for_check.append(ctx_content)
                    if not recent_for_check:
                        batch_db_ids = {int(m.db_id) for m in decision.messages}
                        fallback_rows = await self._message_store.get_group_messages(
                            decision.group_id,
                            limit=max(8, 6 + len(batch_db_ids)),
                            before_id=up_to_id + 1,
                            include_dry_run=session_dry_run,
                        )
                        for r in fallback_rows:
                            if r.id in batch_db_ids:
                                continue
                            if r.role == "assistant":
                                cleaned = render_assistant_history(r.content, r.media)
                                if cleaned:
                                    recent_for_check.append(
                                        f"[{bot_name}(你)]: {cleaned}"
                                    )
                            elif r.content.strip():
                                recent_for_check.append(
                                    f"[{r.sender_name or r.user_id}]: "
                                    f"{r.content.strip()}"
                                )
                        recent_for_check = recent_for_check[-6:]
                    for m in later_assistant_msgs:
                        cleaned = render_assistant_history(m.content, m.media)
                        if not cleaned:
                            continue
                        entry = f"[{bot_name}(你)]: {cleaned}"
                        if entry not in recent_for_check:
                            recent_for_check.append(entry)
                    try:
                        pd_res = await self._jev_client.evaluate_post_draft(
                            bot_name=bot_name,
                            original_batch=original_batch,
                            draft_reply=draft_for_check,
                            new_messages=formatted_new_msgs,
                            recent_messages=recent_for_check or None,
                            check_stale=check_stale,
                            check_low_value=check_low_value,
                            still_fits_threshold=sf_threshold,
                            low_value_threshold=lv_threshold,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning(
                            "Pre-send post_draft check failed (%s: %s); failing open "
                            "(session=%s, group=%s).",
                            type(exc).__name__,
                            exc,
                            decision.session_key,
                            decision.group_id,
                        )
                        stale_check_payload = {
                            "triggered": True,
                            "check_stale": check_stale,
                            "check_low_value": check_low_value,
                            "new_message_count": len(new_user_msgs),
                            "new_message_ids": [m.id for m in new_user_msgs],
                            "probability": None,
                            "still_fits_prob": None,
                            "threshold": sf_threshold if check_stale else None,
                            "meaningful_prob": None,
                            "meaningful_threshold": (
                                lv_threshold if check_low_value else None
                            ),
                            "cancelled": False,
                            "cancel_reason": None,
                            "degraded": True,
                            "error": f"{type(exc).__name__}: {exc}",
                            "draft_preview": draft_for_check[:200],
                        }
                    else:
                        cancel_reason: str | None = None
                        if check_stale and not pd_res.still_fits:
                            cancel_reason = "cancelled_stale"
                        elif check_low_value and not pd_res.meaningful:
                            cancel_reason = "cancelled_low_value"
                        post_draft_cancelled = cancel_reason is not None
                        stale_check_payload = {
                            "triggered": True,
                            "check_stale": check_stale,
                            "check_low_value": check_low_value,
                            "new_message_count": len(new_user_msgs),
                            "new_message_ids": [m.id for m in new_user_msgs],
                            "probability": pd_res.still_fits_prob,
                            "still_fits_prob": pd_res.still_fits_prob,
                            "threshold": sf_threshold if check_stale else None,
                            "meaningful_prob": pd_res.meaningful_prob,
                            "meaningful_threshold": (
                                lv_threshold if check_low_value else None
                            ),
                            "cancelled": post_draft_cancelled,
                            "cancel_reason": cancel_reason,
                            "degraded": pd_res.degraded,
                            "error": pd_res.error,
                            "draft_preview": draft_for_check[:200],
                        }
                        if post_draft_cancelled and cancel_reason is not None:
                            skip_reason = cancel_reason
                            reply_chars = len(reply_text)
                            if poke_sent_targets:
                                stale_check_payload["poke_already_sent"] = True
                                await _record_poke_only_turn_if_needed()
                                logger.warning(
                                    "Pre-send post_draft cancelled reply (%s) after "
                                    "send_poke already executed (session=%s, group=%s, "
                                    "still_fits_prob=%s, meaningful_prob=%s, "
                                    "new_msgs=%d, poke_sent_targets=%s).",
                                    cancel_reason,
                                    decision.session_key,
                                    decision.group_id,
                                    pd_res.still_fits_prob,
                                    pd_res.meaningful_prob,
                                    len(new_user_msgs),
                                    poke_sent_targets,
                                )
                            else:
                                logger.info(
                                    "Pre-send post_draft cancelled reply (%s) "
                                    "(session=%s, group=%s, still_fits_prob=%s, "
                                    "meaningful_prob=%s, new_msgs=%d).",
                                    cancel_reason,
                                    decision.session_key,
                                    decision.group_id,
                                    pd_res.still_fits_prob,
                                    pd_res.meaningful_prob,
                                    len(new_user_msgs),
                                )
                            return False

            if (
                is_director
                and reply_kind == "initiation"
                and draft_for_check
                and decision.group_id is not None
                and self._config.director.critic_gate_enabled
                and self._llm_client is not None
            ):
                critic_kb_terms = [
                    str(item.get("term") or "").strip()
                    for item in matched_jargon_list
                    if isinstance(item, Mapping) and str(item.get("term") or "").strip()
                ]
                critic_gate_payload = await self._run_pre_send_critic_gate(
                    decision=decision,
                    group_id=decision.group_id,
                    up_to_id=up_to_id,
                    session_dry_run=session_dry_run,
                    target_msg=(
                        director_ctx["target_msg"]
                        if isinstance(director_ctx, Mapping)
                        and "target_msg" in director_ctx
                        else decision.messages[-1]
                    ),
                    draft_for_check=draft_for_check,
                    reply_refs_hint=(
                        format_reply_refs_critic_hint(reply_ref_hits)
                        if reply_ref_hits
                        else ""
                    ),
                    recalled_memories=filtered_recalled_memories,
                    kb_terms=critic_kb_terms,
                    image_observations=image_observations,
                    is_pure_sticker_draft=bool(not reply_text and sticker_queries),
                    llm_client=speaker_llm,
                    model_preset_id=model_preset_id,
                )
                if critic_gate_payload.get("verdict") == "DROP":
                    skip_reason = "cancelled_critic"
                    reply_chars = len(reply_text)
                    _record_initiation_drop_if_needed()
                    if poke_sent_targets:
                        critic_gate_payload["poke_already_sent"] = True
                        await _record_poke_only_turn_if_needed()
                        logger.warning(
                            "Pre-send Critic Gate dropped initiation draft after "
                            "send_poke (session=%s, group=%s, reason=%s, "
                            "latency_ms=%s, poke_sent_targets=%s).",
                            decision.session_key,
                            decision.group_id,
                            critic_gate_payload.get("reason", ""),
                            critic_gate_payload.get("latency_ms", 0.0),
                            poke_sent_targets,
                        )
                    else:
                        logger.info(
                            "Pre-send Critic Gate dropped initiation draft "
                            "(session=%s, group=%s, reason=%s, latency_ms=%s).",
                            decision.session_key,
                            decision.group_id,
                            critic_gate_payload.get("reason", ""),
                            critic_gate_payload.get("latency_ms", 0.0),
                        )
                    return False

            outbound_stickers: list[OutboundSticker] = []
            sticker_load_failed_ids: list[int] = []
            if (
                sticker_queries
                and self._config.stickers.enabled
                and self._sticker_store is not None
            ):
                prob_hit = (not reply_text) or (
                    self._rand_fn() < self._config.stickers.send_probability
                )
                if prob_hit:
                    resolved_stickers = (
                        await self._sticker_store.resolve_stickers_for_queries(
                            sticker_queries,
                            group_id=decision.group_id,
                            user_id=decision.user_id,
                            jev_client=self._jev_client,
                            reply_text=reply_text,
                            recent_messages=[m.content for m in decision.messages[-4:]],
                            debug_out=sticker_debug
                            if self._config.trace.capture_payloads
                            else None,
                        )
                    )
                    for rec in resolved_stickers:
                        uri = await asyncio.to_thread(
                            load_sticker_base64_uri,
                            rec,
                            storage_dir=self._config.stickers.storage_dir,
                        )
                        if uri is not None:
                            outbound_stickers.append(
                                OutboundSticker(
                                    file_uri=uri,
                                    description=rec.description,
                                    sticker_id=rec.id,
                                )
                            )
                        else:
                            sticker_load_failed_ids.append(rec.id)
                    if sticker_load_failed_ids:
                        failed_sticker_ids = list(sticker_load_failed_ids)

            reply_chars = len(reply_text)
            if not reply_text and not outbound_stickers:
                if poke_sent_targets:
                    await _record_poke_only_turn_if_needed()
                    if pending_injected_ids and not is_director:
                        await self._session_store.record_injected_speakers(
                            decision.session_key,
                            pending_injected_ids,
                            now=batch_ts,
                        )
                    reply_sent = True
                    return True
                return False

            if decision.group_id is not None:
                guard_db_id = (
                    dir_target_db_id
                    if dir_target_db_id is not None
                    else decision.messages[-1].db_id
                )
                guard_pid = (
                    target_platform_msg_id
                    or str(
                        (
                            director_ctx["target_msg"].message_id
                            if is_director and director_ctx is not None
                            else decision.messages[-1].message_id
                        )
                        or ""
                    ).strip()
                )
                if await self._is_message_recalled(
                    group_id=decision.group_id,
                    db_id=guard_db_id,
                    platform_message_id=guard_pid,
                ):
                    skip_reason = "cancelled_recalled"
                    await _record_poke_only_turn_if_needed()
                    logger.info(
                        "Final pre-send recall guard cancelled reply "
                        "(session=%s, group=%s, db_id=%s, platform_id=%s).",
                        decision.session_key,
                        decision.group_id,
                        guard_db_id,
                        guard_pid,
                    )
                    return False

            async def _commit_reply_delivery_accounting(
                *, text_sent_live: bool
            ) -> None:
                nonlocal reply_sent
                reply_sent = True
                if (
                    reply_ref_hits
                    and text_sent_live
                    and self._reply_ref_store is not None
                    and not session_dry_run
                ):
                    self._reply_ref_store.commit_cooldowns(
                        decision.session_key,
                        reply_ref_hits,
                    )
                if (
                    sent_sticker_ids
                    and self._sticker_store is not None
                    and not session_dry_run
                ):
                    try:
                        await self._sticker_store.record_used(sent_sticker_ids)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.warning(
                            "Failed to record sticker usage after reply delivery "
                            "(session=%s).",
                            decision.session_key,
                            exc_info=True,
                        )

                await self._session_store.record_turn(
                    decision.session_key,
                    message_at=batch_ts,
                    message_id=reply_db_id,
                )
                if (
                    is_director
                    and reply_db_id is not None
                    and dir_target_topic_id is not None
                    and self._topic_store is not None
                ):
                    await self._topic_store.assign_message(
                        decision.session_key,
                        reply_db_id,
                        None,
                        dir_target_topic_id,
                        sender_name=self._config.napcat.bot_name,
                        is_bot=True,
                        now=batch_ts,
                    )
                if (
                    is_director
                    and decision.group_id is not None
                    and self._gate is not None
                ):
                    self._gate.record_group_reply(
                        decision.group_id,
                        reply_kind=reply_kind,
                        proactive=not decision.batch_mentioned,
                        target_user_id=decision.user_id,
                        reply_db_id=reply_db_id,
                        dry_run=session_dry_run,
                    )
                    await self._session_store.record_group_reply_target(
                        decision.group_id,
                        is_dry_run=session_dry_run,
                        target_is_bot=bool(
                            director_ctx.get("target_is_bot", False)
                            if isinstance(director_ctx, Mapping)
                            else False
                        ),
                        replied_at=batch_ts,
                    )
                if pending_injected_ids and not is_director:
                    await self._session_store.record_injected_speakers(
                        decision.session_key,
                        pending_injected_ids,
                        now=batch_ts,
                    )

            quote_threshold = int(
                self._config.director.quote_after_intervening_messages
            )
            if (
                decision.group_id is not None
                and not should_quote_reply
                and target_platform_msg_id
                and quote_threshold > 0
            ):
                target_db_id = (
                    dir_target_db_id
                    if dir_target_db_id is not None
                    else decision.messages[-1].db_id
                )
                target_uid = (
                    dir_target_user_id
                    if dir_target_user_id is not None
                    else decision.user_id
                )
                (
                    should_auto_quote,
                    effective_intervening,
                    reason_auto_quote,
                ) = await self._evaluate_auto_quote_intervening(
                    decision.group_id,
                    target_db_id=target_db_id,
                    target_user_id=target_uid,
                    include_dry_run=session_dry_run,
                    quote_threshold=quote_threshold,
                )
                if should_auto_quote:
                    should_quote_reply = True
                    auto_quoted_intervening = effective_intervening
                    auto_quote_reason = reason_auto_quote

            reply_to = (
                (target_platform_msg_id or decision.reply_to_msg_id)
                if decision.group_id is not None and should_quote_reply
                else None
            )
            if is_owner:
                delivery = await self._owner_channel.send_direct(
                    OwnerOutboundMessage(
                        kind="reply",
                        text=reply_text,
                        stickers=tuple(outbound_stickers),
                        persist_to_history=True,
                        sync_session=False,
                        record_trace=False,
                        metadata={
                            "self_id": decision.self_id,
                            "session_key": decision.session_key,
                            "reason": decision.reason,
                        },
                    )
                )
                if not delivery.ok:
                    if not reply_text and delivery.failed_sticker_ids:
                        sent_sticker_ids = []
                        failed_sticker_ids = [
                            *sticker_load_failed_ids,
                            *list(delivery.failed_sticker_ids),
                        ]
                        await _record_poke_only_turn_if_needed()
                        return False
                    await _record_poke_only_turn_if_needed()
                    raise RuntimeError(
                        delivery.error or "OwnerChannel delivery failed."
                    )
                reply_db_id = delivery.message_db_id
                sent_sticker_ids = list(delivery.sent_sticker_ids)
                failed_sticker_ids = [
                    *sticker_load_failed_ids,
                    *list(delivery.failed_sticker_ids),
                ]
                text_sent_live = bool(delivery.sent_text) and not bool(delivery.dry_run)
            else:
                send_res: SendResult = await send_reply_with_result(
                    self._adapter,
                    reply_text,
                    stickers=outbound_stickers,
                    group_id=decision.group_id,
                    user_id=decision.user_id,
                    reply_to_msg_id=reply_to,
                    self_id=decision.self_id,
                )
                sent_sticker_ids = list(send_res.sent_sticker_ids)
                failed_sticker_ids = [
                    *sticker_load_failed_ids,
                    *list(send_res.failed_sticker_ids),
                ]
                if not send_res.delivered:
                    await _record_poke_only_turn_if_needed()
                    return False
                reply_db_id = send_res.message_db_id
                text_sent_live = bool(send_res.sent_text) and not bool(send_res.dry_run)
            await _commit_reply_delivery_accounting(text_sent_live=text_sent_live)
            return True
        except asyncio.CancelledError:
            cancelled = True
            raise
        except GroupMutedError as exc:
            mute_err_str = str(exc) or type(exc).__name__
            partial_res = getattr(exc, "partial_result", None)
            if (
                bool(getattr(exc, "partial_sent", False))
                and isinstance(partial_res, SendResult)
                and partial_res.delivered
            ):
                logger.warning(
                    "Reply partially delivered before group became muted "
                    "(session=%s, group=%s, muted_until=%s, reply_db_id=%s)",
                    decision.session_key,
                    exc.group_id,
                    exc.muted_until,
                    partial_res.message_db_id,
                )
                sent_sticker_ids = list(partial_res.sent_sticker_ids)
                failed_sticker_ids = [
                    *sticker_load_failed_ids,
                    *list(partial_res.failed_sticker_ids),
                ]
                reply_db_id = partial_res.message_db_id
                muted_mid_send = True
                mute_error_detail = mute_err_str
                error = None
                await _commit_reply_delivery_accounting(
                    text_sent_live=bool(partial_res.sent_text)
                    and not bool(partial_res.dry_run)
                )
                return True
            logger.warning(
                "Aborted reply because group is muted "
                "(session=%s, group=%s, muted_until=%s)",
                decision.session_key,
                exc.group_id,
                exc.muted_until,
            )
            skip_reason = "cancelled_group_muted"
            mute_error_detail = mute_err_str
            error = None
            if poke_sent_targets:
                await _record_poke_only_turn_if_needed()
            return False
        except Exception as exc:
            logger.exception(
                "Failed to process triggered decision (session=%s, reason=%s)",
                decision.session_key,
                decision.reason,
            )
            error = str(exc) or type(exc).__name__
            partial_sent = bool(getattr(exc, "partial_sent", False))
            if (
                not reply_sent
                and not partial_sent
                and persona is not None
                and persona.custom_error_message.strip()
            ):
                reply_to = (
                    decision.reply_to_msg_id if decision.group_id is not None else None
                )
                try:
                    err_res = await self._adapter.send_reply(
                        persona.custom_error_message.strip(),
                        group_id=decision.group_id,
                        user_id=decision.user_id,
                        reply_to_msg_id=reply_to,
                        self_id=decision.self_id,
                    )
                    if isinstance(err_res, int) and not isinstance(err_res, bool):
                        reply_db_id = err_res
                except Exception:
                    logger.exception(
                        "Failed to send persona custom_error_message "
                        "(session=%s, persona=%s)",
                        decision.session_key,
                        persona.persona_id,
                    )
            return reply_sent
        finally:
            persona_scope.close()
            if not cancelled:
                exec_latency_ms = max(
                    0.0,
                    (self._clock_fn() - trigger_started) * 1000.0,
                )
                dry_run = self._is_dry_run(
                    decision.group_id,
                    user_id=None if decision.group_id is not None else decision.user_id,
                )
                capture = bool(
                    self._config.trace.capture_payloads
                    and self._trace_payload_store is not None
                )
                entry = TraceEntry.from_decision(
                    decision,
                    llm_model=llm_model,
                    steps=steps,
                    tool_calls=tool_calls,
                    input_other_tokens=input_other_tokens,
                    input_cached_tokens=input_cached_tokens,
                    output_tokens=output_tokens,
                    reply_chars=reply_chars,
                    reply_sent=reply_sent,
                    llm_latency_ms=llm_latency_ms,
                    total_latency_ms=decision.decision_latency_ms + exec_latency_ms,
                    error=error,
                    episode_id=episode_id,
                    new_episode=new_episode,
                    continuity_reason=continuity_reason,
                    continuity_probability=continuity_probability,
                    dry_run=dry_run,
                    trace_id=trace_id,
                    reply_db_id=reply_db_id,
                    persona_id=persona.persona_id if persona is not None else None,
                    has_payload=capture,
                    source="director" if is_director else "gate",
                    skip_reason=skip_reason,
                )
                await self._trace_logger.write(entry)
                if capture and self._trace_payload_store is not None:
                    payload = {
                        "gate": self._build_gate_payload(
                            decision,
                            reply_kind=reply_kind,
                            would_backoff=would_backoff,
                        ),
                        **(
                            {"director": director_ctx["director_payload"]}
                            if is_director and director_ctx is not None
                            else {}
                        ),
                        "context": {
                            "persona_id": (
                                persona.persona_id if persona is not None else None
                            ),
                            "episode_id": episode_id,
                            "new_episode": new_episode,
                            "continuity_reason": continuity_reason,
                            "continuity_probability": continuity_probability,
                            "continuity_debug": continuity_debug,
                            **(
                                {
                                    "reset_reason": dir_reset_reason,
                                    "compacted": dir_compacted,
                                    "target_topic_id": dir_target_topic_id,
                                }
                                if is_director
                                else {}
                            ),
                            "matched_jargon": matched_jargon_list,
                            **(
                                {
                                    "kb_layer_hits": dict(speaker_kb_res.layer_hits),
                                    "kb_vector_shadow_trace": list(
                                        speaker_kb_res.vector_shadow_trace
                                    ),
                                }
                                if speaker_kb_res is not None
                                and (
                                    speaker_kb_res.layer_hits
                                    or speaker_kb_res.vector_shadow_trace
                                )
                                else {}
                            ),
                            "newcomer_profiles_injected": newcomer_profiles_injected,
                            "llm_input_messages": llm_input_messages,
                        },
                        "llm": {
                            "model": llm_model,
                            "model_preset_id": model_preset_id,
                            "effort": decision.effort,
                            "steps": steps,
                            "llm_latency_ms": (
                                None
                                if llm_latency_ms is None
                                else round(llm_latency_ms, 3)
                            ),
                            "input_other_tokens": input_other_tokens,
                            "input_cached_tokens": input_cached_tokens,
                            "output_tokens": output_tokens,
                            "cache_hit_rate": compute_cache_hit_rate(
                                input_other_tokens, input_cached_tokens
                            ),
                            "tool_steps": tool_steps,
                            "raw_reply": raw_reply_text,
                            "reply_text": final_reply_text,
                        },
                        "delivery": {
                            "dry_run": dry_run,
                            "model_preset_id": model_preset_id,
                            **(
                                {"should_quote": should_quote_reply}
                                if is_director
                                else {}
                            ),
                            **(
                                {"auto_quoted_intervening": auto_quoted_intervening}
                                if auto_quoted_intervening is not None
                                else {}
                            ),
                            **(
                                {"auto_quote_reason": auto_quote_reason}
                                if auto_quote_reason
                                else {}
                            ),
                            "reply_db_id": reply_db_id,
                            "skip_reason": skip_reason,
                            "stale_check": stale_check_payload,
                            "critic_gate": critic_gate_payload,
                            "reply_refs_matched": [
                                h.to_trace_dict() for h in reply_ref_hits
                            ],
                            "sticker_nudge": sticker_nudge,
                            "turns_since_last_sticker": turns_since_last_sticker,
                            "sticker_queries": sticker_queries,
                            "sticker_debug": sticker_debug,
                            "stickers_sent": [
                                {
                                    "id": r.id,
                                    "description": r.description,
                                    "category": r.category,
                                }
                                for r in resolved_stickers
                                if r.id in sent_sticker_ids
                            ],
                            "stickers_failed": [
                                {
                                    "id": r.id,
                                    "description": r.description,
                                    "category": r.category,
                                }
                                for r in resolved_stickers
                                if r.id in failed_sticker_ids
                            ],
                            "stickers_collected": collected_stickers,
                            "inspect_image_calls": inspect_image_calls,
                            "poke_sent_targets": poke_sent_targets,
                            "trimmed_tail": trimmed_tail,
                            "shadow_tail_question": shadow_tail_question,
                            **(
                                {
                                    "muted_mid_send": True,
                                    "mute_error": mute_error_detail,
                                }
                                if muted_mid_send
                                else {}
                            ),
                            "error": (
                                error
                                if error is not None
                                else (
                                    mute_error_detail
                                    if skip_reason == "cancelled_group_muted"
                                    else None
                                )
                            ),
                        },
                    }
                    try:
                        await self._trace_payload_store.save_payload(
                            entry,
                            payload,
                            max_entries=self._config.trace.payload_max_entries,
                        )
                    except Exception:
                        logger.warning(
                            "Failed to save trace payload (session=%s).",
                            decision.session_key,
                            exc_info=True,
                        )

    async def _recall_reply_refs(
        self,
        *,
        decision: GateDecision,
        persona: EffectivePersona,
        director_ctx: Mapping[str, Any] | None,
        batch_ts: int,
    ) -> list[ReplyRefHit]:
        """Recall situational reply references for the Speaker turn only."""
        if self._reply_ref_store is None:
            return []
        if isinstance(director_ctx, Mapping):
            dir_res = director_ctx.get("dir_res")
            if dir_res is not None and (
                getattr(dir_res, "degraded", False)
                or getattr(getattr(dir_res, "decision", None), "action", "") != "reply"
            ):
                return []
        target_msg: Any = (
            director_ctx.get("target_msg")
            if isinstance(director_ctx, Mapping) and "target_msg" in director_ctx
            else (decision.messages[-1] if decision.messages else None)
        )
        query_parts: list[str] = []
        if target_msg is not None:
            t_content = str(getattr(target_msg, "content", "") or "").strip()
            if t_content:
                query_parts.append(t_content)
        if not query_parts and decision.messages:
            batch_txt = "\n".join(
                str(m.content or "").strip()
                for m in decision.messages
                if str(m.content or "").strip()
            )
            if batch_txt:
                query_parts.append(batch_txt)
        base_query = "\n".join(query_parts).strip()
        precomputed_vec = (
            director_ctx.get("focus_query_vec")
            if isinstance(director_ctx, Mapping)
            else None
        )
        if not base_query and precomputed_vec is None:
            return []

        bot_name = str(self._config.napcat.bot_name or "").strip()
        user_name = (
            str(getattr(target_msg, "sender_name", "") or "").strip()
            if target_msg is not None
            else ""
        )
        is_owner_dm = (
            decision.group_id is None
            and bool(decision.user_id)
            and self._config.access.is_owner(decision.user_id)
        )
        owner_name = ""
        if is_owner_dm:
            try:
                owner_id_info = await self._resolve_owner_identity()
                owner_name = str(owner_id_info.display_name or "").strip()
            except asyncio.CancelledError:
                raise
            except Exception:
                owner_name = ""
            if not owner_name:
                owner_name = "主人"

        try:
            return await self._reply_ref_store.recall(
                base_query,
                persona_id=str(getattr(persona, "persona_id", "") or "").strip(),
                session_key=decision.session_key,
                bot_name=bot_name,
                user_name=user_name,
                owner_name=owner_name,
                allow_owner_placeholder=is_owner_dm,
                precomputed_query_vec=precomputed_vec,
                now=float(batch_ts) if batch_ts > 0 else None,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Reply reference recall failed (session=%s).",
                decision.session_key,
                exc_info=True,
            )
            return []

    async def _run_pre_send_critic_gate(
        self,
        *,
        decision: GateDecision,
        group_id: str,
        up_to_id: int,
        session_dry_run: bool,
        target_msg: Any,
        draft_for_check: str,
        reply_refs_hint: str = "",
        recalled_memories: Sequence[str] = (),
        kb_terms: Sequence[str] = (),
        image_observations: Sequence[str] = (),
        is_pure_sticker_draft: bool = False,
        now_ts: int | float | None = None,
        llm_client: Any = None,
        model_preset_id: str | None = None,
    ) -> dict[str, Any]:
        """Run the strict, persona-free LLM Critic Gate on an initiation draft.

        Strictly fail-open on timeout, transport error, or unparseable output.
        """
        cfg = self._config.director
        timeout_sec = float(cfg.critic_gate_timeout_sec)
        tz = ZoneInfo(self._config.session.timezone)
        recent_lines: list[str] = []
        recent_rows: list[Any] = []
        try:
            if self._message_store is not None:
                recent_rows = await self._message_store.get_group_messages(
                    group_id,
                    limit=10,
                    before_id=up_to_id + 1,
                    include_dry_run=session_dry_run,
                )
            for row in recent_rows:
                hh_mm = datetime.fromtimestamp(int(row.created_at), tz=tz).strftime(
                    "%H:%M"
                )
                if row.role == "assistant":
                    cleaned_asst = render_assistant_history(row.content, row.media)
                    if cleaned_asst:
                        recent_lines.append(f"[{hh_mm}] [我]: {cleaned_asst}")
                else:
                    raw_text = str(row.content or "").strip()
                    if not raw_text:
                        continue
                    seq_part = (
                        f" #{row.group_seq}"
                        if row.group_seq is not None and row.group_seq > 0
                        else ""
                    )
                    sender = str(row.sender_name or "").strip() or "群友"
                    recent_lines.append(f"[{hh_mm}{seq_part}] {sender}: {raw_text}")
        except Exception:
            logger.debug(
                "Critic Gate failed to load recent group messages; "
                "falling back to batch.",
                exc_info=True,
            )
        if not recent_lines:
            for m in decision.messages[-10:]:
                text = str(getattr(m, "content", "") or "").strip()
                if not text:
                    continue
                ts = int(getattr(m, "timestamp", 0) or 0)
                hh_mm = (
                    datetime.fromtimestamp(ts, tz=tz).strftime("%H:%M")
                    if ts > 0
                    else "--:--"
                )
                sender = str(getattr(m, "sender_name", "") or "").strip() or "群友"
                recent_lines.append(f"[{hh_mm}] {sender}: {text}")

        target_db_id = getattr(target_msg, "db_id", None)
        hydrated_target = (
            next((r for r in recent_rows if r.id == target_db_id), None)
            if target_db_id is not None
            else None
        )
        if hydrated_target is not None:
            t_sender = str(hydrated_target.sender_name or "").strip() or "群友"
            t_content = str(hydrated_target.content or "").strip()
            t_seq = (
                f"#{hydrated_target.group_seq} "
                if hydrated_target.group_seq is not None
                and hydrated_target.group_seq > 0
                else ""
            )
            target_line = (
                f"{t_seq}{t_sender}: {t_content}" if t_content else f"{t_seq}{t_sender}"
            )
        else:
            t_sender = (
                str(getattr(target_msg, "sender_name", "") or "").strip() or "群友"
            )
            t_content = str(getattr(target_msg, "content", "") or "").strip()
            target_line = f"{t_sender}: {t_content}" if t_content else t_sender
        recent_text = "\n".join(recent_lines) if recent_lines else "（无近期群聊记录）"
        system_prompt = (cfg.critic_gate_prompt or "").strip() or (
            DEFAULT_CRITIC_GATE_PROMPT
        )
        resolved_now = int(now_ts) if now_ts is not None else int(self._wall_clock_fn())
        now_dt = datetime.fromtimestamp(resolved_now, tz=tz)
        weekdays_zh = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
        now_line = (
            f"【当前时间】{now_dt.strftime('%Y-%m-%d')} "
            f"{weekdays_zh[now_dt.weekday()]} {now_dt.strftime('%H:%M')}"
        )

        bg_lines: list[str] = []
        clean_memories: list[str] = []
        for raw_mem in recalled_memories:
            m_text = " ".join(str(raw_mem or "").split()).strip()
            if not m_text:
                continue
            if len(m_text) > 60:
                m_text = m_text[:59].rstrip() + "…"
            clean_memories.append(m_text)
            if len(clean_memories) >= 3:
                break
        if clean_memories:
            bg_lines.append("记忆：")
            bg_lines.extend(f"- {m}" for m in clean_memories)

        clean_kb_terms: list[str] = []
        seen_kb_terms: set[str] = set()
        for raw_term in kb_terms:
            term = " ".join(str(raw_term or "").split()).strip()
            if not term or term in seen_kb_terms:
                continue
            seen_kb_terms.add(term)
            clean_kb_terms.append(term)
            if len(clean_kb_terms) >= 5:
                break
        if clean_kb_terms:
            bg_lines.append(f"命中词条：{', '.join(clean_kb_terms)}")

        clean_image_obs: list[str] = []
        for raw_obs in image_observations:
            o_text = " ".join(str(raw_obs or "").split()).strip()
            if not o_text:
                continue
            for ch in ("&&", "＆＆", "[", "]", "【", "】", "{", "}"):
                o_text = o_text.replace(ch, "")
            o_text = " ".join(o_text.split()).strip()
            if not o_text:
                continue
            if len(o_text) > 120:
                o_text = o_text[:119].rstrip() + "…"
            clean_image_obs.append(o_text)
            if len(clean_image_obs) >= 2:
                break
        if clean_image_obs:
            bg_lines.append("识图精看（我刚用工具看过的客观画面）：")
            bg_lines.extend(f"- {obs}" for obs in clean_image_obs)

        user_sections: list[str] = [
            now_line,
            f"【最近群聊消息】\n{recent_text}",
        ]
        if bg_lines:
            user_sections.append("【已知背景参考】\n" + "\n".join(bg_lines))
        user_sections.append(f"【目标消息】\n{target_line}")
        draft_block = f"【准备发出的草稿】\n{draft_for_check}"
        if is_pure_sticker_draft:
            draft_block += (
                "\n（说明：此草稿为准备发送的纯表情包情绪意图，并非字面台词，"
                "只需判断此时发这类表情回应是否自然贴合语境。）"
            )
        user_sections.append(draft_block)
        if reply_refs_hint and reply_refs_hint.strip():
            user_sections.append(reply_refs_hint.strip())
        critic_user_content = "\n\n".join(user_sections)
        critic_messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": critic_user_content,
            },
        ]

        client = llm_client if llm_client is not None else self._llm_client
        configured_model = str(
            getattr(getattr(client, "_config", None), "model", "")
            or getattr(getattr(client, "config", None), "model", "")
            or ""
        ).strip()
        raw_effort = str(cfg.critic_gate_reasoning_effort or "").strip()
        effort_override: str | None = raw_effort or None

        started = time.monotonic()
        try:
            complete_fn = getattr(client, "complete", None)
            if not callable(complete_fn):
                raise RuntimeError("LLM client does not implement complete().")
            call_kwargs: dict[str, Any] = {
                "session_key": f"spectra:critic:{decision.session_key}",
                "scene": "critic_gate",
                "role_label": "critic_gate",
                "reasoning_effort_override": effort_override,
                "timeout_sec": timeout_sec,
                "max_tokens": 1024,
            }
            try:
                params = inspect.signature(complete_fn).parameters
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                params = {}
                has_var_kw = True
            if has_var_kw or "effort" in params:
                call_kwargs["effort"] = "default"
            coro = complete_fn(critic_messages, **call_kwargs)
            resp = await asyncio.wait_for(coro, timeout=timeout_sec)
            latency_ms = round(max(0.0, (time.monotonic() - started) * 1000.0), 1)
            resolved_model = (
                str(getattr(resp, "model", "") or "").strip() or configured_model
            )
            raw_out = str(getattr(resp, "content", "") or "").strip()
            verdict, reason = _parse_critic_gate_verdict(raw_out)
            if verdict is None:
                logger.warning(
                    "Pre-send Critic Gate unparseable output "
                    "(fail-open, session=%s): %r",
                    decision.session_key,
                    raw_out[:120],
                )
                return {
                    "triggered": True,
                    "verdict": "PASS",
                    "reason": "",
                    "latency_ms": latency_ms,
                    "draft_preview": draft_for_check[:200],
                    "degraded": True,
                    "error": "parse_error",
                    "model": resolved_model,
                    "model_preset_id": model_preset_id,
                }
            return {
                "triggered": True,
                "verdict": verdict,
                "reason": reason,
                "latency_ms": latency_ms,
                "draft_preview": draft_for_check[:200],
                "degraded": False,
                "error": None,
                "model": resolved_model,
                "model_preset_id": model_preset_id,
            }
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            latency_ms = round(max(0.0, (time.monotonic() - started) * 1000.0), 1)
            logger.warning(
                "Pre-send Critic Gate failed (fail-open, session=%s, %s: %s).",
                decision.session_key,
                type(exc).__name__,
                exc,
            )
            return {
                "triggered": True,
                "verdict": "PASS",
                "reason": "",
                "latency_ms": latency_ms,
                "draft_preview": draft_for_check[:200],
                "degraded": True,
                "error": f"{type(exc).__name__}: {exc}",
                "model": configured_model,
                "model_preset_id": model_preset_id,
            }

    def _dispatch_topic_consolidation(self, topic: ArchivedTopic) -> None:
        """Asynchronously dispatch an archived unconsolidated topic to hippocampus."""
        if topic.consolidated:
            return
        if self._on_topic_archived is not None:
            res = self._on_topic_archived(topic)
            if inspect.isawaitable(res):
                task = asyncio.create_task(
                    res,
                    name=f"spectra-topic-archived-hook-{topic.id}",
                )
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)
            return
        if self._consolidator is not None and self._topic_store is not None:
            self._consolidator.enqueue_topic(topic, topic_store=self._topic_store)

    async def wait_director_idle(self, group_id: str | None = None) -> None:
        """Await completion of active group Director worker tasks."""
        while True:
            workers = (
                [self._director_workers[group_id]]
                if group_id is not None and group_id in self._director_workers
                else list(self._director_workers.values())
            )
            active = [w for w in workers if not w.done()]
            if not active:
                return
            await asyncio.gather(*active, return_exceptions=True)

    @staticmethod
    def _serialize_director_payload(
        dir_res: DirectorResult,
        *,
        crud_res: Any = None,
        recalled_memories: Sequence[str] = (),
    ) -> dict[str, Any]:
        crud = (
            {
                "assigned_msg_ids": list(crud_res.assigned_msg_ids),
                "promoted_topic_ids": [t.id for t in crud_res.promoted_topics],
                "archived_topic_ids": [t.id for t in crud_res.archived_topics],
                "ignored_updates": crud_res.ignored_updates,
            }
            if crud_res is not None
            else None
        )
        return {
            "model": dir_res.model,
            "degraded": dir_res.degraded,
            "error": dir_res.error,
            "error_body": (
                sanitize_error_body(dir_res.error_body) if dir_res.error_body else ""
            ),
            "latency_ms": round(dir_res.latency_ms, 3),
            "input_tokens": dir_res.input_tokens,
            "cached_tokens": dir_res.cached_tokens,
            "output_tokens": dir_res.output_tokens,
            "reasoning_tokens": dir_res.reasoning_tokens,
            "reasoning_content": (
                sanitize_text_for_trace(dir_res.reasoning_content)
                if dir_res.reasoning_content
                else ""
            ),
            "finish_reason": dir_res.finish_reason,
            "message_updates": [asdict(u) for u in dir_res.message_updates],
            "decision": asdict(dir_res.decision),
            "topic_crud": crud,
            "recalled_memories": list(recalled_memories),
            "input_payload": (
                sanitize_payload_for_trace(dir_res.input_payload)
                if dir_res.input_payload is not None
                else None
            ),
            "raw_response": (
                sanitize_payload_for_trace(dir_res.raw_response)
                if dir_res.raw_response is not None
                else None
            ),
        }

    async def _emit_director_trace(
        self,
        *,
        decision: GateDecision,
        director_payload: dict[str, Any] | None,
        skip_reason: str | None = None,
        persona_id: str | None = None,
        reply_kind: ReplyKind | None = None,
        would_backoff: bool | None = None,
    ) -> None:
        if self._trace_logger is None and self._trace_payload_store is None:
            return
        cap = bool(self._config.trace.capture_payloads and self._trace_payload_store)
        tid = (decision.trace_id or "").strip() or new_trace_id()
        entry = TraceEntry.from_decision(
            decision,
            total_latency_ms=decision.decision_latency_ms,
            dry_run=self._is_dry_run(
                decision.group_id,
                user_id=None if decision.group_id is not None else decision.user_id,
            ),
            trace_id=tid,
            persona_id=persona_id,
            has_payload=cap,
            source="director",
            skip_reason=skip_reason,
        )
        if self._trace_logger is not None:
            await self._trace_logger.write(entry)
        if cap and self._trace_payload_store is not None:
            try:
                await self._trace_payload_store.save_payload(
                    entry,
                    {
                        "gate": self._build_gate_payload(
                            decision,
                            reply_kind=reply_kind,
                            would_backoff=would_backoff,
                        ),
                        "director": director_payload,
                    },
                    max_entries=self._config.trace.payload_max_entries,
                )
            except Exception:
                logger.warning("Failed to save director trace payload.", exc_info=True)

    def _resolve_director_lane_windows(
        self,
    ) -> tuple[
        bool,
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        int,
    ]:
        """Resolve 3-lane debounce config ``(enabled, fast, slow, cold, max_batch)``."""
        dir_cfg = self._config.director
        gate_cfg = self._config.gate
        debounce_enabled = float(dir_cfg.natural_batch_debounce_sec) > 0.0
        cfg_fast = (
            float(gate_cfg.group_debounce_sec),
            float(gate_cfg.max_batch_wait_sec),
        )
        cfg_slow = (
            float(dir_cfg.slow_debounce_sec),
            float(dir_cfg.slow_max_wait_sec),
        )
        cfg_cold = (
            float(dir_cfg.cold_debounce_sec),
            float(dir_cfg.cold_max_wait_sec),
        )
        return (
            debounce_enabled,
            cfg_fast,
            cfg_slow,
            cfg_cold,
            int(dir_cfg.max_batch_messages),
        )

    def _classify_director_lane(
        self,
        msg: InboundMessage,
        *,
        now: float,
    ) -> tuple[DirectorLane, float | None]:
        """Classify ``msg`` into ``(fast|slow|cold, cold_block_end)``."""
        assert msg.group_id is not None
        gid = msg.group_id
        return classify_director_lane(
            msg,
            gate=self._gate,
            group_id=gid,
            now=now,
            bot_name=self._config.napcat.bot_name,
            bot_aliases=self._config.napcat.bot_aliases,
            post_reply_fast_messages=self._config.director.post_reply_fast_messages,
            dry_run=self._is_dry_run(gid),
        )

    def _cleanup_director_state_if_idle(self, group_id: str) -> None:
        state = self._director_states.get(group_id)
        if (
            state is not None
            and not self._director_queues.get(group_id)
            and not state.held_batch
            and not state.wait_timeout_due
            and (state.held_wait_timer is None or state.held_wait_timer.done())
        ):
            self._director_states.pop(group_id, None)

    def _cancel_director_wait_timer(
        self,
        group_id: str,
        *,
        clear_held: bool = False,
    ) -> None:
        state = self._director_states.get(group_id)
        if state is None:
            return
        timer = state.held_wait_timer
        state.held_wait_timer = None
        state.wait_timeout_due = False
        if clear_held:
            state.held_batch = ()
        if timer is not None and not timer.done():
            timer.cancel()
        self._cleanup_director_state_if_idle(group_id)

    def _ensure_director_wait_timer(self, group_id: str) -> None:
        """Re-arm the wait-timeout timer when ``held_batch`` exists with empty queue."""
        if self._closed:
            return
        state = self._director_states.get(group_id)
        if state is None or not state.held_batch:
            return
        if self._director_queues.get(group_id) or state.wait_timeout_due:
            return
        if self._is_group_muted(group_id):
            self._cancel_director_wait_timer(group_id, clear_held=True)
            return
        if state.held_wait_timer is None or state.held_wait_timer.done():
            state.held_wait_timer = asyncio.create_task(
                self._director_wait_timeout_task(
                    group_id, self._director_wait_timeout_sec
                ),
                name=f"director-wait-timeout:{group_id}",
            )

    def _hold_director_wait_batch(
        self,
        group_id: str,
        batch: tuple[InboundMessage, ...],
    ) -> None:
        """Hold a ``director_wait`` batch for at-most-once continuation or timeout."""
        if self._closed or not batch or self._is_group_muted(group_id):
            return
        self._cancel_director_wait_timer(group_id, clear_held=False)
        state = self._director_states.setdefault(group_id, _DirectorGroupState())
        state.held_batch = batch
        state.wait_timeout_due = False
        if not self._director_queues.get(group_id):
            self._ensure_director_wait_timer(group_id)

    async def _director_wait_timeout_task(
        self,
        group_id: str,
        timeout_sec: float,
    ) -> None:
        current = asyncio.current_task()
        try:
            if timeout_sec > 0.0:
                await self._sleep_fn(timeout_sec)
            if self._closed:
                return
            state = self._director_states.get(group_id)
            if state is None or not state.held_batch:
                return
            if self._director_queues.get(group_id):
                return
            if self._is_group_muted(group_id):
                state.held_batch = ()
                return
            state.wait_timeout_due = True
            w = self._director_workers.get(group_id)
            if w is None or w.done():
                self._director_workers[group_id] = asyncio.create_task(
                    self._director_group_worker(group_id),
                    name=f"director-group:{group_id}",
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Unhandled Director wait-timeout error (group=%s).", group_id
            )
        finally:
            state = self._director_states.get(group_id)
            if state is not None and state.held_wait_timer is current:
                state.held_wait_timer = None
            self._cleanup_director_state_if_idle(group_id)

    async def _submit_director_group_message(self, msg: InboundMessage) -> None:
        """Enqueue a persisted group message into its per-group Director queue."""
        assert msg.group_id is not None
        gid = msg.group_id
        if self._is_group_muted(gid):
            self._cancel_director_wait_timer(gid, clear_held=True)
            muted_dec = GateDecision(
                f"group:{gid}",
                gid,
                msg.user_id,
                msg.self_id,
                msg.message_id,
                (msg,),
                msg.is_mentioned_bot,
                False,
                False,
                "default",
                "filtered_group_muted",
            )
            await self._emit_director_trace(
                decision=muted_dec,
                director_payload=None,
                skip_reason="filtered_group_muted",
            )
            return
        state = self._director_states.setdefault(gid, _DirectorGroupState())
        q = self._director_queues.setdefault(gid, [])
        now = self._clock_fn()
        if self._gate is not None and self._gate.is_fast_continuation(
            gid,
            msg.user_id,
            now=now,
            post_reply_fast_messages=self._config.director.post_reply_fast_messages,
        ):
            state.pending_fast_cont_ids.add(int(msg.db_id))
        incoming_lane, cold_block_end = self._classify_director_lane(msg, now=now)
        if self._gate is not None:
            self._gate.note_group_inbound(gid)
        was_empty = not q
        q.append(msg)
        (
            debounce_enabled,
            cfg_fast,
            cfg_slow,
            cfg_cold,
            max_batch_messages,
        ) = self._resolve_director_lane_windows()
        (
            state.lane,
            state.first_arrival,
            state.deadline,
            state.max_deadline,
        ) = advance_director_deadline(
            arr_ts=now,
            incoming_lane=incoming_lane,
            cold_block_end=cold_block_end,
            pending_count_after_append=len(q),
            cur_lane=None if was_empty else state.lane,
            cur_first_arrival=None if was_empty else state.first_arrival,
            cur_deadline=None if was_empty else state.deadline,
            cur_max_deadline=None if was_empty else state.max_deadline,
            cfg_fast=cfg_fast,
            cfg_slow=cfg_slow,
            cfg_cold=cfg_cold,
            max_batch_messages=max_batch_messages,
            debounce_enabled=debounce_enabled,
        )
        state.wake_event.set()
        self._cancel_director_wait_timer(gid, clear_held=False)
        w = self._director_workers.get(gid)
        if w is None or w.done():
            self._director_workers[gid] = asyncio.create_task(
                self._director_group_worker(gid), name=f"director-group:{gid}"
            )

    async def _director_group_worker(self, group_id: str) -> None:
        """Per-group serial loop draining sliding-debounced batches into Director."""
        try:
            while not self._closed:
                state = self._director_states.setdefault(
                    group_id, _DirectorGroupState()
                )
                q = self._director_queues.get(group_id)
                if q:
                    if (
                        self._config.director.natural_batch_debounce_sec > 0.0
                        and state.first_arrival is not None
                    ):
                        slept_until = state.first_arrival
                        while not self._closed and (
                            q := self._director_queues.get(group_id)
                        ):
                            state.wake_event.clear()
                            now = self._clock_fn()
                            effective_now = max(now, slept_until)
                            target = state.deadline
                            if target is None:
                                break
                            remaining = target - effective_now
                            if remaining <= 0.0:
                                break
                            sleep_task = asyncio.create_task(self._sleep_fn(remaining))
                            wake_task = asyncio.create_task(state.wake_event.wait())
                            try:
                                done, _ = await asyncio.wait(
                                    {sleep_task, wake_task},
                                    return_when=asyncio.FIRST_COMPLETED,
                                )
                            finally:
                                for task in (sleep_task, wake_task):
                                    if not task.done():
                                        task.cancel()
                                await asyncio.gather(
                                    sleep_task, wake_task, return_exceptions=True
                                )
                            if sleep_task in done and not sleep_task.cancelled():
                                slept_until = max(slept_until, target)
                    if self._closed:
                        return
                    if not (q := self._director_queues.get(group_id)):
                        state.pending_fast_cont_ids.clear()
                        state.first_arrival = None
                        state.deadline = None
                        state.max_deadline = None
                        state.lane = "slow"
                        if state.held_batch:
                            if state.wait_timeout_due:
                                continue
                            self._ensure_director_wait_timer(group_id)
                        return
                    incoming = tuple(q)
                    q.clear()
                    enqueued_fast_ids: set[int] | None = set(
                        state.pending_fast_cont_ids
                    )
                    state.pending_fast_cont_ids.clear()
                    state.first_arrival = None
                    state.deadline = None
                    state.max_deadline = None
                    state.lane = "slow"

                    wait_context: str | None = None
                    fresh_observe_ids: set[int]
                    if state.held_batch:
                        self._cancel_director_wait_timer(group_id, clear_held=False)
                        held = state.held_batch
                        state.held_batch = ()
                        held_ids = {int(m.db_id) for m in held}
                        fresh_observe_ids = {
                            int(m.db_id)
                            for m in incoming
                            if int(m.db_id) not in held_ids
                        }
                        batch = _merge_director_batches(held, incoming)
                        wait_context = "resumed"
                    else:
                        batch = incoming
                        fresh_observe_ids = {int(m.db_id) for m in incoming}
                elif state.wait_timeout_due and state.held_batch:
                    batch = state.held_batch
                    state.held_batch = ()
                    state.wait_timeout_due = False
                    wait_context = "timeout"
                    fresh_observe_ids = set()
                    enqueued_fast_ids = None
                else:
                    return

                try:
                    batch = await self._wait_and_refresh_batch_vision(
                        f"group:{group_id}", batch
                    )
                    kept_batch: list[InboundMessage] = []
                    for msg_item in batch:
                        if not await self._is_message_recalled(
                            group_id=group_id,
                            db_id=msg_item.db_id,
                            platform_message_id=msg_item.message_id,
                        ):
                            kept_batch.append(msg_item)
                    if not kept_batch:
                        continue
                    batch = tuple(kept_batch)
                    enqueued_fast_cont: bool | None = (
                        any(int(m.db_id) in enqueued_fast_ids for m in batch)
                        if enqueued_fast_ids is not None
                        else None
                    )
                    if fresh_observe_ids:
                        observe_batch = tuple(
                            m for m in batch if int(m.db_id) in fresh_observe_ids
                        )
                        if observe_batch:
                            self._schedule_inbound_sticker_observations(
                                group_id, observe_batch
                            )
                    async with self.get_session_lock(f"group:{group_id}"):
                        should_hold = await self._process_director_batch(
                            group_id,
                            batch,
                            wait_context=wait_context,
                            enqueued_fast_cont=enqueued_fast_cont,
                        )
                    if should_hold and wait_context is None:
                        self._hold_director_wait_batch(group_id, batch)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "Unhandled Director batch error (group=%s).", group_id
                    )
        finally:
            if self._director_workers.get(group_id) is asyncio.current_task():
                self._director_workers.pop(group_id, None)
            if not self._director_queues.get(group_id):
                self._director_queues.pop(group_id, None)
            self._cleanup_director_state_if_idle(group_id)

    def _schedule_inbound_sticker_observations(
        self,
        group_id: str,
        batch: tuple[InboundMessage, ...],
    ) -> None:
        """Fire-and-forget Track 2 social-consensus observation for group stickers."""
        if (
            self._closed
            or self._sticker_collector is None
            or self._message_store is None
            or not batch
            or not self._config.stickers.enabled
        ):
            return
        gid = str(group_id or "").strip()
        if not gid or not self._config.access.is_session_allowed(f"group:{gid}"):
            return

        async def _observe() -> None:
            if self._sticker_collector is None or self._message_store is None:
                return
            try:
                rows_by_id = await self._message_store.get_messages_by_ids(
                    [int(m.db_id) for m in batch]
                )
                candidate_uids = list(
                    dict.fromkeys(
                        str(m.user_id or "").strip()
                        for m in batch
                        if str(m.user_id or "").strip()
                    )
                )
                bot_flags: dict[str, bool] = {}
                if candidate_uids and self._memory_store is not None:
                    bot_flags = await self._memory_store.get_user_bot_flags(
                        candidate_uids
                    )
                for msg in batch:
                    uid = str(msg.user_id or "").strip()
                    sid = str(msg.self_id or "").strip()
                    if not uid or (sid and uid == sid) or bot_flags.get(uid, False):
                        continue
                    row = rows_by_id.get(int(msg.db_id))
                    if row is None or getattr(row, "recalled", False):
                        continue
                    for item in getattr(row, "media", None) or ():
                        if not isinstance(item, Mapping):
                            continue
                        sha = str(item.get("sha256") or "").strip().lower()
                        if len(sha) != 64:
                            continue
                        await self._sticker_collector.observe_inbound_sticker(
                            group_id=gid,
                            speaker_id=uid,
                            sha256=sha,
                            kind=str(item.get("kind") or ""),
                            category=str(item.get("category") or ""),
                            caption=str(item.get("caption") or ""),
                            ocr_text=str(item.get("ocr_text") or ""),
                            now=int(msg.timestamp) if msg.timestamp else None,
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug(
                    "Background sticker observation failed (group=%s): %s",
                    gid,
                    exc,
                )

        task = asyncio.create_task(_observe(), name=f"spectra-sticker-observe-{gid}")
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _prepare_private_batch(
        self,
        session_key: str,
        batch: tuple[InboundMessage, ...],
    ) -> tuple[InboundMessage, ...]:
        """Await bounded vision refresh and exclude recalled private messages."""
        refreshed = await self._wait_and_refresh_batch_vision(session_key, batch)
        kept: list[InboundMessage] = []
        for msg_item in refreshed:
            if not await self._is_message_recalled(
                group_id=msg_item.group_id,
                db_id=msg_item.db_id,
                platform_message_id=msg_item.message_id,
            ):
                kept.append(msg_item)
        return tuple(kept)

    async def _wait_and_refresh_batch_vision(
        self,
        session_key: str,
        batch: tuple[InboundMessage, ...],
    ) -> tuple[InboundMessage, ...]:
        """Await bounded in-flight session vision tasks and refresh batch from DB."""
        if not batch or self._adapter is None:
            return batch
        wait_fn = getattr(self._adapter, "wait_session_vision", None)
        if not callable(wait_fn):
            return batch
        batch_max_id = max(int(m.db_id) for m in batch)
        await wait_fn(
            session_key,
            up_to_msg_id=batch_max_id,
            timeout_sec=self._vision_wait_timeout_sec,
        )
        if self._message_store is None:
            return batch
        rows_by_id = await self._message_store.get_messages_by_ids(
            [m.db_id for m in batch]
        )
        pop_calls_fn = getattr(self._adapter, "pop_vision_call_ids", None)
        pop_stk_fn = getattr(self._adapter, "pop_pure_sticker_override", None)
        refreshed: list[InboundMessage] = []
        for msg in batch:
            rec = rows_by_id.get(msg.db_id)
            new_content = rec.content if rec is not None else msg.content
            if VISION_PENDING_IMAGE_TAG in new_content:
                new_content = new_content.replace(VISION_PENDING_IMAGE_TAG, "[图片]")
            if VISION_PENDING_STICKER_TAG in new_content:
                new_content = new_content.replace(
                    VISION_PENDING_STICKER_TAG, "[表情包]"
                )
            extra_calls = (
                tuple(pop_calls_fn(msg.db_id)) if callable(pop_calls_fn) else ()
            )
            merged_calls = (
                tuple(dict.fromkeys((*msg.vision_call_ids, *extra_calls)))
                if extra_calls
                else msg.vision_call_ids
            )
            stk_override = pop_stk_fn(msg.db_id) if callable(pop_stk_fn) else None
            new_pure_stk = (
                bool(stk_override) if stk_override is not None else msg.is_pure_sticker
            )
            if (
                new_content != msg.content
                or merged_calls != msg.vision_call_ids
                or new_pure_stk != msg.is_pure_sticker
            ):
                refreshed.append(
                    replace(
                        msg,
                        content=new_content,
                        is_pure_sticker=new_pure_stk,
                        vision_call_ids=merged_calls,
                    )
                )
            else:
                refreshed.append(msg)
        return tuple(refreshed)

    async def process_director_batch(
        self,
        group_id: str,
        batch: tuple[InboundMessage, ...],
        *,
        wait_context: str | None = None,
        stage_flags_out: dict[str, bool] | None = None,
        enqueued_fast_cont: bool | None = None,
    ) -> bool:
        """Process one group Director batch under the per-group session lock."""
        async with self.get_session_lock(f"group:{group_id}"):
            return await self._process_director_batch(
                group_id,
                batch,
                wait_context=wait_context,
                stage_flags_out=stage_flags_out,
                enqueued_fast_cont=enqueued_fast_cont,
            )

    async def drain_consolidator(self) -> None:
        """Await all in-flight topic/episode consolidation and background tasks."""
        if self._consolidator is not None:
            await self._consolidator.flush()
        while self._bg_tasks:
            pending = list(self._bg_tasks)
            await asyncio.gather(*pending, return_exceptions=True)

    async def _process_director_batch(
        self,
        group_id: str,
        batch: tuple[InboundMessage, ...],
        *,
        wait_context: str | None = None,
        stage_flags_out: dict[str, bool] | None = None,
        enqueued_fast_cont: bool | None = None,
    ) -> bool:
        """Run Director evaluation, topic CRUD, hippocampus dispatch, and Speaker."""
        trace_id = new_trace_id()
        session_key = f"group:{group_id}"
        self._attach_batch_vision_calls(batch, trace_id, session_key)
        with model_call_scope(trace_id=trace_id, session_key=session_key):
            return await self._process_director_batch_body(
                group_id,
                batch,
                trace_id=trace_id,
                wait_context=wait_context,
                stage_flags_out=stage_flags_out,
                enqueued_fast_cont=enqueued_fast_cont,
            )

    async def _resolve_director_history_rows(
        self,
        *,
        group_id: str,
        session_key: str,
        batch_min_id: int,
        batch_ts: int,
        batch_len: int,
        active_topics: Sequence[Any],
        sleep_wakeup_ts: int | None = None,
    ) -> list[MessageRecord]:
        """Maintain a Prefix-Cache-friendly 60->20 fixed-anchor Stage-2 window."""
        assert self._message_store is not None
        assert self._session_store is not None
        if batch_min_id <= 1:
            return []

        sess_cfg = self._config.session
        hard_sec = sess_cfg.group_idle_reset_hard_hours * 3600.0
        no_active_sec = sess_cfg.group_idle_reset_no_active_hours * 3600.0
        wake_ts: int | None = (
            int(sleep_wakeup_ts)
            if sleep_wakeup_ts is not None
            and int(sleep_wakeup_ts) > 0
            and batch_ts >= int(sleep_wakeup_ts)
            else None
        )

        anchor = self._director_window_start_id.get(group_id)
        if anchor is None:
            session = await self._session_store.get_or_create(session_key)
            recent = await self._message_store.get_group_messages(
                group_id,
                limit=_DIRECTOR_HISTORY_KEEP_MESSAGES,
                before_id=batch_min_id,
                include_dry_run=self._is_dry_run(group_id),
            )
            prior = [
                r
                for r in recent
                if r.id < batch_min_id
                and (session.window_start_id <= 0 or r.id >= session.window_start_id)
                and (wake_ts is None or r.created_at >= wake_ts)
            ][-_DIRECTOR_HISTORY_KEEP_MESSAGES:]
            if prior:
                gap = max(0, batch_ts - prior[-1].created_at)
                if gap >= hard_sec or (not active_topics and gap >= no_active_sec):
                    self._director_window_start_id[group_id] = batch_min_id
                    return []
                self._director_window_start_id[group_id] = max(
                    session.window_start_id, prior[0].id
                )
            elif wake_ts is not None:
                self._director_window_start_id[group_id] = batch_min_id
            return prior

        if anchor >= batch_min_id:
            return []
        rows = await self._message_store.get_messages_in_range(
            group_id=group_id,
            user_id="",
            start_id=anchor,
            end_id=batch_min_id - 1,
            include_dry_run=self._is_dry_run(group_id),
        )
        if wake_ts is not None and any(r.created_at < wake_ts for r in rows):
            rows = [r for r in rows if r.created_at >= wake_ts]
            self._director_window_start_id[group_id] = (
                rows[0].id if rows else batch_min_id
            )
        if not rows:
            return []
        gap = max(0, batch_ts - rows[-1].created_at)
        if gap >= hard_sec or (not active_topics and gap >= no_active_sec):
            self._director_window_start_id[group_id] = batch_min_id
            return []
        if len(rows) > _DIRECTOR_HISTORY_MAX_MESSAGES:
            rows = rows[-_DIRECTOR_HISTORY_KEEP_MESSAGES:]
            self._director_window_start_id[group_id] = rows[0].id
        return rows

    async def _count_intervening_other_messages(
        self,
        group_id: str,
        *,
        last_bot_db_id: int | None,
        target_db_id: int,
        target_user_id: str,
        self_id: str,
    ) -> int | None:
        """Count other-sender user messages strictly between bot reply and target."""
        if (
            self._message_store is None
            or last_bot_db_id is None
            or target_db_id <= last_bot_db_id
        ):
            return None
        between = await self._message_store.get_group_messages(
            group_id,
            limit=50,
            after_id=last_bot_db_id,
            before_id=target_db_id,
            include_dry_run=self._is_dry_run(group_id),
        )
        target_uid = str(target_user_id).strip()
        bot_uid = str(self_id).strip()
        return sum(
            1
            for r in between
            if r.role == "user" and str(r.user_id).strip() not in {target_uid, bot_uid}
        )

    async def _evaluate_auto_quote_intervening(
        self,
        group_id: str,
        *,
        target_db_id: int,
        target_user_id: str | None,
        include_dry_run: bool,
        quote_threshold: int,
        exclude_db_id: int | None = None,
        page_size: int = 100,
        max_pages: int = 10,
    ) -> tuple[bool, int, str | None]:
        """Evaluate non-tail auto-quote rules strictly after ``target_db_id``.

        Triggers auto-quote when any of the following holds for non-recalled,
        non-pure-sticker messages strictly after ``target_db_id``:
        1. Another sender (including external bots or assistant) sent >= 1 message.
        2. Same sender sent >= 1 non-sticker rich-media message.
        3. Same sender sent >= 3 plain-text messages.
        4. Total effective intervening messages > ``quote_threshold`` (fallback).
        """
        if self._message_store is None or target_db_id <= 0 or quote_threshold <= 0:
            return False, 0, None
        target_uid = str(target_user_id or "").strip()
        cursor = target_db_id
        total_effective = 0
        other_sender_count = 0
        same_sender_rich_media_count = 0
        same_sender_text_count = 0
        limit = max(1, int(page_size))
        for _ in range(max(1, int(max_pages))):
            rows = await self._message_store.get_group_messages(
                group_id,
                limit=limit,
                after_id=cursor,
                include_dry_run=include_dry_run,
                include_recalled=False,
            )
            if not rows:
                break
            for r in rows:
                if (
                    exclude_db_id is not None and r.id == exclude_db_id
                ) or is_pure_sticker_content(r.content, r.media):
                    continue
                total_effective += 1
                is_same_sender = (
                    r.role == "user"
                    and bool(target_uid)
                    and str(r.user_id or "").strip() == target_uid
                )
                if not is_same_sender:
                    other_sender_count += 1
                elif _is_rich_media_record(r.content, r.media):
                    same_sender_rich_media_count += 1
                else:
                    same_sender_text_count += 1
            if len(rows) < limit:
                break
            cursor = rows[-1].id

        if other_sender_count >= 1:
            return True, total_effective, "other_sender_intervened"
        if same_sender_rich_media_count >= 1:
            return True, total_effective, "same_sender_rich_media"
        if same_sender_text_count >= 3:
            return True, total_effective, "same_sender_text_burst"
        if total_effective > quote_threshold:
            return True, total_effective, "intervening_threshold"
        return False, total_effective, None

    async def _has_external_bot_replied_after_target(
        self,
        group_id: str,
        *,
        batch: Sequence[InboundMessage],
        target_msg: InboundMessage,
        up_to_id: int,
        bot_flags: Mapping[str, bool],
        is_dry_run: bool,
    ) -> bool:
        """Return ``True`` if a confirmed external bot already replied after target."""
        if self._message_store is None or target_msg.db_id <= 0:
            return False
        if up_to_id <= target_msg.db_id:
            return False

        self_id = str(target_msg.self_id or "").strip()
        target_pid = str(target_msg.message_id or "").strip()
        target_ts = int(target_msg.timestamp)
        if not target_pid or target_ts <= 0:
            trec = await self._message_store.get_message(target_msg.db_id)
            if trec is not None:
                if not target_pid:
                    target_pid = str(trec.platform_message_id or "").strip()
                if target_ts <= 0:
                    target_ts = int(trec.created_at)

        db_rows = await self._message_store.get_group_messages(
            group_id,
            limit=50,
            after_id=target_msg.db_id,
            before_id=up_to_id + 1,
            include_dry_run=is_dry_run,
            include_recalled=False,
        )
        # Merge DB rows and batch messages strictly in (target_db_id, up_to_id].
        # Tuple fields: (role, user_id, reply_to_message_id, created_at)
        candidates: dict[int, tuple[str, str, str, int]] = {}
        for r in db_rows:
            if target_msg.db_id < r.id <= up_to_id:
                candidates[r.id] = (
                    r.role,
                    str(r.user_id or "").strip(),
                    str(r.reply_to_message_id or "").strip(),
                    int(r.created_at),
                )
        for m in batch:
            if target_msg.db_id < m.db_id <= up_to_id and m.db_id not in candidates:
                candidates[m.db_id] = (
                    "user",
                    str(m.user_id or "").strip(),
                    str(m.reply_to_message_id or "").strip(),
                    int(m.timestamp),
                )
        if not candidates:
            return False

        resolved_flags = dict(bot_flags)
        missing_uids = [
            uid
            for role, uid, _, _ in candidates.values()
            if role == "user" and uid and uid != self_id and uid not in resolved_flags
        ]
        if missing_uids and self._memory_store is not None:
            resolved_flags.update(
                await self._memory_store.get_user_bot_flags(missing_uids)
            )

        for idx, (_, (role, uid, reply_to_pid, cand_ts)) in enumerate(
            sorted(candidates.items(), key=lambda kv: kv[0])
        ):
            if role != "user" or not uid or uid == self_id:
                continue
            if not resolved_flags.get(uid, False):
                continue
            if target_pid and reply_to_pid and reply_to_pid == target_pid:
                return True
            if (
                (not reply_to_pid or not target_pid)
                and idx <= 2
                and 0 <= (cand_ts - target_ts) <= 60
            ):
                return True
        return False

    async def _process_director_batch_body(
        self,
        group_id: str,
        batch: tuple[InboundMessage, ...],
        *,
        trace_id: str,
        wait_context: str | None = None,
        stage_flags_out: dict[str, bool] | None = None,
        enqueued_fast_cont: bool | None = None,
    ) -> bool:
        assert self._topic_store is not None
        assert self._director_client is not None
        assert self._message_store is not None
        assert self._session_store is not None
        assert self._persona_store is not None
        assert self._gate is not None

        started = self._clock_fn()
        session_key = f"group:{group_id}"
        batch_mentioned = any(m.is_mentioned_bot for m in batch)
        batch_ts = max(int(m.timestamp) for m in batch)
        batch_min_id = min(int(m.db_id) for m in batch)
        batch_max_id = max(int(m.db_id) for m in batch)
        batch_id_set = {int(m.db_id) for m in batch}

        target, affinity = await self._gate._select_target_and_affinity(
            group_id, batch, batch_mentioned
        )

        def _mk_dec(
            msg: InboundMessage,
            should_reply: bool,
            reason: str,
            effort: Any = "default",
            latency_ms: float = 0.0,
            *,
            shadow: bool = False,
        ) -> GateDecision:
            return GateDecision(
                session_key,
                group_id,
                msg.user_id,
                msg.self_id,
                msg.message_id,
                batch,
                batch_mentioned,
                should_reply,
                shadow,
                effort,
                reason,
                decision_latency_ms=latency_ms,
                trace_id=trace_id,
            )

        if self._is_sleep_blocked(group_id, target.user_id):
            lat = max(0.0, (self._clock_fn() - started) * 1000.0)
            await self._emit_director_trace(
                decision=_mk_dec(target, False, "filtered_sleep", latency_ms=lat),
                director_payload=None,
                skip_reason="filtered_sleep",
            )
            return False

        if self._is_group_muted(group_id):
            lat = max(0.0, (self._clock_fn() - started) * 1000.0)
            await self._emit_director_trace(
                decision=_mk_dec(target, False, "filtered_group_muted", latency_ms=lat),
                director_payload=None,
                skip_reason="filtered_group_muted",
            )
            return False

        cfg = self._config.director
        sess_cfg = self._config.session
        first_batch_ts = min(int(m.timestamp) for m in batch)
        topic_expire_sec: int | None = (
            int(round(sess_cfg.group_idle_reset_no_active_hours * 3600.0))
            if sess_cfg.group_idle_reset_no_active_hours > 0
            else None
        )
        current_seq = await self._topic_store.get_current_group_seq(group_id)
        entry_archived = await self._topic_store.expire_stale_topics(
            session_key,
            current_seq,
            expire_after=cfg.topic_expire_messages,
            expire_after_sec=topic_expire_sec,
            max_active=cfg.max_active_topics,
            now=batch_ts,
        )
        for archived in entry_archived:
            if not archived.consolidated:
                self._dispatch_topic_consolidation(archived)
        active_topics = await self._topic_store.list_active_topics(session_key)

        sleep_wakeup_ts = (
            self._last_completed_sleep_end_ts(batch_ts) if batch_ts > 0 else None
        )
        session_rec = await self._session_store.get_or_create(session_key, now=batch_ts)
        prev_rows = await self._message_store.get_group_messages(
            group_id,
            limit=1,
            before_id=batch_min_id,
            include_dry_run=self._is_dry_run(group_id),
        )
        prev_ts = prev_rows[-1].created_at if prev_rows else session_rec.last_message_at
        idle_reset_triggered = False
        if (
            prev_ts > 0
            and session_rec.window_start_id < batch_min_id
            and (sleep_wakeup_ts is None or prev_ts >= sleep_wakeup_ts)
        ):
            idle_sec = max(0, first_batch_ts - prev_ts)
            hard_sec = sess_cfg.group_idle_reset_hard_hours * 3600.0
            no_active_sec = sess_cfg.group_idle_reset_no_active_hours * 3600.0
            idle_reason: str | None = None
            if idle_sec >= hard_sec:
                idle_reason = "idle_hard"
            elif idle_sec >= no_active_sec and not active_topics:
                idle_reason = "idle_no_active"
            if idle_reason is not None:
                idle_reset_triggered = True
                self._director_window_start_id[group_id] = batch_min_id
                self._gate.clear_group_continuation(group_id)
                enqueued_fast_cont = False
                await self._session_store.apply_group_idle_reset(
                    session_key=session_key,
                    window_start_id=batch_min_id,
                    reason=idle_reason,
                    active_topics=active_topics,
                    now=batch_ts,
                )
                if self._pending_group_idle_reset.get(group_id) != "idle_hard":
                    self._pending_group_idle_reset[group_id] = idle_reason

        if batch and all(_is_msg_at_other_only(m) for m in batch):
            lat = max(0.0, (self._clock_fn() - started) * 1000.0)
            await self._emit_director_trace(
                decision=_mk_dec(target, False, "filtered_at_other", latency_ms=lat),
                director_payload=None,
                skip_reason="filtered_at_other",
            )
            return False

        now_clock = self._clock_fn()
        batch_mentions_bot_name = any(
            message_mentions_bot_name(
                m.content,
                bot_name=self._config.napcat.bot_name,
                bot_aliases=self._config.napcat.bot_aliases,
                starts_with_at_other=m.starts_with_at_other,
            )
            for m in batch
        )
        batch_is_fast_cont = (
            False
            if idle_reset_triggered
            else (
                bool(enqueued_fast_cont)
                or any(
                    self._gate.is_fast_continuation(
                        group_id,
                        m.user_id,
                        now=now_clock,
                        post_reply_fast_messages=cfg.post_reply_fast_messages,
                        already_counted=len(batch),
                    )
                    for m in batch
                )
            )
        )
        if (
            cfg.low_signal_skip_enabled
            and wait_context is None
            and not batch_mentioned
            and not batch_mentions_bot_name
            and not batch_is_fast_cont
            and batch
            and not _contains_refusal_keyword(batch, self._config.gate.refusal_keywords)
            and all(
                is_low_signal_message(
                    m.content,
                    is_pure_sticker=m.is_pure_sticker,
                    max_chars=cfg.low_signal_max_chars,
                )
                for m in batch
            )
        ):
            lat = max(0.0, (self._clock_fn() - started) * 1000.0)
            await self._emit_director_trace(
                decision=_mk_dec(target, False, "skipped_low_signal", latency_ms=lat),
                director_payload=None,
                skip_reason="skipped_low_signal",
            )
            return False

        is_cold_no_reply = (
            not batch_mentioned
            and not batch_mentions_bot_name
            and not batch_is_fast_cont
            and self._gate.initiation_block_until(
                group_id,
                now=now_clock,
                dry_run=self._is_dry_run(group_id),
                include_shadow_backoff=False,
            )
            is not None
        )

        persona = await self._persona_store.resolve_effective_persona(
            group_id=group_id,
            user_id=target.user_id,
            default_persona_id=self._config.session.default_persona_id,
        )
        persona_card = self._render_identity_text(
            persona.director_persona_card.strip()
            or cfg.persona_card.strip()
            or DEFAULT_DIRECTOR_PERSONA_CARD
        )
        group_profile = ""
        matched_jargon: list[dict[str, str]] = []
        recalled_memories: list[str] = []
        recalled_memory_hits: list[MemorySearchHit] = []
        kb_recall: KBRecallResult | None = None
        kb_topic_key = ""
        focus_query_vec: bytes | None = None
        recall_query_embs: dict[str, Any] = {}
        q_txt = "\n".join(m.content for m in batch if m.content.strip())

        if self._config.memory.enabled and self._memory_store is not None:
            group_profile = await self._memory_store.render_group_profile(group_id)
            if (
                not is_cold_no_reply
                and cfg.recall_top_k > 0
                and self._config.embedding.is_configured
                and q_txt
            ):
                spk = list(
                    dict.fromkeys(u for m in batch if (u := str(m.user_id).strip()))
                )
                recall_queries = _select_recall_queries(target, batch)
                if recall_queries:
                    try:
                        query_embs = await self._memory_store.embed_query_texts(
                            recall_queries,
                            scene="embedding_memory",
                        )
                        if query_embs and query_embs[0] is not None:
                            focus_query_vec = getattr(query_embs[0], "blob", None)
                        merged_hits: dict[int, MemorySearchHit] = {}
                        for rq, q_emb in zip(recall_queries, query_embs, strict=True):
                            if q_emb is not None and (rq_key := rq.strip()):
                                recall_query_embs[rq_key] = q_emb
                            sub_hits = await self._memory_store.search_memories(
                                rq,
                                group_id=group_id,
                                active_speaker_ids=spk,
                                limit=cfg.recall_top_k,
                                now=batch_ts,
                                skip_rerank=True,
                                query_embedding=q_emb,
                                allow_embed_fetch=False,
                            )
                            for h in sub_hits:
                                prev = merged_hits.get(h.item.id)
                                if prev is None or _recall_hit_sort_key(
                                    h
                                ) > _recall_hit_sort_key(prev):
                                    merged_hits[h.item.id] = h
                        ranked_hits = sorted(
                            merged_hits.values(),
                            key=_recall_hit_sort_key,
                            reverse=True,
                        )[: cfg.recall_top_k]
                        recalled_memory_hits = list(ranked_hits)
                        recalled_memories = [
                            f"[{h.item.kind}] {h.item.content}" for h in ranked_hits
                        ]
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.warning(
                            "Director recall failed (group=%s).",
                            group_id,
                            exc_info=True,
                        )

        if (
            not is_cold_no_reply
            and self._kb is not None
            and self._config.kb.enabled
            and q_txt
        ):
            kb_topic_id: int | None = None
            if self._message_store is not None:
                try:
                    trec = await self._message_store.get_message(target.db_id)
                    if trec is not None and trec.topic_id is not None:
                        kb_topic_id = trec.topic_id
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.debug(
                        "Failed to resolve target topic_id for KB recall (group=%s).",
                        group_id,
                        exc_info=True,
                    )
            kb_topic_key = (
                f"{group_id}:{kb_topic_id}" if kb_topic_id is not None else ""
            )
            try:
                kb_recall = await self._kb.recall(
                    group_id,
                    q_txt,
                    topic_key=kb_topic_key,
                    user_id=str(target.user_id or ""),
                    query_embedding=focus_query_vec,
                    wrap_speaker_tag=False,
                    now=batch_ts,
                )
                matched_jargon = list(kb_recall.director_items)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "Director KB recall failed (group=%s).",
                    group_id,
                    exc_info=True,
                )
                kb_recall = None
                matched_jargon = []
        elif (
            not is_cold_no_reply
            and self._config.memory.enabled
            and self._memory_store is not None
            and q_txt
        ):
            jargon = await self._memory_store.match_jargon_in_text(group_id, q_txt)
            matched_jargon = [{"term": j.term, "meaning": j.meaning} for j in jargon]

        if batch_mentioned:
            batch_self_id = str(target.self_id or "").strip()
            bypass_replied_authors: dict[str, tuple[str, str, str]] = {}
            for m in batch:
                if m.message_id:
                    bypass_replied_authors[m.message_id] = (
                        "user",
                        str(m.user_id or ""),
                        str(m.sender_name or ""),
                    )
            missing_bypass_reply_ids = {
                m.reply_to_message_id
                for m in batch
                if m.reply_to_message_id
                and m.reply_to_message_id not in bypass_replied_authors
            }
            for pid in missing_bypass_reply_ids:
                ref_id = await self._message_store.resolve_platform_message_id(
                    platform_message_id=pid,
                    group_id=group_id,
                    user_id="",
                )
                if ref_id is not None:
                    ref_rec = await self._message_store.get_message(ref_id)
                    if ref_rec is not None:
                        bypass_replied_authors[pid] = (
                            ref_rec.role,
                            str(ref_rec.user_id or ""),
                            str(ref_rec.sender_name or ""),
                        )

            bypass_bot_uids: list[str] = []
            for m in batch:
                uid = str(m.user_id or "").strip()
                if uid and uid != batch_self_id:
                    bypass_bot_uids.append(uid)
            for ref_role, ref_uid, _ in bypass_replied_authors.values():
                if ref_role == "user":
                    uid = str(ref_uid or "").strip()
                    if uid and uid != batch_self_id:
                        bypass_bot_uids.append(uid)
            bypass_bot_flags: dict[str, bool] = (
                await self._memory_store.get_user_bot_flags(bypass_bot_uids)
                if self._memory_store is not None and bypass_bot_uids
                else {}
            )
            bypass_active_other_bots: list[str] = []
            bypass_active_other_bot_pairs: list[tuple[str, str]] = []
            bypass_seen_bot_names: set[str] = set()
            bypass_seen_bot_uids: set[str] = set()
            for m in batch:
                uid = str(m.user_id or "").strip()
                if uid and uid != batch_self_id and bypass_bot_flags.get(uid, False):
                    bname = str(m.sender_name or "").strip() or uid
                    if bname not in bypass_seen_bot_names:
                        bypass_seen_bot_names.add(bname)
                        bypass_active_other_bots.append(bname)
                    if uid not in bypass_seen_bot_uids:
                        bypass_seen_bot_uids.add(uid)
                        bypass_active_other_bot_pairs.append((uid, bname))
            for ref_role, ref_uid, ref_name in bypass_replied_authors.values():
                if ref_role == "user":
                    uid = str(ref_uid or "").strip()
                    if (
                        uid
                        and uid != batch_self_id
                        and bypass_bot_flags.get(uid, False)
                    ):
                        bname = str(ref_name or "").strip() or uid
                        if bname not in bypass_seen_bot_names:
                            bypass_seen_bot_names.add(bname)
                            bypass_active_other_bots.append(bname)
                        if uid not in bypass_seen_bot_uids:
                            bypass_seen_bot_uids.add(uid)
                            bypass_active_other_bot_pairs.append((uid, bname))

            target_msg = target
            if bypass_bot_flags.get(str(target_msg.user_id or "").strip(), False):
                human_mentioned_msgs = [
                    m
                    for m in batch
                    if m.is_mentioned_bot
                    and not bypass_bot_flags.get(str(m.user_id or "").strip(), False)
                ]
                if human_mentioned_msgs:
                    target_msg = human_mentioned_msgs[-1]

            target_is_bot = bool(
                bypass_bot_flags.get(str(target_msg.user_id or "").strip(), False)
            )
            target_reply_to_is_bot = False
            if target_msg.reply_to_message_id:
                ref_author = bypass_replied_authors.get(target_msg.reply_to_message_id)
                if (
                    ref_author is not None
                    and ref_author[0] == "user"
                    and bypass_bot_flags.get(str(ref_author[1] or "").strip(), False)
                ):
                    target_reply_to_is_bot = True
            target_aff = (
                affinity
                if target_msg.user_id == target.user_id
                else await self._resolve_user_affinity(target_msg.user_id)
            )
            is_dry_run = self._is_dry_run(group_id)
            reply_kind = self._gate.classify_group_reply_kind(
                group_id,
                batch_mentioned=True,
                is_to_self=True,
                target_user_id=target_msg.user_id,
                intervening_other_messages=None,
                mentions_bot_name=True,
            )
            guardrail_block: str | None = None
            if target_is_bot:
                (
                    last_ext_bot_reply_at,
                    last_reply_target_is_bot,
                ) = await self._session_store.get_ext_bot_reply_state(
                    group_id, is_dry_run=is_dry_run
                )
                anti_loop_win = float(
                    self._config.gate.external_bot_anti_loop_window_sec
                )
                if (
                    anti_loop_win > 0
                    and last_reply_target_is_bot
                    and last_ext_bot_reply_at > 0
                    and (batch_ts - last_ext_bot_reply_at) <= anti_loop_win
                ):
                    guardrail_block = "filtered_bot_loop"
            if guardrail_block is None:
                guardrail_block = self._gate.check_director_guardrails(
                    group_id,
                    batch,
                    batch_mentioned=True,
                    target_user_id=target_msg.user_id,
                    affinity=target_aff,
                    reply_kind=reply_kind,
                    recent_share_hit=False,
                )
            if guardrail_block is None:
                self._gate.record_group_engagement(group_id)
                self._gate.clear_group_drop_backoff(group_id, dry_run=is_dry_run)

            dir_res = DirectorResult(
                message_updates=[],
                decision=DirectorDecision(
                    action="reply",
                    target_msg_id=target_msg.db_id,
                    should_quote=False,
                    effort="default",
                    reason="bypass_mentioned",
                    addressee="to_self",
                ),
                latency_ms=0.0,
                degraded=False,
                model="",
            )
            director_payload = self._serialize_director_payload(
                dir_res, crud_res=None, recalled_memories=recalled_memories
            )
            director_payload["bypassed_director"] = True
            director_payload["reply_kind"] = reply_kind
            director_payload["would_backoff"] = False
            if target_is_bot:
                director_payload["target_is_bot"] = True
            if target_reply_to_is_bot:
                director_payload["reply_to_is_bot"] = True
            if bypass_active_other_bots:
                director_payload["active_other_bots"] = list(bypass_active_other_bots)
            if kb_recall is not None:
                director_payload["kb_layer_hits"] = dict(kb_recall.layer_hits)
                director_payload["kb_vector_shadow_trace"] = list(
                    kb_recall.vector_shadow_trace
                )
            dec_latency_ms = max(0.0, (self._clock_fn() - started) * 1000.0)
            if guardrail_block is not None:
                await self._emit_director_trace(
                    decision=_mk_dec(
                        target_msg,
                        False,
                        guardrail_block,
                        dir_res.decision.effort,
                        dec_latency_ms,
                    ),
                    director_payload=director_payload,
                    skip_reason=guardrail_block,
                    persona_id=persona.persona_id,
                    reply_kind=reply_kind,
                    would_backoff=False,
                )
                return False

            reply_dec = _mk_dec(
                target_msg,
                True,
                "director_mentioned",
                dir_res.decision.effort,
                dec_latency_ms,
            )
            if stage_flags_out is not None:
                stage_flags_out["speaker"] = True
            target_content_key = str(getattr(target_msg, "content", "") or "").strip()
            target_query_emb = recall_query_embs.get(target_content_key)
            await self._handle_trigger_locked(
                reply_dec,
                director_ctx={
                    "target_msg": target_msg,
                    "dir_res": dir_res,
                    "director_payload": director_payload,
                    "recalled_memories": recalled_memories,
                    "recalled_memory_hits": recalled_memory_hits,
                    "should_quote": False,
                    "reply_kind": reply_kind,
                    "would_backoff": False,
                    "kb_recall": kb_recall,
                    "focus_query_vec": target_query_emb,
                    "mentioned_other_names": [],
                    "active_other_bots": list(bypass_active_other_bots),
                    "active_other_bot_pairs": list(bypass_active_other_bot_pairs),
                    "target_is_bot": target_is_bot,
                },
            )
            return False

        history_rows = await self._resolve_director_history_rows(
            group_id=group_id,
            session_key=session_key,
            batch_min_id=batch_min_id,
            batch_ts=batch_ts,
            batch_len=len(batch),
            active_topics=active_topics,
            sleep_wakeup_ts=sleep_wakeup_ts,
        )
        history_id_set = {r.id for r in history_rows}
        unassigned_since_ts: int | None = None
        if batch_ts > 0:
            unassigned_since_ts = max(0, batch_ts - _DIRECTOR_UNASSIGNED_MAX_AGE_SEC)
            if sleep_wakeup_ts is not None:
                unassigned_since_ts = max(unassigned_since_ts, sleep_wakeup_ts)
        unassigned_fetch_limit = (
            cfg.unassigned_window_messages * 3
            if cfg.low_signal_skip_enabled
            else cfg.unassigned_window_messages
        )
        unassigned_rows = await self._topic_store.list_unassigned_messages(
            group_id,
            limit=unassigned_fetch_limit,
            before_id=batch_min_id,
            min_group_seq=(
                max(1, current_seq - cfg.topic_expire_messages)
                if current_seq > 0
                else None
            ),
            since_ts=unassigned_since_ts,
        )
        unassigned_prior = [
            r
            for r in unassigned_rows
            if r.id < batch_min_id
            and r.id not in batch_id_set
            and (
                not cfg.low_signal_skip_enabled
                or not is_low_signal_message(
                    r.content,
                    media=r.media,
                    max_chars=cfg.low_signal_max_chars,
                )
            )
        ][-cfg.unassigned_window_messages :]
        just_sent_rows: list[tuple[MessageRecord, str]] = []
        for r in await self._message_store.get_group_assistant_messages_after(
            group_id,
            after_id=batch_min_id,
            limit=10,
            include_dry_run=self._is_dry_run(group_id),
        ):
            if r.id in batch_id_set:
                continue
            rendered = render_assistant_history(r.content, r.media)
            if rendered:
                just_sent_rows.append((r, rendered))
        just_sent_self_replies = [
            {
                "id": r.id,
                "content": rendered,
                "note": "晚于整批" if r.id > batch_max_id else "穿插于本批",
            }
            for r, rendered in just_sent_rows
        ]
        unassigned_msg_ids = [r.id for r in unassigned_prior]
        for r, _ in just_sent_rows:
            if r.topic_id is None and r.id not in unassigned_msg_ids:
                unassigned_msg_ids.append(r.id)
        unassigned_older = [r for r in unassigned_prior if r.id not in history_id_set]

        # Fetch group_seq for pending batch messages from DB and compute identity flags.
        batch_self_id = str(target.self_id or "").strip()
        active_other_members = _collect_active_other_members(
            history_rows,
            batch,
            self_id=batch_self_id,
            bot_name=self._config.napcat.bot_name,
            bot_aliases=self._config.napcat.bot_aliases,
        )
        replied_authors: dict[str, tuple[str, str]] = {}
        platform_to_db_id: dict[str, int] = {}
        for r in history_rows:
            if r.platform_message_id:
                replied_authors[r.platform_message_id] = (r.role, str(r.user_id or ""))
                platform_to_db_id[r.platform_message_id] = r.id
        for m in batch:
            if m.message_id:
                replied_authors[m.message_id] = ("user", str(m.user_id or ""))
                platform_to_db_id[m.message_id] = m.db_id
        missing_reply_ids = {
            m.reply_to_message_id
            for m in batch
            if m.reply_to_message_id and m.reply_to_message_id not in replied_authors
        } | {
            r.reply_to_message_id
            for r in history_rows
            if r.reply_to_message_id
            and r.reply_to_message_id not in replied_authors
            and batch_ts > 0
            and 0 <= (batch_ts - int(r.created_at)) <= _AT_OTHER_WEAK_WINDOW_SEC
        }
        for pid in missing_reply_ids:
            ref_id = await self._message_store.resolve_platform_message_id(
                platform_message_id=pid,
                group_id=group_id,
                user_id="",
            )
            if ref_id is not None:
                platform_to_db_id[pid] = ref_id
                ref_rec = await self._message_store.get_message(ref_id)
                if ref_rec is not None:
                    replied_authors[pid] = (ref_rec.role, str(ref_rec.user_id or ""))

        bot_candidate_uids: list[str] = []
        for r in history_rows:
            if r.role == "user":
                uid = str(r.user_id or "").strip()
                if uid and uid != batch_self_id:
                    bot_candidate_uids.append(uid)
        for m in batch:
            uid = str(m.user_id or "").strip()
            if uid and uid != batch_self_id:
                bot_candidate_uids.append(uid)
        for ref_role, ref_uid in replied_authors.values():
            if ref_role == "user":
                uid = str(ref_uid or "").strip()
                if uid and uid != batch_self_id:
                    bot_candidate_uids.append(uid)
        bot_flags: dict[str, bool] = (
            await self._memory_store.get_user_bot_flags(bot_candidate_uids)
            if self._memory_store is not None and bot_candidate_uids
            else {}
        )
        active_other_bots: list[str] = []
        active_other_bot_pairs: list[tuple[str, str]] = []
        seen_bot_names: set[str] = set()
        seen_bot_uids: set[str] = set()
        for r in history_rows:
            if r.role == "user":
                uid = str(r.user_id or "").strip()
                if uid and uid != batch_self_id and bot_flags.get(uid, False):
                    bname = str(r.sender_name or "").strip() or uid
                    if bname not in seen_bot_names:
                        seen_bot_names.add(bname)
                        active_other_bots.append(bname)
                    if uid not in seen_bot_uids:
                        seen_bot_uids.add(uid)
                        active_other_bot_pairs.append((uid, bname))
        for m in batch:
            uid = str(m.user_id or "").strip()
            if uid and uid != batch_self_id and bot_flags.get(uid, False):
                bname = str(m.sender_name or "").strip() or uid
                if bname not in seen_bot_names:
                    seen_bot_names.add(bname)
                    active_other_bots.append(bname)
                if uid not in seen_bot_uids:
                    seen_bot_uids.add(uid)
                    active_other_bot_pairs.append((uid, bname))

        msg_at_other_followups = _compute_at_other_followups(
            history_rows,
            batch,
            self_id=batch_self_id,
            bot_name=self._config.napcat.bot_name,
            bot_aliases=self._config.napcat.bot_aliases,
            active_other_members=active_other_members,
            replied_authors=replied_authors,
        )
        msg_identity_flags: dict[int, tuple[bool, list[str]]] = {}
        msg_meta: dict[int, dict[str, Any]] = {}
        director_seen_image_hashes: dict[str, str] = {}
        director_history_payload: list[dict[str, Any]] = []
        for r in history_rows:
            if r.role == "assistant":
                h_content = render_assistant_history(r.content, r.media)
            elif r.media:
                h_content = format_content_with_duplicate_image_tags(
                    r.content,
                    r.media,
                    sender_name=r.sender_name,
                    seen_image_hashes=director_seen_image_hashes,
                )
            else:
                h_content = r.content
            director_history_payload.append(
                {
                    "id": r.id,
                    "role": r.role,
                    "user_id": r.user_id,
                    "sender_name": r.sender_name,
                    "sender_role": r.sender_role,
                    "content": h_content,
                    "created_at": r.created_at,
                }
            )
        pending_payload: list[dict[str, Any]] = []
        for m in batch:
            rec = await self._message_store.get_message(m.db_id)
            gseq = rec.group_seq if rec is not None else None
            msg_meta[m.db_id] = {
                "group_seq": gseq,
                "sender_name": m.sender_name,
                "is_bot": False,
            }
            m_mentions_bot, m_mentioned_others = _resolve_identity_mentions(
                str(m.content or ""),
                starts_with_at_other=bool(m.starts_with_at_other),
                is_mentioned_bot=bool(m.is_mentioned_bot),
                bot_name=self._config.napcat.bot_name,
                bot_aliases=self._config.napcat.bot_aliases,
                active_other_members=active_other_members,
                self_id=batch_self_id,
            )
            msg_identity_flags[m.db_id] = (m_mentions_bot, m_mentioned_others)
            pending_content = format_content_with_duplicate_image_tags(
                m.content,
                rec.media if rec is not None else (),
                sender_name=m.sender_name,
                seen_image_hashes=director_seen_image_hashes,
            )
            pending_item: dict[str, Any] = {
                "id": m.db_id,
                "sender_name": m.sender_name,
                "content": pending_content,
            }
            if m.is_mentioned_bot:
                pending_item["is_mentioned_bot"] = True
            if m.starts_with_at_other:
                pending_item["starts_with_at_other"] = True
            if m_mentions_bot:
                pending_item["mentions_bot_name"] = True
            if m_mentioned_others:
                pending_item["mentioned_other_names"] = m_mentioned_others
            if m.reply_to_message_id:
                reply_db_id = platform_to_db_id.get(m.reply_to_message_id)
                if reply_db_id is not None:
                    pending_item["reply_to"] = reply_db_id
            followup_info = msg_at_other_followups.get(m.db_id)
            if followup_info is not None:
                pending_item["continues_at_other"] = followup_info.target_name
                pending_item["continues_at_other_gap_sec"] = followup_info.gap_sec
            if bot_flags.get(str(m.user_id or "").strip(), False):
                pending_item["sender_is_bot"] = True
            if m.reply_to_message_id:
                ref_author = replied_authors.get(m.reply_to_message_id)
                if (
                    ref_author is not None
                    and ref_author[0] == "user"
                    and bot_flags.get(str(ref_author[1] or "").strip(), False)
                ):
                    pending_item["reply_to_is_bot"] = True
            pending_payload.append(pending_item)

        extra_context: dict[str, Any] | None = None
        if wait_context == "resumed":
            extra_context = {
                "wait_state": {
                    "status": "resumed_after_wait",
                    "note": (
                        "本批已将上一轮 wait 暂存消息与后续新消息合并；"
                        "最多只允许等待一次，请直接决定 reply 或 ignore，勿再 wait。"
                    ),
                }
            }
        elif wait_context == "timeout":
            extra_context = {
                "wait_state": {
                    "status": "wait_timeout",
                    "note": "已等待超时无后续补充，请直接 reply 或 ignore，勿再 wait。",
                }
            }

        if stage_flags_out is not None:
            stage_flags_out["director"] = True
        director_recalled_memories = [str(m)[:60] for m in recalled_memories[:2]]
        director_group_rhythm = _slim_director_group_rhythm(
            self._gate.get_group_rhythm(group_id, dry_run=self._is_dry_run(group_id))
        )
        with model_call_scope(persona_id=persona.persona_id):
            dir_res = await self._director_client.evaluate(
                persona_card=persona_card,
                group_profile=group_profile,
                history_messages=director_history_payload,
                active_topics=[
                    _build_director_active_topic(t, current_seq=current_seq)
                    for t in active_topics
                ],
                unassigned_msg_ids=unassigned_msg_ids,
                unassigned_messages=[
                    {
                        "id": r.id,
                        "sender_name": r.sender_name,
                        "content": r.content.replace(
                            VISION_PENDING_IMAGE_TAG, "[图片]"
                        ).replace(VISION_PENDING_STICKER_TAG, "[表情包]")[:60],
                    }
                    for r in unassigned_older
                ],
                matched_jargon=matched_jargon,
                recalled_memories=director_recalled_memories,
                group_rhythm=director_group_rhythm,
                pending_messages=pending_payload,
                just_sent_self_replies=just_sent_self_replies,
                active_other_members=active_other_members[-8:],
                active_other_bots=active_other_bots,
                extra_context=extra_context,
                session_key=f"spectra:director:{session_key}",
                tz=ZoneInfo(self._config.session.timezone),
                bot_name=self._config.napcat.bot_name,
                bot_aliases=self._config.napcat.bot_aliases,
                owner_ids=self._owner_ids(),
                bot_user_ids=frozenset(uid for uid, is_b in bot_flags.items() if is_b),
            )

        batch_by_id = {m.db_id: m for m in batch}
        explicit_target = (
            batch_by_id.get(dir_res.decision.target_msg_id)
            if dir_res.decision.target_msg_id is not None
            else None
        )

        def _is_strong_at_other_followup(msg: InboundMessage) -> bool:
            info = msg_at_other_followups.get(msg.db_id)
            return info is not None and info.is_strong

        if (
            batch_mentioned
            and explicit_target is not None
            and (
                _is_msg_at_other_only(explicit_target)
                or _is_strong_at_other_followup(explicit_target)
            )
        ):
            target_msg = target
        else:
            target_msg = explicit_target or target

        if batch_mentioned and bot_flags.get(
            str(target_msg.user_id or "").strip(), False
        ):
            human_mentioned_msgs = [
                m
                for m in batch
                if m.is_mentioned_bot
                and not bot_flags.get(str(m.user_id or "").strip(), False)
            ]
            if human_mentioned_msgs:
                target_msg = human_mentioned_msgs[-1]

        target_is_bot = bool(
            bot_flags.get(str(target_msg.user_id or "").strip(), False)
        )
        target_reply_to_is_bot = False
        if target_msg.reply_to_message_id:
            ref_author = replied_authors.get(target_msg.reply_to_message_id)
            if (
                ref_author is not None
                and ref_author[0] == "user"
                and bot_flags.get(str(ref_author[1] or "").strip(), False)
            ):
                target_reply_to_is_bot = True
        target_followup = msg_at_other_followups.get(target_msg.db_id)
        target_aff = (
            affinity
            if target_msg.user_id == target.user_id
            else await self._resolve_user_affinity(target_msg.user_id)
        )
        post_director_block: str | None = None
        if not dir_res.degraded and not batch_mentioned:
            if dir_res.decision.action == "reply":
                if _is_msg_at_other_only(target_msg):
                    post_director_block = "filtered_at_other"
                elif _is_strong_at_other_followup(target_msg):
                    post_director_block = "filtered_at_other_followup"
                elif dir_res.decision.addressee == "pair_private":
                    post_director_block = "filtered_pair_private"

            if post_director_block is None and dir_res.decision.addressee == "to_self":
                if explicit_target is not None:
                    if _is_msg_at_other_only(explicit_target):
                        post_director_block = "filtered_at_other"
                    elif _is_strong_at_other_followup(explicit_target):
                        post_director_block = "filtered_at_other_followup"
                else:
                    to_self_msgs = [
                        batch_by_id[u.msg_id]
                        for u in dir_res.message_updates
                        if u.addressee == "to_self" and u.msg_id in batch_by_id
                    ]
                    if to_self_msgs:
                        if all(_is_msg_at_other_only(m) for m in to_self_msgs):
                            target_msg = to_self_msgs[-1]
                            target_followup = msg_at_other_followups.get(
                                target_msg.db_id
                            )
                            post_director_block = "filtered_at_other"
                        elif all(
                            _is_msg_at_other_only(m) or _is_strong_at_other_followup(m)
                            for m in to_self_msgs
                        ):
                            target_msg = to_self_msgs[-1]
                            target_followup = msg_at_other_followups.get(
                                target_msg.db_id
                            )
                            post_director_block = "filtered_at_other_followup"
                    elif _is_msg_at_other_only(target_msg):
                        post_director_block = "filtered_at_other"
                    elif _is_strong_at_other_followup(target_msg):
                        post_director_block = "filtered_at_other_followup"

        is_dry_run = self._is_dry_run(group_id)
        reply_kind: ReplyKind | None = None
        would_backoff = False
        guardrail_block: str | None = None

        will_hold_wait = (
            not batch_mentioned
            and post_director_block is None
            and not dir_res.degraded
            and dir_res.decision.action == "wait"
            and wait_context is None
        )
        should_check_guardrail = post_director_block is None and (
            batch_mentioned
            or (not dir_res.degraded and dir_res.decision.action == "reply")
        )
        target_mentions_bot, target_mentioned_others = msg_identity_flags.get(
            target_msg.db_id, (False, [])
        )
        addressee_overridden = False
        if should_check_guardrail:
            raw_is_to_self = (
                not dir_res.degraded and dir_res.decision.addressee == "to_self"
            )
            if (
                raw_is_to_self
                and (target_mentioned_others or target_followup is not None)
                and not batch_mentioned
                and not target_mentions_bot
            ):
                is_to_self = False
                addressee_overridden = True
            else:
                is_to_self = raw_is_to_self
            intervening_count: int | None = None
            if not batch_mentioned and (is_to_self or target_mentions_bot):
                last_bot_db_id = self._gate.get_last_bot_reply_db_id(group_id)
                intervening_count = await self._count_intervening_other_messages(
                    group_id,
                    last_bot_db_id=last_bot_db_id,
                    target_db_id=target_msg.db_id,
                    target_user_id=target_msg.user_id,
                    self_id=target_msg.self_id,
                )
            reply_kind = self._gate.classify_group_reply_kind(
                group_id,
                batch_mentioned=batch_mentioned,
                is_to_self=is_to_self,
                target_user_id=target_msg.user_id,
                intervening_other_messages=intervening_count,
                mentions_bot_name=target_mentions_bot,
            )
            recent_share_hit = False
            if reply_kind == "initiation":
                recent_share_hit = await self._gate.has_recent_bot_share(
                    group_id,
                    now_ts=float(self._wall_clock_fn()),
                    include_dry_run=is_dry_run,
                )
                if is_dry_run or self._gate_shadow_backoff_only:
                    would_backoff = self._gate.would_unanswered_backoff(group_id)
            if target_is_bot:
                if reply_kind == "initiation":
                    guardrail_block = "filtered_external_bot_target"
                else:
                    (
                        last_ext_bot_reply_at,
                        last_reply_target_is_bot,
                    ) = await self._session_store.get_ext_bot_reply_state(
                        group_id, is_dry_run=is_dry_run
                    )
                    anti_loop_win = float(
                        self._config.gate.external_bot_anti_loop_window_sec
                    )
                    ext_bot_cd = float(
                        self._config.gate.external_bot_reply_cooldown_sec
                    )
                    if (
                        anti_loop_win > 0
                        and last_reply_target_is_bot
                        and last_ext_bot_reply_at > 0
                        and (batch_ts - last_ext_bot_reply_at) <= anti_loop_win
                    ):
                        guardrail_block = "filtered_bot_loop"
                    elif (
                        not batch_mentioned
                        and ext_bot_cd > 0
                        and last_ext_bot_reply_at > 0
                        and (batch_ts - last_ext_bot_reply_at) < ext_bot_cd
                    ):
                        guardrail_block = "filtered_external_bot_cooldown"
            if guardrail_block is None and reply_kind == "initiation":
                up_to_id = max(m.db_id for m in batch)
                if await self._has_external_bot_replied_after_target(
                    group_id,
                    batch=batch,
                    target_msg=target_msg,
                    up_to_id=up_to_id,
                    bot_flags=bot_flags,
                    is_dry_run=is_dry_run,
                ):
                    guardrail_block = "filtered_external_bot_replied"
            if guardrail_block is None and reply_kind == "initiation":
                target_rec = await self._message_store.get_message(target_msg.db_id)
                target_media = (
                    target_rec.media
                    if target_rec is not None and target_rec.media
                    else getattr(target_msg, "media", ())
                )
                target_shas = _extract_media_sha256s(target_media)
                target_text_for_check = (
                    target_rec.content
                    if target_rec is not None and target_rec.content
                    else target_msg.content
                )
                target_has_new_text = _has_meaningful_text_besides_media(
                    target_text_for_check
                )
                if self._gate.is_dropped_target(
                    group_id,
                    target_db_id=target_msg.db_id,
                    media_sha256s=target_shas,
                    has_new_text=target_has_new_text,
                    dry_run=is_dry_run,
                    now=now_clock,
                ):
                    guardrail_block = "filtered_dropped_target"
            if guardrail_block is None and reply_kind == "initiation":
                if self._gate.is_drop_backoff_active(
                    group_id,
                    target_user_id=target_msg.user_id,
                    dry_run=is_dry_run,
                    now=now_clock,
                ):
                    guardrail_block = "filtered_drop_backoff"
            if guardrail_block is None:
                guardrail_block = self._gate.check_director_guardrails(
                    group_id,
                    batch,
                    batch_mentioned=batch_mentioned,
                    target_user_id=target_msg.user_id,
                    affinity=target_aff,
                    reply_kind=reply_kind,
                    recent_share_hit=recent_share_hit,
                    now=now_clock if is_cold_no_reply else None,
                )
            if guardrail_block is None and (
                batch_mentioned or reply_kind == "continuation"
            ):
                self._gate.record_group_engagement(group_id)
                if batch_mentioned:
                    self._gate.clear_group_drop_backoff(group_id, dry_run=is_dry_run)
            if guardrail_block == "filtered_unanswered_backoff":
                would_backoff = True
        elif (
            post_director_block is None
            and not batch_mentioned
            and (dir_res.degraded or dir_res.decision.addressee != "pair_private")
        ):
            self._gate.observe_group_refusal(group_id, batch)
        crud_res: Any = None
        if not will_hold_wait:
            allowed_assign_ids = batch_id_set | {r.id for r in unassigned_prior}
            min_assign_seq = (
                max(1, current_seq - cfg.topic_expire_messages)
                if current_seq > 0
                else None
            )
            min_assign_ts = unassigned_since_ts
            crud_res = await self._topic_store.apply_director_updates(
                session_key,
                dir_res.message_updates,
                current_seq=current_seq,
                msg_meta=msg_meta,
                allowed_assign_msg_ids=allowed_assign_ids,
                min_assign_seq=min_assign_seq,
                min_assign_ts=min_assign_ts,
                expire_after=cfg.topic_expire_messages,
                expire_after_sec=topic_expire_sec,
                max_active=cfg.max_active_topics,
                promote_min_messages=cfg.topic_promote_min_messages,
                now=batch_ts,
            )
            for archived in crud_res.archived_topics:
                if not archived.consolidated:
                    self._dispatch_topic_consolidation(archived)
            # Refresh & hydrate Layer-2 KB sticky under the assigned target topic.
            if (
                kb_recall is not None
                and self._kb is not None
                and self._message_store is not None
            ):
                hit_ids = [
                    *kb_recall.layer_hits.get("l1", ()),
                    *kb_recall.layer_hits.get("l3", ()),
                ]
                try:
                    assigned_rec = await self._message_store.get_message(
                        target_msg.db_id
                    )
                    if assigned_rec is not None and assigned_rec.topic_id is not None:
                        resolved_topic_key = f"{group_id}:{assigned_rec.topic_id}"
                        if hit_ids:
                            self._kb.update_topic_sticky(
                                resolved_topic_key,
                                hit_ids,
                                now=batch_ts,
                            )
                        card_cap = self._config.kb.max_inject_cards
                        if (
                            resolved_topic_key != kb_topic_key
                            and len(kb_recall.entities) < card_cap
                            and q_txt
                        ):
                            kb_recall = await self._kb.recall(
                                group_id,
                                q_txt,
                                topic_key=resolved_topic_key,
                                user_id="",
                                query_embedding=focus_query_vec,
                                update_sticky=False,
                                wrap_speaker_tag=False,
                                record_hits=False,
                                now=batch_ts,
                            )
                            matched_jargon = list(kb_recall.director_items)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.debug(
                        "Failed to update/hydrate KB sticky after topic assignment.",
                        exc_info=True,
                    )

        director_payload = self._serialize_director_payload(
            dir_res, crud_res=crud_res, recalled_memories=recalled_memories
        )
        director_payload["reply_kind"] = reply_kind
        director_payload["would_backoff"] = would_backoff
        if is_cold_no_reply:
            director_payload["cold_lane_skip_recall"] = True
        if target_mentions_bot:
            director_payload["mentions_bot_name"] = True
        if target_mentioned_others:
            director_payload["mentioned_other_names"] = list(target_mentioned_others)
        if target_followup is not None:
            director_payload["continues_at_other"] = target_followup.target_name
            director_payload["continues_at_other_gap_sec"] = target_followup.gap_sec
        if addressee_overridden:
            director_payload["addressee_overridden_from_to_self"] = True
        if target_is_bot:
            director_payload["target_is_bot"] = True
        if target_reply_to_is_bot:
            director_payload["reply_to_is_bot"] = True
        if active_other_bots:
            director_payload["active_other_bots"] = list(active_other_bots)
        if kb_recall is not None:
            director_payload["kb_layer_hits"] = dict(kb_recall.layer_hits)
            director_payload["kb_vector_shadow_trace"] = list(
                kb_recall.vector_shadow_trace
            )
        dec_latency_ms = max(0.0, (self._clock_fn() - started) * 1000.0)

        if post_director_block is not None:
            await self._emit_director_trace(
                decision=_mk_dec(
                    target_msg,
                    False,
                    post_director_block,
                    dir_res.decision.effort,
                    dec_latency_ms,
                ),
                director_payload=director_payload,
                skip_reason=post_director_block,
                persona_id=persona.persona_id,
                reply_kind=reply_kind,
                would_backoff=would_backoff,
            )
            return False

        if guardrail_block is not None:
            await self._emit_director_trace(
                decision=_mk_dec(
                    target_msg,
                    False,
                    guardrail_block,
                    dir_res.decision.effort,
                    dec_latency_ms,
                ),
                director_payload=director_payload,
                skip_reason=guardrail_block,
                persona_id=persona.persona_id,
                reply_kind=reply_kind,
                would_backoff=would_backoff,
            )
            return False

        if not batch_mentioned and (
            dir_res.degraded or dir_res.decision.action != "reply"
        ):
            is_wait = not dir_res.degraded and dir_res.decision.action == "wait"
            if will_hold_wait:
                skip = "director_wait"
                reason = "director_wait"
            elif is_wait:
                skip = "director_ignore"
                reason = "director_wait_exhausted"
            else:
                skip = "director_ignore"
                reason = "director_degraded" if dir_res.degraded else "director_ignore"
            await self._emit_director_trace(
                decision=_mk_dec(
                    target_msg, False, reason, dir_res.decision.effort, dec_latency_ms
                ),
                director_payload=director_payload,
                skip_reason=skip,
                persona_id=persona.persona_id,
                reply_kind=reply_kind,
                would_backoff=would_backoff,
            )
            return will_hold_wait

        if reply_kind == "initiation" and self._gate.is_proactive_shadow():
            await self._emit_director_trace(
                decision=_mk_dec(
                    target_msg,
                    False,
                    "shadow_mode",
                    dir_res.decision.effort,
                    dec_latency_ms,
                    shadow=True,
                ),
                director_payload=director_payload,
                skip_reason="shadow_mode",
                persona_id=persona.persona_id,
                reply_kind=reply_kind,
                would_backoff=would_backoff,
            )
            return False

        should_quote = (
            dir_res.decision.should_quote
            if (not dir_res.degraded and dir_res.decision.action == "reply")
            else True
        )
        reply_dec = _mk_dec(
            target_msg,
            True,
            "director_mentioned" if batch_mentioned else "director_reply",
            dir_res.decision.effort,
            dec_latency_ms,
        )
        if stage_flags_out is not None:
            stage_flags_out["speaker"] = True
        target_content_key = str(getattr(target_msg, "content", "") or "").strip()
        target_query_emb = recall_query_embs.get(target_content_key)
        await self._handle_trigger_locked(
            reply_dec,
            director_ctx={
                "target_msg": target_msg,
                "dir_res": dir_res,
                "director_payload": director_payload,
                "recalled_memories": recalled_memories,
                "recalled_memory_hits": recalled_memory_hits,
                "should_quote": should_quote,
                "reply_kind": reply_kind,
                "would_backoff": would_backoff,
                "kb_recall": kb_recall,
                "focus_query_vec": target_query_emb,
                "mentioned_other_names": list(target_mentioned_others),
                "active_other_bots": list(active_other_bots),
                "active_other_bot_pairs": list(active_other_bot_pairs),
                "target_is_bot": target_is_bot,
            },
        )
        return False

    async def _collect_active_speaker_ids(
        self,
        *,
        decision: GateDecision,
        window_start_id: int,
        up_to_id: int,
    ) -> tuple[str, ...]:
        """Collect deduplicated human speaker IDs in the current turn and window."""
        self_id = str(decision.self_id).strip()
        speakers: list[str] = []
        seen: set[str] = set()

        def _add(raw_uid: str) -> None:
            uid = str(raw_uid).strip()
            if uid and uid != self_id and uid not in seen:
                seen.add(uid)
                speakers.append(uid)

        for msg in decision.messages:
            _add(msg.user_id)

        if decision.group_id is None:
            _add(decision.user_id)
            return tuple(speakers)

        if self._message_store is not None and window_start_id <= up_to_id:
            window_rows = await self._message_store.get_messages_in_range(
                group_id=decision.group_id,
                user_id=decision.user_id,
                start_id=window_start_id,
                end_id=up_to_id,
            )
            for rec in window_rows:
                if rec.role == "user" and rec.content.strip():
                    _add(rec.user_id)
        return tuple(speakers)

    def _seconds_until_next_goodnight(self, now_ts: float) -> float | None:
        """Compute seconds until the next bedtime goodnight trigger instant."""
        return self._config.sleep.seconds_until_next_goodnight(
            self._now_local_dt(now_ts)
        )

    async def _send_bedtime_goodnight_for_group(
        self,
        group_id: str,
        *,
        sleep_date: str,
        now_ts: int,
    ) -> bool:
        """Send one natural bedtime goodnight message to ``group_id`` under lock."""
        if (
            self._session_store is None
            or self._message_store is None
            or self._llm_client is None
            or self._adapter is None
        ):
            return False
        gid = str(group_id).strip()
        if not gid:
            return False
        session_key = f"group:{gid}"
        since_ts = now_ts - BEDTIME_GOODNIGHT_ACTIVE_WINDOW_SEC

        async with self.get_session_lock(session_key):
            if (
                not self._config.sleep.enabled
                or not self._config.sleep.goodnight_enabled
                or self._config.sleep.goodnight_sleep_date(
                    self._now_local_dt(), require_enabled=True
                )
                != sleep_date
                or not self._config.access.is_group_allowed(gid)
                or self._is_group_muted(gid)
            ):
                return False
            dry_run = self._is_dry_run(gid)
            if await self._session_store.has_goodnight_sent(
                sleep_date, gid, include_dry_run=dry_run
            ):
                if not dry_run:
                    self._mark_goodnight_sent_in_memory(sleep_date, gid)
                return False
            if not await self._message_store.has_dual_recent_group_activity(
                gid, since_ts=since_ts
            ):
                return False

            started = self._clock_fn()
            trace_id = new_trace_id()
            tz = ZoneInfo(self._config.session.timezone)
            recent_msgs = await self._message_store.get_group_messages(
                gid, limit=_BEDTIME_GOODNIGHT_CONTEXT_LIMIT, include_dry_run=dry_run
            )
            bot_name = self._config.napcat.bot_name or "我"
            lines = [
                f"[{datetime.fromtimestamp(r.created_at, tz=tz).strftime('%H:%M')}] "
                f"{f'{bot_name}(我)' if r.role == 'assistant' else r.sender_name}: "
                f"{text}"
                for r in recent_msgs
                if (
                    text := (
                        render_assistant_history(r.content, r.media)
                        if r.role == "assistant"
                        else r.content.strip()
                    )
                )
            ]
            recent_chat = "\n".join(lines) if lines else "（刚才大家聊得很开心）"

            persona = (
                await self._persona_store.resolve_effective_persona(
                    group_id=gid,
                    user_id="",
                    default_persona_id=self._config.session.default_persona_id,
                )
                if self._persona_store is not None
                else None
            )
            system_prompt = self._render_identity_text(
                persona.system_prompt
                if persona is not None
                else (
                    self._prompt_loader.load_system_prompt()
                    if self._prompt_loader is not None
                    else ""
                )
            )
            if (
                self._config.stickers.enabled
                and self._config.stickers.inject_system_prompt
                and self._sticker_store is not None
                and await self._sticker_store.has_enabled_stickers(
                    group_id=gid,
                    user_id="",
                )
            ):
                up = (
                    self._config.stickers.prompts.usage_system_prompt.strip()
                    or DEFAULT_STICKER_USAGE_PROMPT
                )
                system_prompt = f"{system_prompt}\n\n{up}" if system_prompt else up

            user_prompt = _BEDTIME_GOODNIGHT_PROMPT_TEMPLATE.format(
                now_str=self._now_local_dt(now_ts).strftime("%H:%M"),
                sleep_start=self._config.sleep.start_time,
                recent_chat=recent_chat,
            )
            llm_messages: list[dict[str, Any]] = []
            if system_prompt.strip():
                llm_messages.append({"role": "system", "content": system_prompt})
            llm_messages.append({"role": "user", "content": user_prompt})

            llm_started = self._clock_fn()
            resolved_stickers: list[StickerRecord] = []
            outbound_stickers: list[OutboundSticker] = []
            goodnight_load_failed_ids: list[int] = []
            sent_sticker_ids: list[int] = []
            failed_sticker_ids: list[int] = []
            sticker_queries: list[str] = []
            sticker_debug: list[dict[str, Any]] = []
            with model_call_scope(
                trace_id=trace_id,
                session_key=session_key,
                persona_id=persona.persona_id if persona is not None else None,
            ):
                model_preset_id, goodnight_llm = self._resolve_speaker_llm(session_key)
                llm_resp = await goodnight_llm.complete(
                    llm_messages,
                    effort="default",
                    tools=(),
                    session_key=session_key,
                    scene="bedtime_goodnight",
                    role_label="bedtime_goodnight",
                )
                llm_latency_ms = max(0.0, (self._clock_fn() - llm_started) * 1000.0)

                raw_reply = normalize_literal_newlines(
                    clean_assistant_text(llm_resp.content)
                )
                if self._config.stickers.enabled and raw_reply:
                    reply_text, sticker_queries = extract_sticker_queries(
                        raw_reply,
                        max_queries=self._config.stickers.max_stickers_per_turn,
                    )
                else:
                    reply_text = raw_reply
                reply_text = sanitize_outbound_reply_text(
                    reply_text, has_stickers=bool(sticker_queries)
                )

                if (
                    sticker_queries
                    and self._config.stickers.enabled
                    and self._sticker_store is not None
                    and (
                        not reply_text
                        or self._rand_fn() < self._config.stickers.send_probability
                    )
                ):
                    resolved_stickers = (
                        await self._sticker_store.resolve_stickers_for_queries(
                            sticker_queries,
                            group_id=gid,
                            user_id="",
                            jev_client=self._jev_client,
                            reply_text=reply_text,
                            recent_messages=[
                                text
                                for r in recent_msgs[-4:]
                                if (
                                    text := (
                                        render_assistant_history(r.content, r.media)
                                        if r.role == "assistant"
                                        else r.content.strip()
                                    )
                                )
                            ],
                            debug_out=sticker_debug
                            if self._config.trace.capture_payloads
                            else None,
                        )
                    )
                    for rec in resolved_stickers:
                        uri = await asyncio.to_thread(
                            load_sticker_base64_uri,
                            rec,
                            storage_dir=self._config.stickers.storage_dir,
                        )
                        if uri is not None:
                            outbound_stickers.append(
                                OutboundSticker(
                                    file_uri=uri,
                                    description=rec.description,
                                    sticker_id=rec.id,
                                )
                            )
                        else:
                            goodnight_load_failed_ids.append(rec.id)
            reply_text = sanitize_outbound_reply_text(
                reply_text, has_stickers=bool(outbound_stickers)
            )
            if not reply_text and not outbound_stickers:
                logger.warning(
                    "Bedtime goodnight empty reply (group=%s, sleep_date=%s)",
                    gid,
                    sleep_date,
                )
                return False

            try:
                send_res = await send_reply_with_result(
                    self._adapter,
                    reply_text,
                    stickers=outbound_stickers,
                    group_id=gid,
                    user_id=bot_name,
                    reply_to_msg_id=None,
                )
            except GroupMutedError as exc:
                logger.warning(
                    "Aborted bedtime goodnight (group=%s muted until %s)",
                    exc.group_id,
                    exc.muted_until,
                )
                return False

            sent_sticker_ids = list(send_res.sent_sticker_ids)
            failed_sticker_ids = [
                *goodnight_load_failed_ids,
                *list(send_res.failed_sticker_ids),
            ]
            if not send_res.delivered:
                return False

            reply_db_id = send_res.message_db_id
            if not dry_run and sent_sticker_ids and self._sticker_store is not None:
                try:
                    await self._sticker_store.record_used(sent_sticker_ids)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning("Failed to record goodnight sticker usage.")

            sent_ts = int(self._wall_clock_fn())
            if reply_db_id is not None:
                await self._session_store.record_turn(
                    session_key, message_at=sent_ts, message_id=reply_db_id
                )
            await self._session_store.record_goodnight_sent(
                sleep_date, gid, sent_at=sent_ts, dry_run=dry_run
            )
            if not dry_run:
                self._mark_goodnight_sent_in_memory(sleep_date, gid)

            if self._trace_logger is not None or self._trace_payload_store is not None:
                capture = bool(
                    self._config.trace.capture_payloads
                    and self._trace_payload_store is not None
                )
                usage = getattr(llm_resp, "usage", None)
                in_other = getattr(usage, "input_other", None)
                in_cached = getattr(usage, "input_cached", None)
                out_tok = getattr(usage, "output", None)
                llm_model_name = (
                    getattr(llm_resp, "model", None) or self._config.llm.model
                )
                entry = TraceEntry(
                    timestamp=datetime.fromtimestamp(
                        sent_ts, tz=ZoneInfo("UTC")
                    ).isoformat(timespec="milliseconds"),
                    session_key=session_key,
                    group_id=gid,
                    user_id=bot_name,
                    batch_size=0,
                    batch_db_ids=[],
                    batch_mentioned=False,
                    should_reply=True,
                    shadow=False,
                    reason="bedtime_goodnight",
                    effort="default",
                    decision_latency_ms=0.0,
                    llm_model=llm_model_name,
                    steps=1,
                    tool_calls=[],
                    input_other_tokens=in_other,
                    input_cached_tokens=in_cached,
                    output_tokens=out_tok,
                    reply_chars=len(reply_text),
                    reply_sent=True,
                    llm_latency_ms=round(llm_latency_ms, 3),
                    total_latency_ms=round(
                        max(0.0, (self._clock_fn() - started) * 1000.0), 3
                    ),
                    dry_run=dry_run,
                    trace_id=trace_id,
                    reply_db_id=reply_db_id,
                    persona_id=persona.persona_id if persona is not None else None,
                    has_payload=capture,
                    source="sleep",
                )
                if self._trace_logger is not None:
                    try:
                        await self._trace_logger.write(entry)
                    except Exception:
                        logger.warning("Failed to write bedtime_goodnight trace.")
                if capture and self._trace_payload_store is not None:
                    payload = {
                        "gate": {
                            "source": "sleep",
                            "reason": "bedtime_goodnight",
                            "sleep_date": sleep_date,
                            "sleep_window": (
                                f"{self._config.sleep.start_time}-"
                                f"{self._config.sleep.end_time}"
                            ),
                        },
                        "context": {
                            "persona_id": (
                                persona.persona_id if persona is not None else None
                            ),
                            "llm_input_messages": llm_messages,
                        },
                        "llm": {
                            "model": llm_model_name,
                            "effort": "default",
                            "steps": 1,
                            "llm_latency_ms": round(llm_latency_ms, 3),
                            "input_other_tokens": in_other,
                            "input_cached_tokens": in_cached,
                            "output_tokens": out_tok,
                            "cache_hit_rate": compute_cache_hit_rate(
                                in_other, in_cached
                            ),
                            "tool_steps": [],
                            "raw_reply": raw_reply,
                            "reply_text": reply_text,
                        },
                        "delivery": {
                            "dry_run": dry_run,
                            "model_preset_id": model_preset_id,
                            "reply_db_id": reply_db_id,
                            "sticker_queries": sticker_queries,
                            "sticker_debug": sticker_debug,
                            "stickers_sent": [
                                {
                                    "id": r.id,
                                    "description": r.description,
                                    "category": r.category,
                                }
                                for r in resolved_stickers
                                if r.id in sent_sticker_ids
                            ],
                            "stickers_failed": [
                                {
                                    "id": r.id,
                                    "description": r.description,
                                    "category": r.category,
                                }
                                for r in resolved_stickers
                                if r.id in failed_sticker_ids
                            ],
                            "error": None,
                        },
                    }
                    try:
                        await self._trace_payload_store.save_payload(
                            entry,
                            payload,
                            max_entries=self._config.trace.payload_max_entries,
                            created_at=sent_ts,
                        )
                    except Exception:
                        logger.warning("Failed to save bedtime_goodnight payload.")
            logger.info(
                "Sent bedtime goodnight "
                "(group=%s, sleep_date=%s, dry_run=%s, chars=%d)",
                gid,
                sleep_date,
                dry_run,
                len(reply_text),
            )
            return True

    async def run_bedtime_goodnight_once(
        self,
        *,
        now_ts: int | None = None,
    ) -> BedtimeGoodnightReport | None:
        """Send natural bedtime goodnight to dual-active groups once per cycle."""
        if (
            self._session_store is None
            or self._message_store is None
            or not self._config.sleep.enabled
            or not self._config.sleep.goodnight_enabled
        ):
            return None

        ts = int(self._wall_clock_fn()) if now_ts is None else int(now_ts)
        sleep_date = self._config.sleep.goodnight_sleep_date(
            self._now_local_dt(ts),
            require_enabled=True,
        )
        if sleep_date is None:
            return None

        async with self._goodnight_lock:
            already_sent = await self._session_store.list_goodnight_groups(sleep_date)
            if already_sent:
                self._goodnight_sent_groups = {sleep_date: set(already_sent)}

            since_ts = ts - BEDTIME_GOODNIGHT_ACTIVE_WINDOW_SEC
            candidates = await self._message_store.list_recently_active_groups(
                since_ts=since_ts
            )
            sent_groups: list[str] = []
            skipped_groups: list[str] = []
            for gid in candidates:
                if (
                    gid in already_sent
                    or not self._config.access.is_group_allowed(gid)
                    or self._is_group_muted(gid)
                ):
                    skipped_groups.append(gid)
                    continue
                try:
                    sent = await self._send_bedtime_goodnight_for_group(
                        gid,
                        sleep_date=sleep_date,
                        now_ts=ts,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "Failed to send bedtime goodnight for group %s.", gid
                    )
                    skipped_groups.append(gid)
                    continue
                if sent:
                    sent_groups.append(gid)
                else:
                    skipped_groups.append(gid)
            return BedtimeGoodnightReport(
                sleep_date=sleep_date,
                sent_groups=tuple(sent_groups),
                skipped_groups=tuple(skipped_groups),
            )

    def _seconds_until_next_nightly_reset(self, now_ts: float) -> float:
        """Compute seconds until the next configured nightly context reset time."""
        local_dt = self._now_local_dt(now_ts)
        hour, minute = parse_hhmm(self._config.sleep.nightly_context_reset_time)
        target = local_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target.timestamp() <= now_ts:
            target += timedelta(days=1)
        return max(1.0, target.timestamp() - now_ts)

    async def run_nightly_context_reset_once(
        self,
        *,
        now_ts: int | None = None,
        force: bool = False,
    ) -> NightlyResetReport | None:
        """Run idempotent daily nightly reset for all ``group:*`` contexts.

        When ``force`` is ``False``, only runs if ``nightly_context_reset_enabled``
        is ``True``, local time is within the configured cleanup window
        (``[nightly_context_reset_time, +60m)``), and today's date has not been
        recorded in ``nightly_cleanup_log`` yet.
        """
        if self._session_store is None:
            return None
        if not force and not self._config.sleep.nightly_context_reset_enabled:
            return None

        ts = int(self._wall_clock_fn()) if now_ts is None else int(now_ts)
        local_dt = self._now_local_dt(ts)
        cleanup_date = local_dt.strftime("%Y-%m-%d")

        if not force:
            target_h, target_m = parse_hhmm(
                self._config.sleep.nightly_context_reset_time
            )
            cur_min = local_dt.hour * 60 + local_dt.minute
            target_min = target_h * 60 + target_m
            minutes_since = (cur_min - target_min) % (24 * 60)
            if minutes_since >= _NIGHTLY_RESET_WINDOW_MINUTES:
                return None
            if cur_min < target_min:
                cleanup_date = (local_dt - timedelta(days=1)).strftime("%Y-%m-%d")

        async with self._nightly_reset_lock:
            if not force and await self._session_store.has_nightly_cleanup_run(
                cleanup_date
            ):
                return None

            episode_enqueue = (
                self._on_episode_closed
                if self._on_episode_closed is not None
                else (
                    self._consolidator.enqueue
                    if self._consolidator is not None
                    else None
                )
            )

            async def _on_group_reset(
                session_key: str,
                closed_ep: ClosedEpisode | None,
                reset_ts: int,
            ) -> None:
                if session_key.startswith("group:"):
                    gid = session_key[6:]
                    self._director_window_start_id.pop(gid, None)
                    self._pending_group_idle_reset.pop(gid, None)
                    self._cancel_director_wait_timer(gid, clear_held=True)
                    if self._gate is not None:
                        self._gate.clear_group_continuation(gid)
                if self._topic_store is not None:
                    archived = await self._topic_store.archive_all_active_topics(
                        session_key,
                        reason="nightly_reset",
                        now=reset_ts,
                    )
                    for topic in archived:
                        if not topic.consolidated:
                            self._dispatch_topic_consolidation(topic)
                if self._on_nightly_group_reset is not None:
                    res = self._on_nightly_group_reset(session_key, closed_ep, reset_ts)
                    if inspect.isawaitable(res):
                        await res

            stats: dict[str, int] = {}
            closed_episodes = (
                await self._session_store.reset_group_contexts_for_nightly_cleanup(
                    now=ts,
                    session_lock_getter=self.get_session_lock,
                    advance_extracted_on_close=(episode_enqueue is None),
                    on_group_reset=_on_group_reset,
                    stats_out=stats,
                )
            )
            groups_reset = stats.get("groups_reset", 0)
            await self._session_store.record_nightly_cleanup_run(
                cleanup_date,
                executed_at=ts,
                groups_reset=groups_reset,
                episodes_closed=len(closed_episodes),
            )
            if episode_enqueue is not None:
                for ep in closed_episodes:
                    try:
                        res = episode_enqueue(ep)
                        if inspect.isawaitable(res):
                            await res
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception(
                            "Failed to enqueue nightly closed episode "
                            "(session=%s, episode_id=%d).",
                            ep.session_key,
                            ep.episode_id,
                        )
            await self.run_nightly_kb_maintenance_once(now_ts=ts, force=force)
            logger.info(
                "Nightly group context reset completed "
                "(date=%s, reset_time=%s, groups_reset=%d, episodes_closed=%d)",
                cleanup_date,
                self._config.sleep.nightly_context_reset_time,
                groups_reset,
                len(closed_episodes),
            )
            return NightlyResetReport(
                cleanup_date=cleanup_date,
                groups_reset=groups_reset,
                episodes_closed=len(closed_episodes),
                closed_episodes=tuple(closed_episodes),
            )

    async def run_web_distillation_once(
        self, *, now: int | None = None
    ) -> KBWebDistillReport | None:
        """Run one Channel B web distillation pass (exposed for tests/E2E)."""
        if self._kb_distiller is None or not self._config.kb.enabled:
            return None
        return await self._kb_distiller.run_web_distillation_once(now=now)

    async def run_nightly_kb_maintenance_once(
        self,
        *,
        now_ts: int | None = None,
        force: bool = False,
    ) -> bool:
        """Run daily KB GC, Channel B web distillation, and ``web_cache`` cleanup.

        Intentionally decoupled from ``sleep.nightly_context_reset_enabled`` so
        KB maintenance still executes daily when context resets are disabled.
        Idempotent per cleanup date via ``nightly_cleanup_log`` (``kb:<date>``).
        """
        if self._session_store is None:
            return False
        if self._web_search is None and (
            self._kb is None or not self._config.kb.enabled
        ):
            return False

        ts = int(self._wall_clock_fn()) if now_ts is None else int(now_ts)
        local_dt = self._now_local_dt(ts)
        cleanup_date = local_dt.strftime("%Y-%m-%d")

        if not force:
            target_h, target_m = parse_hhmm(
                self._config.sleep.nightly_context_reset_time
            )
            cur_min = local_dt.hour * 60 + local_dt.minute
            target_min = target_h * 60 + target_m
            minutes_since = (cur_min - target_min) % (24 * 60)
            if minutes_since >= _NIGHTLY_RESET_WINDOW_MINUTES:
                return False
            if cur_min < target_min:
                cleanup_date = (local_dt - timedelta(days=1)).strftime("%Y-%m-%d")

        log_key = f"kb:{cleanup_date}"
        async with self._nightly_kb_lock:
            if not force and await self._session_store.has_nightly_cleanup_run(log_key):
                return False

            if self._web_search is not None and hasattr(
                self._web_search, "cleanup_cache"
            ):
                try:
                    purged = await self._web_search.cleanup_cache(now=ts)
                    logger.info(
                        "Nightly web_cache cleanup completed (date=%s, purged=%d)",
                        cleanup_date,
                        int(purged or 0),
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "Failed to clean up expired web_cache entries during "
                        "nightly KB maintenance.",
                        exc_info=True,
                    )

            if self._kb_distiller is not None and self._config.kb.enabled:
                try:
                    await self.run_web_distillation_once(now=ts)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "Failed to run KB web distillation during nightly maintenance.",
                        exc_info=True,
                    )

            if self._kb is not None and self._config.kb.enabled:
                try:
                    gc_report = await self._kb.run_gc(now=ts)
                    logger.info(
                        "Nightly KB lifecycle GC completed "
                        "(date=%s, candidates_deleted=%d, entities_deleted=%d, "
                        "evidence_deleted=%d, web_refresh_due=%d)",
                        cleanup_date,
                        gc_report.candidates_deleted,
                        gc_report.entities_deleted,
                        gc_report.evidence_deleted,
                        gc_report.web_refresh_due,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "Failed to run KB lifecycle GC during nightly maintenance.",
                        exc_info=True,
                    )

            await self._session_store.record_nightly_cleanup_run(
                log_key,
                executed_at=ts,
                groups_reset=0,
                episodes_closed=0,
            )
            return True

    async def _nightly_reset_loop(self) -> None:
        """Background daily scheduler for bedtime goodnight & nightly group cleanup."""
        while not self._closed:
            try:
                self._nightly_config_changed.clear()
                if self._config.sleep.enabled and self._config.sleep.goodnight_enabled:
                    await self.run_bedtime_goodnight_once()
                if self._config.sleep.nightly_context_reset_enabled:
                    await self.run_nightly_context_reset_once()
                await self.run_nightly_kb_maintenance_once()

                now_ts = self._wall_clock_fn()
                delays: list[float] = []
                if (
                    self._config.sleep.nightly_context_reset_enabled
                    or self._web_search is not None
                    or (self._kb is not None and self._config.kb.enabled)
                ):
                    delays.append(self._seconds_until_next_nightly_reset(now_ts))
                if self._config.sleep.enabled and self._config.sleep.goodnight_enabled:
                    gn_delay = self._seconds_until_next_goodnight(now_ts)
                    if gn_delay is not None:
                        delays.append(gn_delay)
                delay = min(delays) if delays else 3600.0
                try:
                    await asyncio.wait_for(
                        self._nightly_config_changed.wait(),
                        timeout=delay,
                    )
                except TimeoutError:
                    pass
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error in nightly group reset scheduler.")
                await asyncio.sleep(60.0)

    def request_shutdown(self) -> None:
        """Signal the bot to stop gracefully (safe to call from signal handlers)."""
        self._shutdown_requested = True
        self._shutdown_event.set()

    async def run(self) -> None:
        """Start subsystems, serve the NapCat reverse WS server, and shut down."""
        await self.start()
        assert self._adapter is not None
        if self._shutdown_requested:
            await self.close()
            return

        adapter_task = asyncio.create_task(
            self._adapter.run(),
            name="spectra-napcat-adapter",
        )
        shutdown_task = asyncio.create_task(
            self._shutdown_event.wait(),
            name="spectra-shutdown-waiter",
        )
        try:
            done, _ = await asyncio.wait(
                {adapter_task, shutdown_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if shutdown_task in done and not adapter_task.done():
                await self._adapter.shutdown()
                await adapter_task
            elif adapter_task in done:
                shutdown_task.cancel()
                await asyncio.gather(shutdown_task, return_exceptions=True)
                adapter_task.result()
        except BaseException:
            for task in (adapter_task, shutdown_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(
                adapter_task,
                shutdown_task,
                return_exceptions=True,
            )
            raise
        finally:
            await self.close()

    async def close(self) -> None:
        """Idempotently shut down all subsystems in strict reverse startup order."""
        if self._closed:
            return
        self._closed = True
        self._started = False
        self._started_at = None
        self._shutdown_requested = True
        self._shutdown_event.set()

        if self._nightly_reset_task is not None:
            task, self._nightly_reset_task = self._nightly_reset_task, None
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        wait_timers = [
            st.held_wait_timer
            for st in self._director_states.values()
            if st.held_wait_timer is not None
        ]
        for t in wait_timers:
            if not t.done():
                t.cancel()
        if wait_timers:
            await asyncio.gather(*wait_timers, return_exceptions=True)
        self._director_states.clear()

        if self._director_workers:
            ws = list(self._director_workers.values())
            for w in ws:
                if not w.done():
                    w.cancel()
            await asyncio.gather(*ws, return_exceptions=True)
            self._director_workers.clear()
        self._director_queues.clear()
        self._pending_group_idle_reset.clear()
        self._recalled_platform_ids.clear()
        self._recalled_db_ids.clear()

        if self._bg_tasks:
            for task in list(self._bg_tasks):
                if not task.done():
                    task.cancel()
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
            self._bg_tasks.clear()
        self._robot_probe_inflight.clear()
        self._robot_probe_persisted.clear()

        steps: list[tuple[str, Callable[[], Awaitable[Any]]]] = []
        if self._diary_manager is not None:
            steps.append(("diary_manager", self._diary_manager.close))
        if self._proactive_scheduler is not None:
            steps.append(("proactive_scheduler", self._proactive_scheduler.close))
        if self._adapter is not None:
            steps.append(("adapter", self._adapter.shutdown))
        if self._owns_napcat_webui and self._napcat_webui is not None:
            steps.append(("napcat_webui", self._napcat_webui.close))
        if self._gate is not None:
            steps.append(("gate", self._gate.close))
        if self._owns_profile_synthesizer and self._profile_synthesizer is not None:
            steps.append(("profile_synthesizer", self._profile_synthesizer.close))
        if self._owns_consolidator and self._consolidator is not None:
            steps.append(("consolidator", self._consolidator.close))
        if self._sticker_store is not None and hasattr(self._sticker_store, "close"):
            steps.append(("sticker_store", self._sticker_store.close))
        if self._reply_ref_store is not None and hasattr(
            self._reply_ref_store, "close"
        ):
            steps.append(("reply_ref_store", self._reply_ref_store.close))
        if self._memory_store is not None and hasattr(self._memory_store, "close"):
            steps.append(("memory_store", self._memory_store.close))
        if self._owns_captioner and self._captioner is not None:
            steps.append(("captioner", self._captioner.close))
        if self._owns_character_detective and self._character_detective is not None:
            steps.append(("character_detective", self._character_detective.stop))
        if self._owns_image_inspector and self._image_inspector is not None:
            steps.append(("image_inspector", self._image_inspector.close))
        if self._owns_wd_tagger and self._wd_tagger is not None:
            steps.append(("wd_tagger", self._wd_tagger.unload))
        if self._owns_web_search and self._web_search is not None:
            steps.append(("web_search", self._web_search.close))
        if self._owns_embedding_client and self._embedding_client is not None:
            steps.append(("embedding_client", self._embedding_client.close))
        if self._owns_jev_client and self._jev_client is not None:
            steps.append(("jev_client", self._jev_client.close))
        if self._owns_director_client and self._director_client is not None:
            steps.append(("director_client", self._director_client.close))
        if self._llm_pool is not None:
            steps.append(("llm_pool", self._llm_pool.close))
        if self._owns_llm_client and self._llm_client is not None:
            steps.append(("llm_client", self._llm_client.close))
        if self._kb is not None and hasattr(self._kb, "flush_hit_tasks"):
            steps.append(("kb_hit_tasks", self._kb.flush_hit_tasks))
        if self._owns_db and self._db is not None:
            steps.append(("db", self._db.close))

        for name, closer in steps:
            try:
                await closer()
            except Exception:
                logger.exception("Error while closing %s during shutdown.", name)

        unregister_global_model_call_observer(
            getattr(self, "_registered_model_call_observer_token", None)
        )
        self._registered_model_call_observer_token = None
        self._registered_model_call_observer = None
        if self._model_call_store is not None:
            store, self._model_call_store = self._model_call_store, None
            store.close()
