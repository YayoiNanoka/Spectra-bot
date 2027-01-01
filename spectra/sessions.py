"""Session state, short-episode segmentation, and prefix-stable context projection.

Owns the ``sessions`` SQLite table migration, short-episode boundary detection
(idle/hard timeouts, in-window quote shortcuts, Jev continuity checks, and
lead-in cluster lookback), frozen profile snapshot injection, intra-episode
block-rollover cursor advancement, and strict alternating ``user`` /
``assistant`` OpenAI context formatting.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import sqlite3
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import aiosqlite

from spectra.config import SessionConfig
from spectra.db import Database
from spectra.jev import JevClient
from spectra.messages import (
    MessageRecord,
    MessageStore,
    _parse_media_json,
    render_assistant_history,
)
from spectra.personas import format_begin_dialogs_system_section

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE sessions (
        session_key TEXT PRIMARY KEY,
        episode_id INTEGER NOT NULL DEFAULT 1,
        episode_start_id INTEGER NOT NULL DEFAULT 0,
        window_start_id INTEGER NOT NULL DEFAULT 0,
        last_message_at INTEGER NOT NULL DEFAULT 0,
        last_extracted_id INTEGER NOT NULL DEFAULT 0,
        profile_snapshot TEXT NOT NULL DEFAULT '',
        updated_at INTEGER NOT NULL
    );
    """,
    """
    ALTER TABLE sessions
        ADD COLUMN injected_speaker_ids_json TEXT NOT NULL DEFAULT '[]';
    """,
    """
    CREATE TABLE episodes (
        episode_id INTEGER NOT NULL,
        session_key TEXT NOT NULL,
        start_msg_id INTEGER NOT NULL,
        end_msg_id INTEGER NOT NULL,
        started_at REAL NOT NULL,
        ended_at REAL NOT NULL,
        open_reason TEXT NOT NULL DEFAULT '',
        continuity_probability REAL,
        PRIMARY KEY (session_key, episode_id)
    );
    CREATE INDEX idx_episodes_session_range
        ON episodes (session_key, start_msg_id, end_msg_id);
    """,
    """
    ALTER TABLE episodes
        ADD COLUMN end_reason TEXT NOT NULL DEFAULT '';
    CREATE TABLE IF NOT EXISTS nightly_cleanup_log (
        cleanup_date TEXT PRIMARY KEY,
        executed_at INTEGER NOT NULL,
        groups_reset INTEGER NOT NULL DEFAULT 0,
        episodes_closed INTEGER NOT NULL DEFAULT 0
    );
    """,
    """
    ALTER TABLE sessions
        ADD COLUMN compacted_prefix_summary TEXT NOT NULL DEFAULT '';
    """,
    """
    CREATE TABLE IF NOT EXISTS goodnight_log (
        sleep_date TEXT NOT NULL,
        group_id TEXT NOT NULL,
        sent_at INTEGER NOT NULL,
        dry_run INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (sleep_date, group_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS group_ext_bot_state (
        group_id TEXT NOT NULL,
        is_dry_run INTEGER NOT NULL DEFAULT 0 CHECK (is_dry_run IN (0, 1)),
        last_ext_bot_reply_at INTEGER NOT NULL DEFAULT 0,
        last_reply_target_is_bot INTEGER NOT NULL DEFAULT 0
            CHECK (last_reply_target_is_bot IN (0, 1)),
        PRIMARY KEY (group_id, is_dry_run)
    );
    """,
    """
    ALTER TABLE sessions
        ADD COLUMN known_bot_user_ids_json TEXT NOT NULL DEFAULT '[]';
    """,
)

_SESSION_COLUMNS_BASE = (
    "session_key, episode_id, episode_start_id, window_start_id, "
    "last_message_at, last_extracted_id, profile_snapshot, "
    "injected_speaker_ids_json, compacted_prefix_summary, updated_at"
)
_MESSAGE_COLUMNS = (
    "id, group_id, user_id, sender_name, role, content, created_at, "
    "platform_message_id, reply_to_message_id, recalled"
)
_MESSAGE_COLUMNS_WITH_ROLE = f"{_MESSAGE_COLUMNS}, sender_role"

_DUPLICATE_MEDIA_TAG_INNER_RE = re.compile(
    r"^(图片|梗图|表情包|擦边/色图)(?:\([^)\]]*\))?(?:\s*[:：]\s*(.*))?$",
    re.DOTALL,
)
_DUPLICATE_IMAGE_SHORT_DESC_MAX_LEN = 24


def _find_top_level_media_tag_spans(content: str) -> list[tuple[int, int, str, str]]:
    """Return ``(start, end, kind, desc)`` for top-level media tags outside quotes."""
    spans: list[tuple[int, int, str, str]] = []
    i = 0
    n = len(content)
    while i < n:
        if content[i] != "[":
            i += 1
            continue
        depth = 0
        end = -1
        for j in range(i, n):
            ch = content[j]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end < 0:
            i += 1
            continue
        inner = content[i + 1 : end]
        if inner == "回复" or inner.startswith(("回复 ", "回复:", "回复：")):
            i = end + 1
            continue
        match = _DUPLICATE_MEDIA_TAG_INNER_RE.match(inner)
        if match is not None:
            spans.append((i, end + 1, match.group(1), (match.group(2) or "").strip()))
        i = end + 1
    return spans


def format_content_with_duplicate_image_tags(
    content: str,
    media: Sequence[Mapping[str, Any]] | None,
    *,
    sender_name: str,
    seen_image_hashes: dict[str, str] | None,
) -> str:
    """Deterministically annotate repeat images within a visible context window.

    Pure display-layer formatter: never mutates stored DB content. When a
    ``sha256`` in ``media`` has already appeared earlier in the same window,
    the corresponding top-level ``[图片/梗图/表情包: ...]`` tag is condensed into
    a concise duplicate marker referencing the first sender. If ``media`` lacks
    hashes or cannot be aligned 1-to-1 with top-level media tags, ``content``
    is returned untouched.
    """
    if seen_image_hashes is None or not content or not media:
        return content
    media_items = [m for m in media if isinstance(m, Mapping)]
    if not media_items:
        return content

    cur_sender = str(sender_name or "").strip()
    spans = _find_top_level_media_tag_spans(content)
    if len(spans) != len(media_items):
        for item in media_items:
            sha = str(item.get("sha256") or "").strip().lower()
            if sha and sha not in seen_image_hashes:
                seen_image_hashes[sha] = cur_sender
        return content

    parts: list[str] = []
    cursor = 0
    changed = False
    for (start, end, kind, desc), item in zip(spans, media_items, strict=True):
        sha = str(item.get("sha256") or "").strip().lower()
        if not sha:
            continue
        if sha not in seen_image_hashes:
            seen_image_hashes[sha] = cur_sender
            continue
        first_sender = seen_image_hashes[sha]
        if first_sender and cur_sender and first_sender == cur_sender:
            rel = "与前面同一张"
        elif first_sender:
            rel = f"与前面{first_sender}发的是同一张"
        else:
            rel = "与前面同一张"
        if desc:
            short_desc = (
                desc
                if len(desc) <= _DUPLICATE_IMAGE_SHORT_DESC_MAX_LEN
                else desc[: _DUPLICATE_IMAGE_SHORT_DESC_MAX_LEN - 1] + "…"
            )
            replacement = f"[{kind}({rel}): {short_desc}]"
        else:
            replacement = f"[{kind}({rel})]"
        parts.append(content[cursor:start])
        parts.append(replacement)
        cursor = end
        changed = True

    if not changed:
        return content
    parts.append(content[cursor:])
    return "".join(parts)


WEEKDAY_NAMES: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def format_datetime_reminder(timestamp: int, tz: ZoneInfo, tz_name: str) -> str:
    """Format an AstrBot-aligned ``<system-reminder>`` timestamp block.

    Args:
        timestamp: Unix epoch timestamp in seconds.
        tz: Resolved :class:`zoneinfo.ZoneInfo` timezone.
        tz_name: Canonical IANA timezone name fallback if ``%Z`` is empty.

    Returns:
        Multi-line ``<system-reminder>`` block with date, time, timezone,
        and English weekday name.
    """
    dt = datetime.fromtimestamp(int(timestamp), tz=tz)
    tz_abbr_or_name = dt.strftime("%Z") or tz_name
    current_time = f"{dt.strftime('%Y-%m-%d %H:%M')} ({tz_abbr_or_name})"
    weekday = WEEKDAY_NAMES[dt.weekday()]
    return (
        "<system-reminder>\n"
        f"Current datetime: {current_time}, Weekday: {weekday}\n"
        "</system-reminder>"
    )


@dataclass(slots=True, frozen=True)
class SessionRecord:
    """Immutable row from the ``sessions`` table."""

    session_key: str
    episode_id: int
    episode_start_id: int
    window_start_id: int
    last_message_at: int
    last_extracted_id: int
    profile_snapshot: str
    updated_at: int
    injected_speaker_ids: tuple[str, ...] = ()
    compacted_prefix_summary: str = ""
    known_bot_user_ids: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class DirectorGroupContextState:
    """Outcome of :meth:`SessionStore.prepare_director_group_context`."""

    session: SessionRecord
    reset_reason: str
    compacted: bool = False
    reset_triggered: bool = False


@dataclass(slots=True, frozen=True)
class ClosedEpisode:
    """Immutable message span of an episode closed by segmentation."""

    session_key: str
    group_id: str | None
    user_id: str
    episode_id: int
    start_msg_id: int
    end_msg_id: int
    closed_at: int


@dataclass(slots=True, frozen=True)
class EpisodeResolution:
    """Outcome of :meth:`SessionStore.resolve_episode` for an inbound batch."""

    session: SessionRecord
    new_episode: bool
    reason: str
    continuity_probability: float | None = None
    closed_episode: ClosedEpisode | None = None
    continuity_debug: dict[str, Any] | None = None


def _normalize_injected_speaker_ids(user_ids: Sequence[str]) -> tuple[str, ...]:
    if isinstance(user_ids, (str, bytes, bytearray)):
        raise TypeError("user_ids must be a sequence of user IDs, not a single str.")
    seen: set[str] = set()
    result: list[str] = []
    for raw in user_ids:
        uid = str(raw).strip()
        if uid and uid not in seen:
            seen.add(uid)
            result.append(uid)
    return tuple(result)


def _parse_injected_speaker_ids_json(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, str):
        return ()
    try:
        parsed = json.loads(raw)
    except Exception:
        return ()
    if not isinstance(parsed, list):
        return ()
    return _normalize_injected_speaker_ids([str(item) for item in parsed])


def _row_to_session(row: aiosqlite.Row) -> SessionRecord:
    keys = row.keys()
    compacted = (
        str(row["compacted_prefix_summary"] or "")
        if "compacted_prefix_summary" in keys
        else ""
    )
    known_bots = (
        _parse_injected_speaker_ids_json(row["known_bot_user_ids_json"])
        if "known_bot_user_ids_json" in keys
        else ()
    )
    return SessionRecord(
        session_key=str(row["session_key"]),
        episode_id=int(row["episode_id"]),
        episode_start_id=int(row["episode_start_id"]),
        window_start_id=int(row["window_start_id"]),
        last_message_at=int(row["last_message_at"]),
        last_extracted_id=int(row["last_extracted_id"]),
        profile_snapshot=str(row["profile_snapshot"]),
        updated_at=int(row["updated_at"]),
        injected_speaker_ids=_parse_injected_speaker_ids_json(
            row["injected_speaker_ids_json"]
        ),
        compacted_prefix_summary=compacted,
        known_bot_user_ids=known_bots,
    )


def format_compacted_prefix_summary(
    active_topics: Sequence[Any],
    recent_archived_topics: Sequence[Any] = (),
) -> str:
    """Build a deterministic, zero-LLM-cost Stage B prefix card from topics."""
    lines: list[str] = []
    for is_archived, items in (
        (False, active_topics),
        (True, list(recent_archived_topics)[:2]),
    ):
        for t in items:
            title = str(getattr(t, "title", "") or "").strip()
            summary = str(getattr(t, "summary", "") or "").strip()
            if not title and not summary:
                continue
            if is_archived:
                if title and summary:
                    lines.append(f"- {title}（已告一段落）：{summary}")
                elif title:
                    lines.append(f"- {title}（已告一段落）")
                else:
                    lines.append(f"- {summary}")
            else:
                if title and summary:
                    lines.append(f"- {title}：{summary}")
                elif title:
                    lines.append(f"- {title}")
                else:
                    lines.append(f"- {summary}")
    return ("【之前聊到的前情】\n" + "\n".join(lines)) if lines else ""


_WEEKDAY_ZH: tuple[str, ...] = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

_PROFILE_SNAPSHOT_MEMBER_RE = re.compile(
    r"^\s*-\s+(.+?)\(([^()\n]+)\)\s*[：:]", re.MULTILINE
)
_PROFILE_SNAPSHOT_MEMBER_LINE_RE = re.compile(
    r"^\s*-\s+(.+?)\(([^()\n]+)\)\s*[：:](.*)$", re.MULTILINE
)


def resolve_sender_identity_badge(
    *,
    user_id: str,
    sender_role: str = "",
    owner_ids: AbstractSet[str] = frozenset(),
    bot_user_ids: AbstractSet[str] = frozenset(),
    is_group: bool = True,
) -> str:
    """Resolve the inline identity badge for a user message line.

    Strict priority:
    1. ``user_id in owner_ids`` -> ``"[主人]"``
    2. ``is_group and sender_role == "owner"`` -> ``"[群主]"``
    3. ``is_group and sender_role == "admin"`` -> ``"[管理员]"``
    4. ``user_id in bot_user_ids`` -> ``"[bot]"``
    5. Otherwise ``""`` (regular member, no badge).
    """
    uid = str(user_id or "").strip()
    if uid and owner_ids and uid in owner_ids:
        return "[主人]"
    if is_group:
        role = str(sender_role or "").strip().lower()
        if role == "owner":
            return "[群主]"
        if role == "admin":
            return "[管理员]"
    if uid and bot_user_ids and uid in bot_user_ids:
        return "[bot]"
    return ""


def extract_bot_user_ids_from_profile_snapshot(
    profile_snapshot: str,
) -> frozenset[str]:
    """Extract known external bot user IDs from a frozen ``profile_snapshot``.

    Reads only member lines marked with ``【群内其他 AI】`` in the session's
    frozen snapshot so historical turns stay KV-prefix-cache-invariant even if
    an external bot is newly detected mid-session.
    """
    if not profile_snapshot:
        return frozenset()
    bot_ids: set[str] = set()
    for match in _PROFILE_SNAPSHOT_MEMBER_LINE_RE.finditer(profile_snapshot):
        uid = match.group(2).strip()
        rest = match.group(3)
        if uid and ("【群内其他 AI】" in rest or "【群内其他AI】" in rest):
            bot_ids.add(uid)
    return frozenset(bot_ids)


class _GroupSpeakerNameTracker:
    """Causally tracks seen ``(casefold_name -> user_ids)`` in chronological order.

    Prefix-cache invariant: a message's rendered speaker label depends ONLY on
    the frozen ``profile_snapshot`` and messages at or before its own position,
    so a later colliding speaker never retroactively rewrites earlier turns.
    """

    def __init__(self, profile_snapshot: str = "") -> None:
        self._seen: dict[str, set[str]] = {}
        if profile_snapshot:
            for match in _PROFILE_SNAPSHOT_MEMBER_RE.finditer(profile_snapshot):
                self._register(match.group(1), match.group(2))

    def _register(self, raw_name: Any, raw_uid: Any) -> None:
        name = str(raw_name or "").strip()
        uid = str(raw_uid or "").strip()
        if name and uid:
            self._seen.setdefault(name.casefold(), set()).add(uid)

    def _suffix_for(self, clean_name: str, clean_uid: str) -> str:
        if not clean_name or not clean_uid:
            return ""
        uids = self._seen.get(clean_name.casefold())
        if not uids or len(uids) <= 1 or clean_uid not in uids:
            return ""
        if len({u[-2:] for u in uids}) == len(uids):
            return f"#{clean_uid[-2:]}"
        if len({u[-4:] for u in uids}) == len(uids):
            return f"#{clean_uid[-4:]}"
        return f"#{clean_uid}"

    def resolve(self, sender_name: Any, user_id: Any) -> str:
        """Register ``(sender_name, user_id)`` and return its display label."""
        raw_name = str(sender_name or "").strip()
        clean_uid = str(user_id or "").strip()
        if not raw_name:
            return clean_uid or "群友"
        if clean_uid:
            self._register(raw_name, clean_uid)
        suffix = self._suffix_for(raw_name, clean_uid)
        return f"{raw_name}{suffix}"


_REPLY_INTENT_LABELS: dict[str, str] = {
    "help": "帮忙解答",
    "humor": "玩梗吐槽",
    "care": "温柔接住",
    "react": "随口接一句",
}


def _strip_outer_reminder_tag(text: str) -> str:
    s = text.strip()
    for open_tag, close_tag in (
        ("<system_reminder>", "</system_reminder>"),
        ("<system-reminder>", "</system-reminder>"),
    ):
        if s.startswith(open_tag) and s.endswith(close_tag):
            s = s[len(open_tag) : -len(close_tag)].strip()
    return s


_MEM_KIND_PREFIX_RE = re.compile(r"^\s*\[[^\]\n]{1,24}\]\s*")
_MEM_NORM_STRIP_RE = re.compile(r"[\s\W_]+")
_MEM_MIN_OVERLAP_LEN = 8
_MEM_TRIGRAM_CONTAINMENT_THRESHOLD = 0.75


def _char_trigrams(text: str) -> set[str]:
    return {text[i : i + 3] for i in range(len(text) - 2)}


def _is_memory_text_in_visible_messages(
    mem_text: str,
    norm_visible: Sequence[str],
    visible_trigrams: Sequence[set[str]],
) -> bool:
    body = _MEM_KIND_PREFIX_RE.sub("", mem_text)
    norm_mem = _MEM_NORM_STRIP_RE.sub("", body).casefold()
    if len(norm_mem) < _MEM_MIN_OVERLAP_LEN:
        return False
    mtri = _char_trigrams(norm_mem)
    for nv, vtri in zip(norm_visible, visible_trigrams, strict=True):
        if norm_mem in nv:
            return True
        if (
            mtri
            and vtri
            and len(mtri & vtri) / len(mtri) >= _MEM_TRIGRAM_CONTAINMENT_THRESHOLD
        ):
            return True
    return False


def filter_recalled_memories_for_window(
    recalled_memories: Sequence[str],
    *,
    memory_hits: Sequence[Any] = (),
    group_id: str | None = None,
    window_start_id: int | None = None,
    up_to_id: int | None = None,
    visible_messages: Sequence[str] = (),
) -> list[str]:
    """Drop recalled memories whose source message is still in the visible window."""
    cleaned = [str(m).strip() for m in recalled_memories]
    if not cleaned:
        return []
    has_aligned_hits = len(memory_hits) == len(cleaned)
    target_gid = str(group_id or "").strip()
    norm_visible: list[str] | None = None
    visible_trigrams: list[set[str]] | None = None

    def _ensure_visible_index() -> tuple[list[str], list[set[str]]]:
        nonlocal norm_visible, visible_trigrams
        if norm_visible is None or visible_trigrams is None:
            norm_visible = []
            visible_trigrams = []
            for raw in visible_messages:
                nv = _MEM_NORM_STRIP_RE.sub("", str(raw or "")).casefold()
                if len(nv) >= _MEM_MIN_OVERLAP_LEN:
                    norm_visible.append(nv)
                    visible_trigrams.append(_char_trigrams(nv))
        return norm_visible, visible_trigrams

    kept: list[str] = []
    for idx, text in enumerate(cleaned):
        if not text:
            continue
        if has_aligned_hits:
            raw_hit = memory_hits[idx]
            item = getattr(raw_hit, "item", raw_hit)
            src_start = getattr(item, "source_msg_start_id", None)
            src_end = getattr(item, "source_msg_end_id", None)
            src_gid = str(getattr(item, "source_group_id", "") or "").strip()
            if src_start is not None or src_end is not None:
                same_group = not target_gid or not src_gid or src_gid == target_gid
                if same_group and window_start_id is not None:
                    lo = int(src_start if src_start is not None else src_end)
                    hi = int(src_end if src_end is not None else src_start)
                    if hi >= window_start_id and (up_to_id is None or lo <= up_to_id):
                        continue
                kept.append(text)
                continue
        if visible_messages:
            nv_list, vt_list = _ensure_visible_index()
            if _is_memory_text_in_visible_messages(text, nv_list, vt_list):
                continue
        kept.append(text)
    return kept


def format_private_identity_reminder(target_identity_role: str = "") -> str:
    """Legacy no-op kept for call-site compatibility.

    Private-chat owner identity is now rendered inline as ``[主人] `` on user
    message lines rather than appended as a trailing ``<system-reminder>``.
    """
    del target_identity_role
    return ""


def format_director_dynamic_reminder(
    *,
    timestamp: int | None = None,
    tz: ZoneInfo | None = None,
    tz_name: str = "Asia/Shanghai",
    include_datetime: bool = True,
    newcomer_profiles_text: str = "",
    jargon_text: str = "",
    unmute_text: str = "",
    active_topics: Sequence[Any] = (),
    target_topic_id: int | None = None,
    target_sender: str | None = None,
    target_seq: int | None = None,
    target_timestamp: int | None = None,
    target_identity_role: str = "",
    reply_brief: Any = None,
    reply_aspects: Sequence[str] = (),
    recalled_memories: Sequence[str] = (),
    visible_messages: Sequence[str] = (),
    reply_kind: str | None = None,
    mentioned_other_names: Sequence[str] = (),
    active_other_bots: Sequence[str] = (),
    unfrozen_active_bots: Sequence[str] = (),
    director_degraded: bool = False,
    director_bypassed: bool = False,
    sticker_nudge: bool = False,
    reply_refs_text: str = "",
) -> str:
    """Assemble the Stage D dynamic ``<system-reminder>`` block for the last turn."""
    del reply_aspects  # Legacy parameter kept for call-site compatibility; never fed.
    del target_identity_role  # Replaced by inline [主人]/[群主]/[管理员] badges.
    del active_other_bots  # Replaced by inline [bot] badges from frozen snapshot.

    sections: list[str] = []
    matched_topic_title = ""
    if active_topics and target_topic_id is not None:
        matched_topic = next(
            (t for t in active_topics if int(getattr(t, "id", 0)) == target_topic_id),
            None,
        )
        if matched_topic is not None:
            tid = int(getattr(matched_topic, "id", 0))
            matched_topic_title = (
                str(getattr(matched_topic, "title", "") or "").strip() or f"话题#{tid}"
            )
    if include_datetime and timestamp is not None and tz is not None:
        dt = datetime.fromtimestamp(int(timestamp), tz=tz)
        dt_line = (
            f"现在是 {dt.strftime('%Y-%m-%d')} "
            f"{_WEEKDAY_ZH[dt.weekday()]} {dt.strftime('%H:%M')}"
        )
        if matched_topic_title:
            dt_line = f"{dt_line}（聊着：{matched_topic_title}）"
        sections.append(dt_line)
    elif matched_topic_title:
        sections.append(f"当前聊着：{matched_topic_title}")
    sections.extend(
        s
        for t in (newcomer_profiles_text, jargon_text, unmute_text)
        if (s := _strip_outer_reminder_tag(t))
    )
    brief_lines: list[str] = []
    t_sender = str(target_sender or "").strip()
    valid_seq = (
        int(target_seq)
        if isinstance(target_seq, int)
        and not isinstance(target_seq, bool)
        and target_seq > 0
        else None
    )
    target_ref = ""
    if valid_seq is not None and t_sender:
        if target_timestamp is not None and int(target_timestamp) > 0:
            resolved_tz = tz if tz is not None else ZoneInfo(tz_name)
            hh_mm = datetime.fromtimestamp(
                int(target_timestamp), tz=resolved_tz
            ).strftime("%H:%M")
            target_ref = f"#{valid_seq} {t_sender} ({hh_mm})"
        else:
            target_ref = f"#{valid_seq} {t_sender}"
    elif valid_seq is not None:
        target_ref = f"#{valid_seq}"
    elif t_sender:
        if target_timestamp is not None and int(target_timestamp) > 0:
            resolved_tz = tz if tz is not None else ZoneInfo(tz_name)
            hh_mm = datetime.fromtimestamp(
                int(target_timestamp), tz=resolved_tz
            ).strftime("%H:%M")
            target_ref = f"{t_sender} ({hh_mm})"
        else:
            target_ref = t_sender
    target_clause = f"这句在接 {target_ref} 的话" if target_ref else ""
    b_intent = ""
    b_avoid = ""
    if reply_brief is not None:
        if isinstance(reply_brief, Mapping):
            b_intent = str(reply_brief.get("intent") or "").strip().lower()
            b_avoid = str(reply_brief.get("avoid") or "").strip()
        else:
            b_intent = str(getattr(reply_brief, "intent", "") or "").strip().lower()
            b_avoid = str(getattr(reply_brief, "avoid", "") or "").strip()
        if b_intent == "engage":
            b_intent = "react"
    zh_intent = _REPLY_INTENT_LABELS.get(b_intent, b_intent) if b_intent else ""
    is_initiation = reply_kind == "initiation"
    if target_ref and zh_intent:
        if is_initiation:
            brief_lines.append(
                f"候选消息：{target_ref}（可跳过；若开口，参考方向：{zh_intent}）。"
            )
        else:
            brief_lines.append(f"{target_clause}，{zh_intent}。")
    elif target_ref:
        if is_initiation:
            brief_lines.append(f"候选消息：{target_ref}（可跳过）。")
        else:
            brief_lines.append(f"{target_clause}。")
    elif zh_intent:
        if is_initiation:
            brief_lines.append(f"若开口，参考方向：{zh_intent}。")
        else:
            brief_lines.append(f"回复方向：{zh_intent}。")
    if b_avoid:
        brief_lines.append(f"- 注意避开：{b_avoid}")
    other_names = [s for raw in mentioned_other_names if (s := str(raw or "").strip())]
    if other_names:
        names_label = ", ".join(other_names)
        brief_lines.append(
            f"- 身份提醒：本条提到其他群友 [{names_label}]，"
            "不是说你，绝不认领或替其辩解。"
        )
    if brief_lines:
        sections.append("\n".join(brief_lines))
    unfrozen_bots = [s for raw in unfrozen_active_bots if (s := str(raw or "").strip())]
    if unfrozen_bots:
        bots_label = "、".join(dict.fromkeys(unfrozen_bots))
        sections.append(f"本群其他 AI（新识别，历史行未标 [bot]）：{bots_label}")
    mems = (
        filter_recalled_memories_for_window(
            recalled_memories, visible_messages=visible_messages
        )
        if visible_messages
        else [str(m).strip() for m in recalled_memories if str(m).strip()]
    )
    if mems:
        sections.append(
            "相关记忆（仅背景参考，勿把他人特点套到自己头上）：\n"
            + "\n".join(f"- {m}" for m in mems)
        )
    if reply_refs_section := _strip_outer_reminder_tag(reply_refs_text):
        sections.append(reply_refs_section)
    budget_lines: list[str] = []
    if reply_kind is not None:
        solicited = reply_kind in {"mentioned", "continuation"}
        question_allowed = solicited and b_intent == "help"
        rhetorical_allowed = b_intent in {"humor", "react"}
        if is_initiation:
            budget_lines.append(
                "你只是旁观群友，默认不插话。发言前先默想："
                "结合原话和图片，对方真正想表达或分享的亮点是什么？"
                "相关人物、因果、事实和机制，我真的理解且无需猜测吗？"
                "这句话是普通群友真想发的，有自己的意思，而非复述、同义反复或硬抬杠吗？"
                "任一点拿不准，就只输出 [NO_REPLY]。不要输出判断过程。"
            )
        if not ((director_degraded or director_bypassed) and reply_kind == "mentioned"):
            speak_prefix = "若决定开口：" if is_initiation else ""
            if question_allowed:
                budget_lines.append(
                    "对方在直接向你求助，可按需展开说明，口语自然不列清单，"
                    "最多 1 个必要澄清问句。"
                )
            elif rhetorical_allowed:
                budget_lines.append(
                    f"{speak_prefix}保持你当前人设的自然口吻，通常 1 条气泡为主，"
                    "轻斗嘴或连击时最多 3 条，"
                    "长度服从表达；说完就停，不向对方索取回答或查户口，"
                    "允许自然的吐槽或反将式反问。"
                )
            else:
                budget_lines.append(
                    f"{speak_prefix}保持你当前人设的自然口吻，通常 1 条气泡为主，"
                    "轻斗嘴或连击时最多 3 条，"
                    "长度服从表达；说完就停，不提问、不以问句收尾。"
                )
    if sticker_nudge:
        if is_initiation:
            budget_lines.append(
                "若决定开口且适合配图：可在文字末尾另起一行加 &&通用画面动作&&"
                "（或只发一个 &&描述&&），表情标记另起一行，不占文字气泡。"
            )
        else:
            budget_lines.append(
                "这轮很适合配一个表情增强情绪：可在文字末尾另起一行加 &&通用画面动作&&"
                "（或只发一个 &&描述&&），表情标记另起一行，不占文字气泡。"
            )
    if budget_lines:
        sections.append("\n".join(budget_lines))
    if sections:
        sections.append(
            "只接目标消息当前表达的意思。除非有明确引用、追问或语义延续，"
            "不要把早先无关的话题拼进回复。"
        )
    return (
        "<system-reminder>\n" + "\n\n".join(sections) + "\n</system-reminder>"
        if sections
        else ""
    )


def _row_to_message(row: aiosqlite.Row) -> MessageRecord:
    keys = row.keys()
    raw_media = row["media_json"] if "media_json" in keys else "[]"
    raw_recalled = row["recalled"] if "recalled" in keys else 0
    raw_group_seq = row["group_seq"] if "group_seq" in keys else None
    raw_sender_role = row["sender_role"] if "sender_role" in keys else ""
    norm_role = str(raw_sender_role or "").strip().lower()
    if norm_role not in ("owner", "admin"):
        norm_role = ""
    return MessageRecord(
        id=int(row["id"]),
        group_id=row["group_id"],
        user_id=str(row["user_id"]),
        sender_name=str(row["sender_name"]),
        role=row["role"],
        content=str(row["content"]),
        created_at=int(row["created_at"]),
        platform_message_id=row["platform_message_id"],
        reply_to_message_id=row["reply_to_message_id"],
        media=_parse_media_json(raw_media),
        group_seq=int(raw_group_seq) if raw_group_seq is not None else None,
        recalled=bool(raw_recalled),
        sender_role=norm_role,
    )


class SessionStore:
    """Async store for per-session episode cursors and OpenAI context building.

    Args:
        db: Connected :class:`spectra.db.Database` instance.
        message_store: Initialized :class:`spectra.messages.MessageStore`.
        config: :class:`spectra.config.SessionConfig` controlling timeouts,
            window bounds, lead-in lookback, and display timezone.
    """

    def __init__(
        self,
        db: Database,
        message_store: MessageStore,
        config: SessionConfig,
    ) -> None:
        self._db = db
        self._message_store = message_store
        self._config = config
        self._tz = ZoneInfo(config.timezone)
        self._has_sender_role_col: bool | None = None
        self._has_group_seq_col: bool | None = None
        self._has_media_json_col: bool | None = None
        self._has_known_bot_user_ids_col: bool | None = None

    async def _session_columns(self) -> str:
        if self._has_known_bot_user_ids_col is None:
            rows = await self._db.fetchall("PRAGMA table_info(sessions)")
            col_names = {str(r["name"]) for r in rows}
            self._has_known_bot_user_ids_col = "known_bot_user_ids_json" in col_names
        if self._has_known_bot_user_ids_col:
            return f"{_SESSION_COLUMNS_BASE}, known_bot_user_ids_json"
        return _SESSION_COLUMNS_BASE

    async def _message_columns(self) -> str:
        if (
            self._has_sender_role_col is None
            or self._has_group_seq_col is None
            or self._has_media_json_col is None
        ):
            rows = await self._db.fetchall("PRAGMA table_info(messages)")
            col_names = {str(r["name"]) for r in rows}
            if self._has_sender_role_col is None:
                has_fn = getattr(self._message_store, "_has_sender_role_column", None)
                if callable(has_fn):
                    self._has_sender_role_col = bool(await has_fn())
                else:
                    self._has_sender_role_col = "sender_role" in col_names
            if self._has_group_seq_col is None:
                self._has_group_seq_col = "group_seq" in col_names
            if self._has_media_json_col is None:
                self._has_media_json_col = "media_json" in col_names
        cols = _MESSAGE_COLUMNS
        if self._has_media_json_col:
            cols = f"{cols}, media_json"
        if self._has_group_seq_col:
            cols = f"{cols}, group_seq"
        if self._has_sender_role_col:
            cols = f"{cols}, sender_role"
        return cols

    async def init(self) -> None:
        """Apply schema migrations for the ``sessions`` module."""
        await self._db.migrate("sessions", _MIGRATIONS)
        self._has_known_bot_user_ids_col = None
        await self._backfill_active_episodes()

    async def get_ext_bot_reply_state(
        self,
        group_id: str,
        *,
        is_dry_run: bool,
    ) -> tuple[int, bool]:
        """Return ``(last_ext_bot_reply_at, last_reply_target_is_bot)`` for a group."""
        gid = str(group_id or "").strip()
        if not gid:
            return 0, False
        dry_int = 1 if is_dry_run else 0
        row = await self._db.fetchone(
            """
            SELECT last_ext_bot_reply_at, last_reply_target_is_bot
            FROM group_ext_bot_state
            WHERE group_id = ? AND is_dry_run = ?
            """,
            (gid, dry_int),
        )
        if row is None:
            return 0, False
        return (
            int(row["last_ext_bot_reply_at"] or 0),
            bool(row["last_reply_target_is_bot"]),
        )

    async def record_group_reply_target(
        self,
        group_id: str,
        *,
        is_dry_run: bool,
        target_is_bot: bool,
        replied_at: int,
    ) -> None:
        """Persist whether the latest group reply targeted an external bot.

        Replying to a human resets ``last_reply_target_is_bot`` to ``0`` (breaking
        anti-loop ping-pong) while preserving ``last_ext_bot_reply_at`` so the
        longer cold-reply cooldown remains intact.
        """
        gid = str(group_id or "").strip()
        if not gid:
            return
        dry_int = 1 if is_dry_run else 0
        target_int = 1 if target_is_bot else 0
        ts = int(replied_at)
        async with self._db.transaction() as tx:
            await tx.execute(
                """
                INSERT INTO group_ext_bot_state (
                    group_id, is_dry_run, last_ext_bot_reply_at,
                    last_reply_target_is_bot
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(group_id, is_dry_run) DO UPDATE SET
                    last_reply_target_is_bot = excluded.last_reply_target_is_bot,
                    last_ext_bot_reply_at = CASE
                        WHEN excluded.last_reply_target_is_bot = 1
                        THEN excluded.last_ext_bot_reply_at
                        ELSE group_ext_bot_state.last_ext_bot_reply_at
                    END
                """,
                (gid, dry_int, ts if target_is_bot else 0, target_int),
            )

    async def _backfill_active_episodes(self) -> None:
        """Backfill active session rows into ``episodes`` via ``INSERT OR IGNORE``."""
        rows = await self._db.fetchall(
            """
            SELECT session_key, episode_id, episode_start_id,
                   last_message_at, updated_at
            FROM sessions
            WHERE episode_start_id > 0
            """
        )
        if not rows:
            return
        for row in rows:
            sk = str(row["session_key"])
            ep_id = int(row["episode_id"])
            start_id = int(row["episode_start_id"])
            fallback_ts = float(
                int(row["last_message_at"])
                if int(row["last_message_at"]) > 0
                else int(row["updated_at"])
            )
            end_id = start_id
            started_at = fallback_ts
            ended_at = fallback_ts
            try:
                if sk.startswith("group:"):
                    m_row = await self._db.fetchone(
                        """
                        SELECT MAX(id) AS max_id,
                               MIN(created_at) AS min_ts,
                               MAX(created_at) AS max_ts
                        FROM messages
                        WHERE group_id = ? AND id >= ?
                        """,
                        (sk[6:], start_id),
                    )
                elif sk.startswith("private:"):
                    m_row = await self._db.fetchone(
                        """
                        SELECT MAX(id) AS max_id,
                               MIN(created_at) AS min_ts,
                               MAX(created_at) AS max_ts
                        FROM messages
                        WHERE group_id IS NULL AND user_id = ? AND id >= ?
                        """,
                        (sk[8:], start_id),
                    )
                else:
                    m_row = None
            except sqlite3.OperationalError:
                m_row = None
            if m_row is not None and m_row["max_id"] is not None:
                end_id = max(start_id, int(m_row["max_id"]))
                if m_row["min_ts"] is not None:
                    started_at = float(m_row["min_ts"])
                if m_row["max_ts"] is not None:
                    ended_at = float(m_row["max_ts"])
            await self._db.execute(
                """
                INSERT OR IGNORE INTO episodes (
                    episode_id, session_key, start_msg_id, end_msg_id,
                    started_at, ended_at, open_reason, continuity_probability
                )
                VALUES (?, ?, ?, ?, ?, ?, 'migrated', NULL)
                """,
                (ep_id, sk, start_id, end_id, started_at, ended_at),
            )

    async def _upsert_episode(
        self,
        *,
        session_key: str,
        episode_id: int,
        start_msg_id: int,
        end_msg_id: int,
        started_at: float,
        ended_at: float,
        open_reason: str = "",
        continuity_probability: float | None = None,
    ) -> None:
        s_id = int(start_msg_id)
        e_id = max(s_id, int(end_msg_id))
        await self._db.execute(
            """
            INSERT INTO episodes (
                episode_id, session_key, start_msg_id, end_msg_id,
                started_at, ended_at, open_reason, continuity_probability
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_key, episode_id) DO UPDATE SET
                start_msg_id = MIN(start_msg_id, excluded.start_msg_id),
                end_msg_id = MAX(end_msg_id, excluded.end_msg_id),
                ended_at = MAX(ended_at, excluded.ended_at),
                open_reason = CASE
                    WHEN open_reason = '' THEN excluded.open_reason
                    ELSE open_reason
                END,
                continuity_probability = COALESCE(
                    continuity_probability, excluded.continuity_probability
                )
            """,
            (
                int(episode_id),
                session_key,
                s_id,
                e_id,
                float(started_at),
                float(ended_at),
                open_reason,
                continuity_probability,
            ),
        )

    async def _extend_episode(
        self,
        *,
        session_key: str,
        episode_id: int,
        end_msg_id: int | None,
        ended_at: float,
        fallback_start_msg_id: int = 0,
    ) -> None:
        if end_msg_id is not None and int(end_msg_id) > 0:
            res = await self._db.execute(
                """
                UPDATE episodes
                SET end_msg_id = MAX(end_msg_id, ?),
                    ended_at = MAX(ended_at, ?)
                WHERE session_key = ? AND episode_id = ?
                """,
                (int(end_msg_id), float(ended_at), session_key, int(episode_id)),
            )
            if res.rowcount == 0 and fallback_start_msg_id > 0:
                start_id = min(int(fallback_start_msg_id), int(end_msg_id))
                await self._upsert_episode(
                    session_key=session_key,
                    episode_id=episode_id,
                    start_msg_id=start_id,
                    end_msg_id=max(start_id, int(end_msg_id)),
                    started_at=float(ended_at),
                    ended_at=float(ended_at),
                )
        else:
            await self._db.execute(
                """
                UPDATE episodes
                SET ended_at = MAX(ended_at, ?)
                WHERE session_key = ? AND episode_id = ?
                """,
                (float(ended_at), session_key, int(episode_id)),
            )

    async def list_episodes_for_range(
        self,
        session_key: str,
        min_msg_id: int,
        max_msg_id: int,
    ) -> list[dict[str, Any]]:
        """List episode intervals overlapping ``[min_msg_id, max_msg_id]``."""
        lo = int(min_msg_id)
        hi = int(max_msg_id)
        if hi < lo:
            return []
        active_row = await self._db.fetchone(
            "SELECT episode_id FROM sessions WHERE session_key = ?",
            (session_key,),
        )
        active_ep_id = (
            int(active_row["episode_id"])
            if active_row is not None and active_row["episode_id"] is not None
            else None
        )
        rows = await self._db.fetchall(
            """
            SELECT episode_id, session_key, start_msg_id, end_msg_id,
                   started_at, ended_at, open_reason, end_reason,
                   continuity_probability
            FROM episodes
            WHERE session_key = ?
              AND end_msg_id >= ?
              AND start_msg_id <= ?
            ORDER BY start_msg_id ASC, episode_id ASC
            """,
            (session_key, lo, hi),
        )
        return [
            {
                "episode_id": int(r["episode_id"]),
                "session_key": str(r["session_key"]),
                "start_msg_id": int(r["start_msg_id"]),
                "end_msg_id": int(r["end_msg_id"]),
                "started_at": float(r["started_at"]),
                "ended_at": float(r["ended_at"]),
                "open_reason": str(r["open_reason"]),
                "end_reason": str(r["end_reason"]),
                "continuity_probability": (
                    float(r["continuity_probability"])
                    if r["continuity_probability"] is not None
                    else None
                ),
                "is_active": active_ep_id is not None
                and int(r["episode_id"]) == active_ep_id,
            }
            for r in rows
        ]

    async def get_or_create(
        self,
        session_key: str,
        *,
        now: int | None = None,
    ) -> SessionRecord:
        """Return an existing session row or atomically create one with defaults.

        Args:
            session_key: Canonical session identifier (``group:{id}`` or
                ``private:{id}``).
            now: Optional Unix timestamp in seconds for initial ``updated_at``.

        Returns:
            The persisted :class:`SessionRecord`.
        """
        sess_cols = await self._session_columns()
        row = await self._db.fetchone(
            f"SELECT {sess_cols} FROM sessions WHERE session_key = ?",
            (session_key,),
        )
        if row is not None:
            return _row_to_session(row)

        ts = int(time.time()) if now is None else int(now)
        await self._db.execute(
            """
            INSERT OR IGNORE INTO sessions (
                session_key, episode_id, episode_start_id, window_start_id,
                last_message_at, last_extracted_id, profile_snapshot, updated_at
            )
            VALUES (?, 1, 0, 0, 0, 0, '', ?)
            """,
            (session_key, ts),
        )
        row = await self._db.fetchone(
            f"SELECT {sess_cols} FROM sessions WHERE session_key = ?",
            (session_key,),
        )
        assert row is not None
        return _row_to_session(row)

    async def touch(
        self,
        session_key: str,
        *,
        now: int | None = None,
    ) -> None:
        """Update ``updated_at`` for a session, creating it if absent."""
        ts = int(time.time()) if now is None else int(now)
        await self._db.execute(
            """
            INSERT INTO sessions (
                session_key, episode_id, episode_start_id, window_start_id,
                last_message_at, last_extracted_id, profile_snapshot, updated_at
            )
            VALUES (?, 1, 0, 0, 0, 0, '', ?)
            ON CONFLICT(session_key) DO UPDATE SET
                updated_at = excluded.updated_at
            """,
            (session_key, ts),
        )

    async def record_turn(
        self,
        session_key: str,
        *,
        message_at: int,
        message_id: int | None = None,
        now: int | None = None,
    ) -> None:
        """Monotonically advance ``last_message_at`` and refresh ``updated_at``.

        Args:
            session_key: Canonical session identifier.
            message_at: Message timestamp in seconds.
            message_id: Optional latest persisted ``messages.id`` for the turn.
            now: Optional Unix timestamp in seconds for ``updated_at``. When
                omitted, stays in the message timestamp domain using
                ``MAX(updated_at, message_at)``.
        """
        msg_ts = int(message_at)
        if now is None:
            await self._db.execute(
                """
                INSERT INTO sessions (
                    session_key, episode_id, episode_start_id, window_start_id,
                    last_message_at, last_extracted_id, profile_snapshot, updated_at
                )
                VALUES (?, 1, 0, 0, ?, 0, '', ?)
                ON CONFLICT(session_key) DO UPDATE SET
                    last_message_at = MAX(last_message_at, excluded.last_message_at),
                    updated_at = MAX(updated_at, excluded.updated_at)
                """,
                (session_key, msg_ts, msg_ts),
            )
        else:
            ts = int(now)
            await self._db.execute(
                """
                INSERT INTO sessions (
                    session_key, episode_id, episode_start_id, window_start_id,
                    last_message_at, last_extracted_id, profile_snapshot, updated_at
                )
                VALUES (?, 1, 0, 0, ?, 0, '', ?)
                ON CONFLICT(session_key) DO UPDATE SET
                    last_message_at = MAX(last_message_at, excluded.last_message_at),
                    updated_at = excluded.updated_at
                """,
                (session_key, msg_ts, ts),
            )
        if not session_key.startswith("group:"):
            ep_row = await self._db.fetchone(
                "SELECT episode_id, episode_start_id FROM sessions "
                "WHERE session_key = ?",
                (session_key,),
            )
            if ep_row is not None:
                await self._extend_episode(
                    session_key=session_key,
                    episode_id=int(ep_row["episode_id"]),
                    end_msg_id=message_id,
                    ended_at=float(msg_ts),
                    fallback_start_msg_id=int(ep_row["episode_start_id"]),
                )

    async def record_proactive_turn(
        self,
        session_key: str,
        *,
        message_id: int | None,
        now: int | None = None,
        consolidator_enqueue: Callable[[ClosedEpisode], Any] | None = None,
    ) -> ClosedEpisode | None:
        """Record an outbound proactive/owner-channel turn with episode hygiene.

        - Cold sessions (missing row or ``episode_start_id == 0``) initialize
          ``episode_start_id = window_start_id = message_id`` and insert an
          ``episodes`` row so ``min_protected_message_id()`` never stalls at 0.
        - Existing sessions past ``idle_timeout`` or ``hard_timeout`` close the
          previous episode (optionally enqueueing it for consolidation) and
          open a fresh episode anchored at ``message_id``.
        """
        ts = int(time.time()) if now is None else int(now)
        msg_id = (
            int(message_id)
            if isinstance(message_id, int)
            and not isinstance(message_id, bool)
            and message_id > 0
            else 0
        )
        if session_key.startswith("group:"):
            await self.record_turn(
                session_key,
                message_at=ts,
                message_id=message_id,
                now=ts,
            )
            return None
        elif session_key.startswith("private:"):
            is_group, group_id, user_id = False, None, session_key[8:]
        else:
            is_group, group_id, user_id = False, None, session_key

        sess_cols = await self._session_columns()
        row = await self._db.fetchone(
            f"SELECT {sess_cols} FROM sessions WHERE session_key = ?",
            (session_key,),
        )
        session = _row_to_session(row) if row is not None else None

        # Case 1: Cold session (no row or uninitialized episode_start_id == 0).
        if session is None or session.episode_start_id <= 0:
            if msg_id <= 0:
                return None
            ep_id = max(1, session.episode_id) if session is not None else 1
            next_ext = max(
                session.last_extracted_id if session is not None else 0,
                max(0, msg_id - 1),
            )
            last_at = max(session.last_message_at if session is not None else 0, ts)
            upd_at = max(session.updated_at if session is not None else 0, ts)
            await self._db.execute(
                "INSERT INTO sessions ("
                "session_key, episode_id, episode_start_id, window_start_id, "
                "last_message_at, last_extracted_id, profile_snapshot, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, '', ?) "
                "ON CONFLICT(session_key) DO UPDATE SET "
                "episode_id = excluded.episode_id, "
                "episode_start_id = excluded.episode_start_id, "
                "window_start_id = excluded.window_start_id, "
                "last_message_at = MAX(last_message_at, excluded.last_message_at), "
                "last_extracted_id = "
                "MAX(last_extracted_id, excluded.last_extracted_id), "
                "updated_at = MAX(updated_at, excluded.updated_at)",
                (session_key, ep_id, msg_id, msg_id, last_at, next_ext, upd_at),
            )
            await self._upsert_episode(
                session_key=session_key,
                episode_id=ep_id,
                start_msg_id=msg_id,
                end_msg_id=msg_id,
                started_at=float(ts),
                ended_at=float(ts),
                open_reason="proactive",
                continuity_probability=None,
            )
            return None

        # Case 2: Existing active session — check idle/hard timeout boundary.
        cfg = self._config
        idle_sec = (
            cfg.group_idle_timeout_minutes
            if is_group
            else cfg.private_idle_timeout_minutes
        ) * 60
        hard_sec = (
            cfg.group_hard_timeout_hours if is_group else cfg.private_hard_timeout_hours
        ) * 3600
        gap = max(0, ts - session.last_message_at)
        timed_out = session.last_message_at > 0 and (gap >= idle_sec or gap >= hard_sec)
        if timed_out and msg_id > 0:
            bounds = await self._fetch_episode_bounds(
                group_id=group_id,
                user_id=user_id,
                start_id=session.episode_start_id,
                end_id=max(session.episode_start_id, msg_id - 1),
            )
            closed_ep = (
                ClosedEpisode(
                    session_key,
                    group_id,
                    user_id,
                    session.episode_id,
                    bounds[0],
                    bounds[1],
                    ts,
                )
                if bounds is not None
                else None
            )
            next_ep = session.episode_id + 1
            next_ext = (
                session.last_extracted_id
                if consolidator_enqueue is not None and closed_ep is not None
                else max(session.last_extracted_id, max(0, msg_id - 1))
            )
            await self._db.execute(
                "UPDATE sessions SET episode_id = ?, episode_start_id = ?, "
                "window_start_id = ?, last_message_at = MAX(last_message_at, ?), "
                "last_extracted_id = ?, profile_snapshot = '', "
                "injected_speaker_ids_json = '[]', "
                "known_bot_user_ids_json = '[]', updated_at = MAX(updated_at, ?) "
                "WHERE session_key = ?",
                (next_ep, msg_id, msg_id, ts, next_ext, ts, session_key),
            )
            await self._upsert_episode(
                session_key=session_key,
                episode_id=next_ep,
                start_msg_id=msg_id,
                end_msg_id=msg_id,
                started_at=float(ts),
                ended_at=float(ts),
                open_reason="proactive_timeout",
                continuity_probability=None,
            )
            if closed_ep is not None and consolidator_enqueue is not None:
                res = consolidator_enqueue(closed_ep)
                if inspect.isawaitable(res):
                    await res
            return closed_ep

        # Case 3: Active episode within timeout -> extend normally.
        await self.record_turn(
            session_key,
            message_at=ts,
            message_id=message_id,
            now=ts,
        )
        return None

    async def update_window(
        self,
        session_key: str,
        *,
        window_start_id: int,
        now: int | None = None,
    ) -> None:
        """Advance ``window_start_id`` while preserving episode metadata.

        Args:
            session_key: Canonical session identifier.
            window_start_id: New non-negative active window start cursor.
            now: Optional Unix timestamp in seconds for ``updated_at``.

        Raises:
            ValueError: If ``window_start_id`` is negative.
        """
        if window_start_id < 0:
            raise ValueError(
                f"window_start_id must be non-negative, got {window_start_id}."
            )
        ts = int(time.time()) if now is None else int(now)
        await self._db.execute(
            """
            INSERT INTO sessions (
                session_key, episode_id, episode_start_id, window_start_id,
                last_message_at, last_extracted_id, profile_snapshot, updated_at
            )
            VALUES (?, 1, 0, ?, 0, 0, '', ?)
            ON CONFLICT(session_key) DO UPDATE SET
                window_start_id = excluded.window_start_id,
                updated_at = excluded.updated_at
            """,
            (session_key, int(window_start_id), ts),
        )

    async def advance_extracted_cursor(
        self,
        session_key: str,
        last_extracted_id: int,
        *,
        now: int | None = None,
    ) -> None:
        """Monotonically advance ``last_extracted_id`` for a session.

        Args:
            session_key: Canonical session identifier.
            last_extracted_id: Non-negative extracted message ID watermark.
            now: Optional Unix timestamp in seconds for ``updated_at``.

        Raises:
            ValueError: If ``last_extracted_id`` is negative.
        """
        if last_extracted_id < 0:
            raise ValueError(
                f"last_extracted_id must be non-negative, got {last_extracted_id}."
            )
        ts = int(time.time()) if now is None else int(now)
        await self._db.execute(
            """
            INSERT INTO sessions (
                session_key, episode_id, episode_start_id, window_start_id,
                last_message_at, last_extracted_id, profile_snapshot, updated_at
            )
            VALUES (?, 1, 0, 0, 0, ?, '', ?)
            ON CONFLICT(session_key) DO UPDATE SET
                last_extracted_id = MAX(last_extracted_id, excluded.last_extracted_id),
                updated_at = excluded.updated_at
            """,
            (session_key, int(last_extracted_id), ts),
        )

    async def set_injected_speakers(
        self,
        session_key: str,
        user_ids: Sequence[str],
        *,
        now: int | None = None,
    ) -> tuple[str, ...]:
        """Replace the current episode's injected speaker ID list."""
        normalized = _normalize_injected_speaker_ids(user_ids)
        payload = json.dumps(list(normalized), ensure_ascii=False)
        ts = int(time.time()) if now is None else int(now)
        await self._db.execute(
            """
            INSERT INTO sessions (
                session_key, episode_id, episode_start_id, window_start_id,
                last_message_at, last_extracted_id, profile_snapshot,
                injected_speaker_ids_json, updated_at
            )
            VALUES (?, 1, 0, 0, 0, 0, '', ?, ?)
            ON CONFLICT(session_key) DO UPDATE SET
                injected_speaker_ids_json = excluded.injected_speaker_ids_json,
                updated_at = MAX(updated_at, excluded.updated_at)
            """,
            (session_key, payload, ts),
        )
        return normalized

    async def record_injected_speakers(
        self,
        session_key: str,
        user_ids: Sequence[str],
        *,
        now: int | None = None,
    ) -> tuple[str, ...]:
        """Append newly injected speaker IDs for the current episode without dupes."""
        additions = _normalize_injected_speaker_ids(user_ids)
        ts = int(time.time()) if now is None else int(now)
        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                "SELECT injected_speaker_ids_json FROM sessions WHERE session_key = ?",
                (session_key,),
            )
            existing = (
                _parse_injected_speaker_ids_json(row["injected_speaker_ids_json"])
                if row is not None
                else ()
            )
            if not additions:
                return existing
            merged = _normalize_injected_speaker_ids([*existing, *additions])
            if row is not None and merged == existing:
                return existing
            payload = json.dumps(list(merged), ensure_ascii=False)
            await tx.execute(
                """
                INSERT INTO sessions (
                    session_key, episode_id, episode_start_id, window_start_id,
                    last_message_at, last_extracted_id, profile_snapshot,
                    injected_speaker_ids_json, updated_at
                )
                VALUES (?, 1, 0, 0, 0, 0, '', ?, ?)
                ON CONFLICT(session_key) DO UPDATE SET
                    injected_speaker_ids_json = excluded.injected_speaker_ids_json,
                    updated_at = MAX(updated_at, excluded.updated_at)
                """,
                (session_key, payload, ts),
            )
        return merged

    async def min_protected_message_id(
        self,
        *,
        active_since: int | None = None,
    ) -> int | None:
        """Return the lowest message ID still protected by active session cursors.

        Computes
        ``MIN(MIN(window_start_id, last_extracted_id, CASE WHEN episode_start_id > 0
        THEN episode_start_id ELSE window_start_id END))`` across ``sessions``
        so expired message cleanup never deletes messages still needed by an
        active context window, open episode, or pending extraction.

        Args:
            active_since: Optional inclusive timestamp lower bound applied to
                ``MAX(updated_at, last_message_at)`` so dormant sessions do not
                block retention cleanup indefinitely.

        Returns:
            Minimum protected message ID, or ``None`` if no matching sessions exist.
        """
        sql = """
            SELECT MIN(
                MIN(
                    window_start_id,
                    last_extracted_id,
                    CASE
                        WHEN episode_start_id > 0 THEN episode_start_id
                        ELSE window_start_id
                    END
                )
            ) AS min_id
            FROM sessions
        """
        params: tuple[Any, ...] = ()
        if active_since is not None:
            sql += " WHERE MAX(updated_at, last_message_at) >= ?"
            params = (int(active_since),)
        row = await self._db.fetchone(sql, params)
        if row is None or row["min_id"] is None:
            return None
        return int(row["min_id"])

    async def _find_cluster_start_id(
        self,
        *,
        group_id: str | None,
        user_id: str,
        floor_id: int,
        batch_min_id: int,
        batch_first_ts: int,
        include_dry_run: bool = False,
    ) -> int:
        """Walk backwards from ``batch_min_id`` to absorb user lead-in rows."""
        if batch_min_id <= floor_id:
            return batch_min_id

        query_limit = self._config.lead_in_max_messages + 1
        dry_clause = (
            " AND recalled = 0"
            if include_dry_run
            else " AND is_dry_run = 0 AND recalled = 0"
        )
        msg_cols = await self._message_columns()
        if group_id is not None:
            rows = await self._db.fetchall(
                f"""
                SELECT {msg_cols}
                FROM messages
                WHERE group_id = ? AND id >= ? AND id < ?{dry_clause}
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(group_id), int(floor_id), int(batch_min_id), query_limit),
            )
        else:
            rows = await self._db.fetchall(
                f"""
                SELECT {msg_cols}
                FROM messages
                WHERE group_id IS NULL
                  AND user_id = ?
                  AND id >= ?
                  AND id < ?{dry_clause}
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(user_id), int(floor_id), int(batch_min_id), query_limit),
            )

        cluster_start_id = batch_min_id
        next_ts = batch_first_ts
        taken = 0
        for row in rows:
            if taken >= self._config.lead_in_max_messages:
                break
            rec = _row_to_message(row)
            if rec.role != "user" or not rec.content.strip():
                break
            if (next_ts - rec.created_at) > self._config.lead_in_gap_sec:
                break
            cluster_start_id = rec.id
            next_ts = rec.created_at
            taken += 1
        return cluster_start_id

    async def _fetch_tail_messages(
        self,
        *,
        group_id: str | None,
        user_id: str,
        start_id: int,
        end_id: int,
        limit: int,
        include_dry_run: bool = False,
    ) -> list[MessageRecord]:
        """Fetch up to ``limit`` non-empty tail rows in ``[start_id, end_id]``."""
        if end_id < start_id or limit <= 0:
            return []
        dry_clause = (
            "\n                  AND recalled = 0"
            if include_dry_run
            else (
                "\n                  AND is_dry_run = 0"
                "\n                  AND recalled = 0"
            )
        )
        msg_cols = await self._message_columns()
        non_empty_clause = (
            "(length(trim(content)) > 0 "
            "OR (role = 'assistant' AND media_json NOT IN ('', '[]')))"
            if self._has_media_json_col
            else "length(trim(content)) > 0"
        )
        if group_id is not None:
            rows = await self._db.fetchall(
                f"""
                SELECT {msg_cols}
                FROM messages
                WHERE group_id = ?
                  AND id >= ?
                  AND id <= ?
                  AND {non_empty_clause}{dry_clause}
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(group_id), int(start_id), int(end_id), int(limit)),
            )
        else:
            rows = await self._db.fetchall(
                f"""
                SELECT {msg_cols}
                FROM messages
                WHERE group_id IS NULL
                  AND user_id = ?
                  AND id >= ?
                  AND id <= ?
                  AND {non_empty_clause}{dry_clause}
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(user_id), int(start_id), int(end_id), int(limit)),
            )
        rows.reverse()
        return [_row_to_message(row) for row in rows]

    async def _fetch_episode_bounds(
        self,
        *,
        group_id: str | None,
        user_id: str,
        start_id: int,
        end_id: int,
    ) -> tuple[int, int] | None:
        """Return ``(min_id, max_id)`` of chat rows within ``[start_id, end_id]``."""
        if end_id < start_id:
            return None
        if group_id is not None:
            row = await self._db.fetchone(
                """
                SELECT MIN(id) AS min_id, MAX(id) AS max_id
                FROM messages
                WHERE group_id = ? AND id >= ? AND id <= ?
                """,
                (str(group_id), int(start_id), int(end_id)),
            )
        else:
            row = await self._db.fetchone(
                """
                SELECT MIN(id) AS min_id, MAX(id) AS max_id
                FROM messages
                WHERE group_id IS NULL AND user_id = ? AND id >= ? AND id <= ?
                """,
                (str(user_id), int(start_id), int(end_id)),
            )
        if row is None or row["min_id"] is None or row["max_id"] is None:
            return None
        return int(row["min_id"]), int(row["max_id"])

    async def _load_initial_profile_and_speakers(
        self,
        profile_loader: (
            Callable[[], Awaitable[str | tuple[str, Sequence[str]]]] | None
        ),
        initial_injected_speakers_loader: (
            Callable[[], Awaitable[Sequence[str]]] | None
        ),
    ) -> tuple[str, tuple[str, ...]]:
        snapshot = ""
        injected: tuple[str, ...] = ()
        if profile_loader is not None:
            loaded = await profile_loader()
            if isinstance(loaded, tuple):
                raw_snap, raw_ids = loaded
                snapshot = str(raw_snap).strip()
                injected = _normalize_injected_speaker_ids(raw_ids)
            else:
                snapshot = str(loaded).strip()
        if initial_injected_speakers_loader is not None:
            extra = _normalize_injected_speaker_ids(
                await initial_injected_speakers_loader()
            )
            injected = _normalize_injected_speaker_ids([*injected, *extra])
        return snapshot, injected

    async def resolve_episode(
        self,
        *,
        session_key: str,
        group_id: str | None,
        user_id: str,
        batch_messages: Sequence[Any],
        jev_client: JevClient | None = None,
        profile_loader: (
            Callable[[], Awaitable[str | tuple[str, Sequence[str]]]] | None
        ) = None,
        initial_injected_speakers_loader: (
            Callable[[], Awaitable[Sequence[str]]] | None
        ) = None,
        known_bot_user_ids_loader: (
            Callable[[], Awaitable[Sequence[str]]] | None
        ) = None,
        advance_extracted_on_close: bool = True,
        include_dry_run: bool = False,
    ) -> EpisodeResolution:
        """Decide whether an inbound batch continues or starts a new episode.

        All timeout comparisons stay strictly in the message timestamp domain.
        External network or profile-loading I/O is always performed outside
        SQLite transactions.

        Args:
            session_key: Canonical session identifier.
            group_id: Group QQ ID for group chat, or ``None`` for private chat.
            user_id: Peer/sender QQ ID.
            batch_messages: Non-empty sequence of inbound messages with
                ``db_id``, ``timestamp``, ``content``, ``sender_name``,
                ``user_id``, and optional ``reply_to_message_id``.
            jev_client: Optional :class:`JevClient` used for continuity checks
                when idle timeout is exceeded but hard timeout is not reached.
            profile_loader: Optional async callback returning the rendered
                profile Markdown snapshot to freeze at episode start.
            advance_extracted_on_close: When ``True``, advances
                ``last_extracted_id`` to the closed episode's ``end_msg_id``;
                pass ``False`` when an asynchronous extractor callback owns
                extraction cursor advancement.

        Returns:
            :class:`EpisodeResolution` with the updated :class:`SessionRecord`,
            ``new_episode`` flag, decision ``reason``, optional continuity
            probability, and optional :class:`ClosedEpisode`.

        Raises:
            ValueError: If ``batch_messages`` is empty.
        """
        if not batch_messages:
            raise ValueError("batch_messages must not be empty.")

        batch_ts = max(int(m.timestamp) for m in batch_messages)
        batch_first_ts = min(int(m.timestamp) for m in batch_messages)
        batch_min_id = min(int(m.db_id) for m in batch_messages)
        batch_max_id = max(int(m.db_id) for m in batch_messages)

        session = await self.get_or_create(session_key, now=batch_ts)

        # Case 1: Brand-new / unengaged session.
        if session.last_message_at == 0:
            cluster_start_id = await self._find_cluster_start_id(
                group_id=group_id,
                user_id=user_id,
                floor_id=session.window_start_id,
                batch_min_id=batch_min_id,
                batch_first_ts=batch_first_ts,
            )
            snapshot, injected_speakers = await self._load_initial_profile_and_speakers(
                profile_loader,
                initial_injected_speakers_loader,
            )
            known_bots = (
                _normalize_injected_speaker_ids(await known_bot_user_ids_loader())
                if known_bot_user_ids_loader is not None
                else ()
            )
            injected_json = json.dumps(list(injected_speakers), ensure_ascii=False)
            known_bots_json = json.dumps(list(known_bots), ensure_ascii=False)
            next_episode_id = max(1, session.episode_id)
            next_extracted = max(
                session.last_extracted_id,
                max(0, cluster_start_id - 1),
            )
            updated = SessionRecord(
                session_key=session_key,
                episode_id=next_episode_id,
                episode_start_id=cluster_start_id,
                window_start_id=cluster_start_id,
                last_message_at=batch_ts,
                last_extracted_id=next_extracted,
                profile_snapshot=snapshot,
                updated_at=batch_ts,
                injected_speaker_ids=injected_speakers,
                known_bot_user_ids=known_bots,
            )
            await self._db.execute(
                """
                UPDATE sessions
                SET episode_id = ?,
                    episode_start_id = ?,
                    window_start_id = ?,
                    last_message_at = ?,
                    last_extracted_id = ?,
                    profile_snapshot = ?,
                    injected_speaker_ids_json = ?,
                    known_bot_user_ids_json = ?,
                    updated_at = ?
                WHERE session_key = ?
                """,
                (
                    updated.episode_id,
                    updated.episode_start_id,
                    updated.window_start_id,
                    updated.last_message_at,
                    updated.last_extracted_id,
                    updated.profile_snapshot,
                    injected_json,
                    known_bots_json,
                    updated.updated_at,
                    session_key,
                ),
            )
            await self._upsert_episode(
                session_key=session_key,
                episode_id=updated.episode_id,
                start_msg_id=cluster_start_id,
                end_msg_id=max(cluster_start_id, batch_max_id),
                started_at=float(batch_first_ts),
                ended_at=float(batch_ts),
                open_reason="initial",
                continuity_probability=None,
            )
            return EpisodeResolution(
                session=updated,
                new_episode=False,
                reason="initial",
                continuity_probability=None,
                closed_episode=None,
            )

        is_group = group_id is not None
        idle_timeout_sec = (
            self._config.group_idle_timeout_minutes
            if is_group
            else self._config.private_idle_timeout_minutes
        ) * 60
        hard_timeout_sec = (
            self._config.group_hard_timeout_hours
            if is_group
            else self._config.private_hard_timeout_hours
        ) * 3600
        gap = max(0, batch_ts - session.last_message_at)

        # Case 2: Within idle timeout -> continue current episode immediately.
        if gap < idle_timeout_sec:
            next_last_msg = max(session.last_message_at, batch_ts)
            next_updated = max(session.updated_at, batch_ts)
            await self._db.execute(
                """
                UPDATE sessions
                SET last_message_at = ?, updated_at = ?
                WHERE session_key = ?
                """,
                (next_last_msg, next_updated, session_key),
            )
            updated = SessionRecord(
                session_key=session.session_key,
                episode_id=session.episode_id,
                episode_start_id=session.episode_start_id,
                window_start_id=session.window_start_id,
                last_message_at=next_last_msg,
                last_extracted_id=session.last_extracted_id,
                profile_snapshot=session.profile_snapshot,
                updated_at=next_updated,
                injected_speaker_ids=session.injected_speaker_ids,
                compacted_prefix_summary=session.compacted_prefix_summary,
                known_bot_user_ids=session.known_bot_user_ids,
            )
            await self._extend_episode(
                session_key=session_key,
                episode_id=updated.episode_id,
                end_msg_id=batch_max_id,
                ended_at=float(batch_ts),
                fallback_start_msg_id=updated.episode_start_id,
            )
            return EpisodeResolution(
                session=updated,
                new_episode=False,
                reason="within_idle",
                continuity_probability=None,
                closed_episode=None,
            )

        # Case 3: Idle timeout exceeded -> evaluate hard timeout, reply_to, Jev.
        cluster_start_id = await self._find_cluster_start_id(
            group_id=group_id,
            user_id=user_id,
            floor_id=session.window_start_id,
            batch_min_id=batch_min_id,
            batch_first_ts=batch_first_ts,
            include_dry_run=include_dry_run,
        )

        should_continue = False
        reason = ""
        prob: float | None = None
        continuity_debug: dict[str, Any] | None = None

        if gap >= hard_timeout_sec:
            should_continue = False
            reason = "hard_timeout"
        else:
            # Step B: In-window reply_to shortcut (strictly before new cluster).
            for msg in batch_messages:
                raw_reply_id = getattr(msg, "reply_to_message_id", None)
                if not isinstance(raw_reply_id, str) or not raw_reply_id.strip():
                    continue
                target_id = await self._message_store.resolve_platform_message_id(
                    platform_message_id=raw_reply_id,
                    group_id=group_id,
                    user_id=user_id,
                )
                if (
                    target_id is not None
                    and session.window_start_id <= target_id < cluster_start_id
                ):
                    should_continue = True
                    reason = "in_window_reply"
                    break

            # Step C: Jev continuity check against prior episode tail.
            if not should_continue:
                tail = await self._fetch_tail_messages(
                    group_id=group_id,
                    user_id=user_id,
                    start_id=session.window_start_id,
                    end_id=cluster_start_id - 1,
                    limit=self._config.continuity_tail_messages,
                    include_dry_run=include_dry_run,
                )
                if not tail:
                    should_continue = False
                    reason = "hard_timeout"
                elif jev_client is not None:
                    state = {
                        "chat_type": "group" if is_group else "private",
                        "idle_minutes": round(gap / 60.0, 1),
                        "previous_tail": [
                            self._format_transcript_message(r, is_group=is_group)
                            for r in tail
                        ],
                        "new_messages": [
                            line
                            for line in self.format_inbound_batch(
                                batch_messages,
                                is_group=is_group,
                                include_datetime_reminder=False,
                            ).splitlines()
                            if line
                        ],
                    }
                    cont = await jev_client.evaluate_continuity(
                        state,
                        threshold=self._config.continuity_threshold,
                    )
                    prob = cont.probability
                    continuity_debug = {
                        "model": cont.model,
                        "probability": cont.probability,
                        "should_continue": cont.should_continue,
                        "degraded": cont.degraded,
                        "input_payload": cont.input_payload,
                        "raw_response": cont.raw_response,
                    }
                    if cont.degraded:
                        should_continue = False
                        reason = "jev_degraded_new_episode"
                    elif cont.should_continue:
                        should_continue = True
                        reason = "jev_continue"
                    else:
                        should_continue = False
                        reason = "jev_new_episode"
                else:
                    should_continue = False
                    reason = "jev_degraded_new_episode"

        if should_continue:
            next_last_msg = max(session.last_message_at, batch_ts)
            next_updated = max(session.updated_at, batch_ts)
            await self._db.execute(
                """
                UPDATE sessions
                SET last_message_at = ?, updated_at = ?
                WHERE session_key = ?
                """,
                (next_last_msg, next_updated, session_key),
            )
            updated = SessionRecord(
                session_key=session.session_key,
                episode_id=session.episode_id,
                episode_start_id=session.episode_start_id,
                window_start_id=session.window_start_id,
                last_message_at=next_last_msg,
                last_extracted_id=session.last_extracted_id,
                profile_snapshot=session.profile_snapshot,
                updated_at=next_updated,
                injected_speaker_ids=session.injected_speaker_ids,
                compacted_prefix_summary=session.compacted_prefix_summary,
                known_bot_user_ids=session.known_bot_user_ids,
            )
            await self._extend_episode(
                session_key=session_key,
                episode_id=updated.episode_id,
                end_msg_id=batch_max_id,
                ended_at=float(batch_ts),
                fallback_start_msg_id=updated.episode_start_id,
            )
            return EpisodeResolution(
                session=updated,
                new_episode=False,
                reason=reason,
                continuity_probability=prob,
                closed_episode=None,
                continuity_debug=continuity_debug,
            )

        # Start a new episode and close the previous one if non-empty.
        bounds = await self._fetch_episode_bounds(
            group_id=group_id,
            user_id=user_id,
            start_id=session.episode_start_id,
            end_id=cluster_start_id - 1,
        )
        closed_episode: ClosedEpisode | None = None
        if bounds is not None:
            min_id, max_id = bounds
            closed_episode = ClosedEpisode(
                session_key=session_key,
                group_id=group_id,
                user_id=user_id,
                episode_id=session.episode_id,
                start_msg_id=min_id,
                end_msg_id=max_id,
                closed_at=batch_ts,
            )

        snapshot, injected_speakers = await self._load_initial_profile_and_speakers(
            profile_loader,
            initial_injected_speakers_loader,
        )
        known_bots = (
            _normalize_injected_speaker_ids(await known_bot_user_ids_loader())
            if known_bot_user_ids_loader is not None
            else ()
        )
        injected_json = json.dumps(list(injected_speakers), ensure_ascii=False)
        known_bots_json = json.dumps(list(known_bots), ensure_ascii=False)
        next_extracted = (
            max(session.last_extracted_id, closed_episode.end_msg_id)
            if (advance_extracted_on_close and closed_episode is not None)
            else session.last_extracted_id
        )
        next_last_msg = max(session.last_message_at, batch_ts)
        next_updated = max(session.updated_at, batch_ts)
        updated = SessionRecord(
            session_key=session_key,
            episode_id=session.episode_id + 1,
            episode_start_id=cluster_start_id,
            window_start_id=cluster_start_id,
            last_message_at=next_last_msg,
            last_extracted_id=next_extracted,
            profile_snapshot=snapshot,
            updated_at=next_updated,
            injected_speaker_ids=injected_speakers,
            known_bot_user_ids=known_bots,
        )
        await self._db.execute(
            """
            UPDATE sessions
            SET episode_id = ?,
                episode_start_id = ?,
                window_start_id = ?,
                last_message_at = ?,
                last_extracted_id = ?,
                profile_snapshot = ?,
                injected_speaker_ids_json = ?,
                known_bot_user_ids_json = ?,
                updated_at = ?
            WHERE session_key = ?
            """,
            (
                updated.episode_id,
                updated.episode_start_id,
                updated.window_start_id,
                updated.last_message_at,
                updated.last_extracted_id,
                updated.profile_snapshot,
                injected_json,
                known_bots_json,
                updated.updated_at,
                session_key,
            ),
        )
        if closed_episode is not None:
            await self._extend_episode(
                session_key=session_key,
                episode_id=closed_episode.episode_id,
                end_msg_id=closed_episode.end_msg_id,
                ended_at=float(session.last_message_at or batch_ts),
                fallback_start_msg_id=closed_episode.start_msg_id,
            )
        await self._upsert_episode(
            session_key=session_key,
            episode_id=updated.episode_id,
            start_msg_id=cluster_start_id,
            end_msg_id=max(cluster_start_id, batch_max_id),
            started_at=float(batch_first_ts),
            ended_at=float(batch_ts),
            open_reason=reason,
            continuity_probability=prob,
        )
        return EpisodeResolution(
            session=updated,
            new_episode=True,
            reason=reason,
            continuity_probability=prob,
            closed_episode=closed_episode,
            continuity_debug=continuity_debug,
        )

    async def _fetch_active_messages(
        self,
        *,
        group_id: str | None,
        user_id: str,
        window_start_id: int,
        up_to_id: int | None,
        limit: int,
        include_dry_run: bool = False,
    ) -> list[MessageRecord]:
        """Fetch bounded active window messages in ascending ``id`` order."""
        dry_clause = (
            "AND recalled = 0 "
            if include_dry_run
            else "AND is_dry_run = 0 AND recalled = 0 "
        )
        msg_cols = await self._message_columns()
        if group_id is not None:
            if up_to_id is None:
                sql = (
                    f"SELECT {msg_cols} FROM messages "
                    f"WHERE group_id = ? AND id >= ? {dry_clause}"
                    "ORDER BY id DESC LIMIT ?"
                )
                params: tuple[Any, ...] = (str(group_id), window_start_id, limit)
            else:
                sql = (
                    f"SELECT {msg_cols} FROM messages "
                    f"WHERE group_id = ? AND id >= ? AND id <= ? {dry_clause}"
                    "ORDER BY id DESC LIMIT ?"
                )
                params = (str(group_id), window_start_id, int(up_to_id), limit)
        else:
            if up_to_id is None:
                sql = (
                    f"SELECT {msg_cols} FROM messages "
                    f"WHERE group_id IS NULL AND user_id = ? AND id >= ? {dry_clause}"
                    "ORDER BY id DESC LIMIT ?"
                )
                params = (str(user_id), window_start_id, limit)
            else:
                sql = (
                    f"SELECT {msg_cols} FROM messages "
                    "WHERE group_id IS NULL AND user_id = ? AND id >= ? AND id <= ? "
                    f"{dry_clause}ORDER BY id DESC LIMIT ?"
                )
                params = (str(user_id), window_start_id, int(up_to_id), limit)

        rows = await self._db.fetchall(sql, params)
        rows.reverse()
        return [_row_to_message(row) for row in rows]

    async def _fetch_range_messages(
        self,
        *,
        group_id: str | None,
        user_id: str,
        start_id: int,
        up_to_id: int | None,
        include_later_assistant: bool = False,
        include_dry_run: bool = False,
    ) -> list[MessageRecord]:
        """Fetch all messages in ``[start_id, up_to_id]`` ordered ascending.

        When ``include_later_assistant`` is True for a group chat with an
        explicit ``up_to_id``, also includes persisted ``role='assistant'``
        rows with ``id > up_to_id`` so PK-inverted replies remain visible.
        """
        dry_clause = (
            "AND recalled = 0 "
            if include_dry_run
            else "AND is_dry_run = 0 AND recalled = 0 "
        )
        msg_cols = await self._message_columns()
        if group_id is not None:
            if up_to_id is None:
                sql = (
                    f"SELECT {msg_cols} FROM messages "
                    f"WHERE group_id = ? AND id >= ? {dry_clause}"
                    "ORDER BY id ASC"
                )
                params: tuple[Any, ...] = (str(group_id), start_id)
            elif include_later_assistant:
                sql = (
                    f"SELECT {msg_cols} FROM messages "
                    "WHERE group_id = ? AND id >= ? "
                    f"AND (id <= ? OR role = 'assistant') {dry_clause}"
                    "ORDER BY id ASC"
                )
                params = (str(group_id), start_id, int(up_to_id))
            else:
                sql = (
                    f"SELECT {msg_cols} FROM messages "
                    f"WHERE group_id = ? AND id >= ? AND id <= ? {dry_clause}"
                    "ORDER BY id ASC"
                )
                params = (str(group_id), start_id, int(up_to_id))
        else:
            if up_to_id is None:
                sql = (
                    f"SELECT {msg_cols} FROM messages "
                    f"WHERE group_id IS NULL AND user_id = ? AND id >= ? {dry_clause}"
                    "ORDER BY id ASC"
                )
                params = (str(user_id), start_id)
            else:
                sql = (
                    f"SELECT {msg_cols} FROM messages "
                    "WHERE group_id IS NULL AND user_id = ? AND id >= ? AND id <= ? "
                    f"{dry_clause}ORDER BY id ASC"
                )
                params = (str(user_id), start_id, int(up_to_id))

        rows = await self._db.fetchall(sql, params)
        return [_row_to_message(row) for row in rows]

    def _format_message(
        self,
        rec: MessageRecord,
        *,
        is_group: bool,
        seen_image_hashes: dict[str, str] | None = None,
        owner_ids: AbstractSet[str] = frozenset(),
    ) -> str:
        content = rec.content
        if "[图片识别中]" in content:
            content = content.replace("[图片识别中]", "[图片]")
        if "[表情包识别中]" in content:
            content = content.replace("[表情包识别中]", "[表情包]")
        content = format_content_with_duplicate_image_tags(
            content,
            rec.media,
            sender_name=rec.sender_name,
            seen_image_hashes=seen_image_hashes,
        )
        if is_group and rec.role == "user":
            hh_mm = datetime.fromtimestamp(rec.created_at, tz=self._tz).strftime(
                "%H:%M"
            )
            return f"[{rec.sender_name}({rec.user_id}) {hh_mm}]: {content}"
        if not is_group and rec.role == "user":
            badge = resolve_sender_identity_badge(
                user_id=rec.user_id,
                owner_ids=owner_ids,
                is_group=False,
            )
            if badge:
                return f"{badge} {content}"
        return content

    def _format_transcript_message(self, rec: MessageRecord, *, is_group: bool) -> str:
        """Format a message for plain-text transcript inputs (e.g. Jev continuity)."""
        if rec.role == "assistant":
            self_label = rec.sender_name.strip() or "Spectra"
            rendered = render_assistant_history(rec.content, rec.media)
            if is_group:
                hh_mm = datetime.fromtimestamp(rec.created_at, tz=self._tz).strftime(
                    "%H:%M"
                )
                return f"[{self_label}(你) {hh_mm}]: {rendered}"
            return f"[{self_label}(你)]: {rendered}"
        return self._format_message(rec, is_group=is_group)

    def format_inbound_batch(
        self,
        messages: Sequence[Any],
        *,
        is_group: bool,
        include_datetime_reminder: bool = True,
        owner_ids: AbstractSet[str] = frozenset(),
    ) -> str:
        """Format an inbound trigger batch as a fallback ``user`` turn."""
        lines: list[str] = []
        for msg in messages:
            content = str(msg.content)
            if not content.strip():
                continue
            if is_group:
                hh_mm = datetime.fromtimestamp(
                    int(msg.timestamp), tz=self._tz
                ).strftime("%H:%M")
                lines.append(f"[{msg.sender_name}({msg.user_id}) {hh_mm}]: {content}")
            else:
                badge = resolve_sender_identity_badge(
                    user_id=str(getattr(msg, "user_id", "") or ""),
                    owner_ids=owner_ids,
                    is_group=False,
                )
                lines.append(f"{badge} {content}" if badge else content)
        if not lines:
            return ""
        text = "\n".join(lines)
        if include_datetime_reminder and self._config.datetime_system_prompt:
            batch_ts = max(int(m.timestamp) for m in messages)
            reminder = format_datetime_reminder(
                batch_ts,
                self._tz,
                self._config.timezone,
            )
            return f"{text}\n{reminder}"
        return text

    async def build_context(
        self,
        *,
        session_key: str,
        group_id: str | None,
        user_id: str,
        system_prompt: str,
        begin_dialogs: Sequence[str] = (),
        up_to_id: int | None = None,
        min_keep_id: int | None = None,
        now: int | None = None,
        include_dry_run: bool = False,
        target_identity_role: str = "",
        owner_ids: AbstractSet[str] = frozenset(),
    ) -> list[dict[str, Any]]:
        """Project a session's active message window into OpenAI chat messages.

        Performs prefix-stable intra-episode block rollover when the active
        window exceeds ``config.window_max_messages`` (advancing only
        ``window_start_id`` while preserving ``episode_start_id`` and
        ``profile_snapshot``), injects optional ``begin_dialogs`` pairs as a
        ``<style-examples>`` section inside ``messages[0]`` (before
        ``profile_snapshot``) without persisting them to SQLite, skips
        empty/whitespace rows and leading assistant turns, and coalesces
        adjacent same-role turns into strict alternating ``user`` /
        ``assistant`` messages starting at ``messages[1]``.

        Args:
            session_key: Canonical session identifier.
            group_id: Group QQ ID for group chat, or ``None`` for private chat.
            user_id: Peer QQ ID (used for private chat message lookup).
            system_prompt: Base persona system prompt text.
            begin_dialogs: Optional even-length sequence of style-example
                messages ordered ``[user_0, assistant_0, ...]`` injected into
                the ``system`` prompt's ``<style-examples>`` block.
            up_to_id: Optional inclusive upper bound on ``messages.id``.
            min_keep_id: Optional inclusive lower bound that rollover must
                never discard (e.g. ``min(m.db_id for m in batch)``).
            now: Optional Unix timestamp in seconds for session creation or
                rollover updates.

        Returns:
            OpenAI-formatted ``messages`` list starting with ``role="system"``.

        Raises:
            ValueError: If ``begin_dialogs`` has odd length or empty items.
        """
        style_examples = format_begin_dialogs_system_section(begin_dialogs)
        session = await self.get_or_create(session_key, now=now)
        effective_start_id = (
            min(session.window_start_id, min_keep_id)
            if min_keep_id is not None
            else session.window_start_id
        )
        fetch_limit = self._config.window_max_messages + 1
        active = await self._fetch_active_messages(
            group_id=group_id,
            user_id=user_id,
            window_start_id=effective_start_id,
            up_to_id=up_to_id,
            limit=fetch_limit,
            include_dry_run=include_dry_run,
        )
        if (
            min_keep_id is not None
            and len(active) == fetch_limit
            and active[0].id > min_keep_id
        ):
            active = await self._fetch_range_messages(
                group_id=group_id,
                user_id=user_id,
                start_id=min_keep_id,
                up_to_id=up_to_id,
                include_dry_run=include_dry_run,
            )

        if len(active) > self._config.window_max_messages:
            keep_idx = len(active) - self._config.window_keep_messages
            if min_keep_id is not None:
                for idx, rec in enumerate(active):
                    if rec.id >= min_keep_id:
                        keep_idx = min(keep_idx, idx)
                        break

            kept = active[keep_idx:]
            while kept and (kept[0].role == "assistant" or not kept[0].content.strip()):
                kept = kept[1:]

            if kept:
                new_start_id = kept[0].id
                if new_start_id > session.window_start_id:
                    await self.update_window(
                        session_key,
                        window_start_id=new_start_id,
                        now=now,
                    )
                active = kept
            else:
                last_user_idx: int | None = None
                for idx in range(len(active) - 1, -1, -1):
                    if active[idx].role == "user" and active[idx].content.strip():
                        last_user_idx = idx
                        break

                if last_user_idx is not None:
                    kept = active[last_user_idx:]
                    new_start_id = kept[0].id
                    if new_start_id > session.window_start_id:
                        await self.update_window(
                            session_key,
                            window_start_id=new_start_id,
                            now=now,
                        )
                    active = kept
                else:
                    next_start_id = active[-1].id + 1
                    if next_start_id > session.window_start_id:
                        await self.update_window(
                            session_key,
                            window_start_id=next_start_id,
                            now=now,
                        )
                    active = []

        sys_parts: list[str] = []
        base_prompt = system_prompt.strip()
        if base_prompt:
            sys_parts.append(base_prompt)
        if style_examples:
            sys_parts.append(style_examples)
        snapshot = session.profile_snapshot.strip()
        if snapshot:
            sys_parts.append(snapshot)
        sys_text = "\n\n".join(sys_parts)

        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_text}]
        prefix_len = 1
        user_block_timestamps: dict[int, int] = {}

        is_group = group_id is not None
        effective_owner_ids: AbstractSet[str] = owner_ids
        if (
            not effective_owner_ids
            and not is_group
            and str(target_identity_role or "").strip().lower() == "owner"
            and str(user_id or "").strip()
        ):
            effective_owner_ids = frozenset({str(user_id).strip()})
        seen_image_hashes: dict[str, str] = {}
        for rec in active:
            if rec.role == "assistant":
                formatted = render_assistant_history(rec.content, rec.media)
                if not formatted:
                    continue
                if len(messages) == prefix_len:
                    continue
            else:
                if not rec.content.strip():
                    continue
                formatted = self._format_message(
                    rec,
                    is_group=is_group,
                    seen_image_hashes=seen_image_hashes,
                    owner_ids=effective_owner_ids,
                )
            if messages[-1]["role"] == rec.role:
                messages[-1]["content"] = f"{messages[-1]['content']}\n{formatted}"
            else:
                messages.append({"role": rec.role, "content": formatted})
            if rec.role == "user":
                user_block_timestamps[len(messages) - 1] = int(rec.created_at)

        if self._config.datetime_system_prompt:
            for idx, last_user_ts in user_block_timestamps.items():
                reminder = format_datetime_reminder(
                    last_user_ts,
                    self._tz,
                    self._config.timezone,
                )
                messages[idx]["content"] = f"{messages[idx]['content']}\n{reminder}"

        if group_id is None and len(messages) > prefix_len:
            identity_reminder = format_private_identity_reminder(target_identity_role)
            if identity_reminder:
                if messages[-1].get("role") == "user":
                    base = str(messages[-1].get("content") or "")
                    messages[-1] = {
                        **messages[-1],
                        "content": f"{base}\n\n{identity_reminder}",
                    }
                else:
                    messages.append({"role": "user", "content": identity_reminder})

        return messages

    async def apply_group_idle_reset(
        self,
        *,
        session_key: str,
        window_start_id: int,
        reason: str,
        active_topics: Sequence[Any] = (),
        now: int | None = None,
    ) -> SessionRecord:
        """Atomically reset a group session window on 3h/6h idle detection."""
        if not session_key.startswith("group:"):
            raise ValueError("apply_group_idle_reset only supports group sessions.")
        ts = int(time.time()) if now is None else int(now)
        win_id = max(0, int(window_start_id))
        session = await self.get_or_create(session_key, now=ts)
        compacted = (
            format_compacted_prefix_summary(active_topics, ())
            if (reason == "idle_hard" and active_topics)
            else ""
        )
        next_ext = max(session.last_extracted_id, max(0, win_id - 1))
        next_updated = max(session.updated_at, ts)
        await self._db.execute(
            "UPDATE sessions SET episode_start_id=0, window_start_id=?, "
            "last_message_at=0, last_extracted_id=?, profile_snapshot='', "
            "injected_speaker_ids_json='[]', compacted_prefix_summary=?, "
            "known_bot_user_ids_json='[]', updated_at=? WHERE session_key=?",
            (
                win_id,
                next_ext,
                compacted,
                next_updated,
                session_key,
            ),
        )
        return SessionRecord(
            session_key,
            session.episode_id,
            0,
            win_id,
            0,
            next_ext,
            "",
            next_updated,
            (),
            compacted,
            (),
        )

    async def prepare_director_group_context(
        self,
        *,
        session_key: str,
        group_id: str,
        batch_messages: Sequence[Any],
        active_topics: Sequence[Any] = (),
        recent_archived_topics: Sequence[Any] = (),
        profile_loader: (
            Callable[[], Awaitable[str | tuple[str, Sequence[str]]]] | None
        ) = None,
        initial_injected_speakers_loader: (
            Callable[[], Awaitable[Sequence[str]]] | None
        ) = None,
        known_bot_user_ids_loader: (
            Callable[[], Awaitable[Sequence[str]]] | None
        ) = None,
        pending_idle_reset_reason: str | None = None,
        sleep_wakeup_ts: int | None = None,
        now: int | None = None,
        include_dry_run: bool = False,
    ) -> DirectorGroupContextState:
        """Maintain 2-tier idle reset & zero-LLM block compaction for group Director."""
        if not session_key.startswith("group:") or not str(group_id).strip():
            raise ValueError(
                "prepare_director_group_context only supports group sessions."
            )
        if not batch_messages:
            raise ValueError("batch_messages must not be empty.")

        gid = str(group_id).strip()
        batch_ts = max(int(m.timestamp) for m in batch_messages)
        ts = batch_ts if now is None else int(now)
        first_new_msg_id = min(int(m.db_id) for m in batch_messages)
        batch_max_id = max(int(m.db_id) for m in batch_messages)

        session = await self.get_or_create(session_key, now=ts)
        next_last_msg = max(session.last_message_at, batch_ts)
        next_updated = max(session.updated_at, ts)

        async def _reset_and_persist(
            win_id: int,
            compacted_summary: str,
            reason: str,
            compacted_flag: bool,
            reset_flag: bool,
            *,
            advance_extracted: bool = True,
        ) -> DirectorGroupContextState:
            snap, inj = await self._load_initial_profile_and_speakers(
                profile_loader, initial_injected_speakers_loader
            )
            known_bots = (
                _normalize_injected_speaker_ids(await known_bot_user_ids_loader())
                if known_bot_user_ids_loader is not None
                else ()
            )
            next_ext = (
                session.last_extracted_id
                if not advance_extracted
                else max(session.last_extracted_id, max(0, win_id - 1))
            )
            await self._db.execute(
                "UPDATE sessions SET episode_start_id=0, window_start_id=?, "
                "last_message_at=?, last_extracted_id=?, profile_snapshot=?, "
                "injected_speaker_ids_json=?, compacted_prefix_summary=?, "
                "known_bot_user_ids_json=?, updated_at=? WHERE session_key=?",
                (
                    int(win_id),
                    next_last_msg,
                    next_ext,
                    snap,
                    json.dumps(list(inj), ensure_ascii=False),
                    compacted_summary,
                    json.dumps(list(known_bots), ensure_ascii=False),
                    next_updated,
                    session_key,
                ),
            )
            rec = SessionRecord(
                session_key,
                session.episode_id,
                0,
                int(win_id),
                next_last_msg,
                next_ext,
                snap,
                next_updated,
                inj,
                compacted_summary,
                known_bots,
            )
            return DirectorGroupContextState(rec, reason, compacted_flag, reset_flag)

        def _pick_keep_start(rows: list[MessageRecord], *, trim_keep: bool) -> int:
            if trim_keep:
                keep_idx = max(0, len(rows) - self._config.group_context_keep_messages)
                for idx, rec in enumerate(rows):
                    if rec.id >= first_new_msg_id:
                        keep_idx = min(keep_idx, idx)
                        break
                kept = rows[keep_idx:]
            else:
                kept = list(rows)
            while kept and (kept[0].role == "assistant" or not kept[0].content.strip()):
                kept = kept[1:]
            if kept:
                return min(kept[0].id, first_new_msg_id)
            return next(
                (
                    r.id
                    for r in reversed(rows)
                    if r.role == "user" and r.content.strip()
                ),
                first_new_msg_id,
            )

        hard_sec = self._config.group_idle_reset_hard_hours * 3600.0
        dry_clause = (
            " AND recalled = 0"
            if include_dry_run
            else " AND is_dry_run = 0 AND recalled = 0"
        )
        wake_ts: int | None = (
            int(sleep_wakeup_ts)
            if sleep_wakeup_ts is not None
            and int(sleep_wakeup_ts) > 0
            and batch_ts >= int(sleep_wakeup_ts)
            else None
        )
        wake_floor_id: int | None = None
        if wake_ts is not None:
            wake_row = await self._db.fetchone(
                "SELECT MIN(id) AS min_id FROM messages "
                f"WHERE group_id = ? AND created_at >= ? AND id <= ?{dry_clause}",
                (gid, wake_ts, int(batch_max_id)),
            )
            if wake_row is not None and wake_row["min_id"] is not None:
                wake_floor_id = int(wake_row["min_id"])
            else:
                wake_floor_id = first_new_msg_id

        has_pre_wake_in_window = False
        if (
            wake_ts is not None
            and wake_floor_id is not None
            and 0 < session.window_start_id < wake_floor_id
        ):
            pre_wake_row = await self._db.fetchone(
                "SELECT 1 FROM messages "
                f"WHERE group_id = ? AND id >= ? AND id < ? "
                f"AND created_at < ?{dry_clause} LIMIT 1",
                (gid, int(session.window_start_id), int(wake_floor_id), wake_ts),
            )
            has_pre_wake_in_window = pre_wake_row is not None

        async def _sleep_wakeup_reset() -> DirectorGroupContextState:
            assert wake_floor_id is not None
            cnt_row = await self._db.fetchone(
                "SELECT COUNT(*) AS cnt FROM messages "
                f"WHERE group_id = ? AND id >= ? AND id <= ?{dry_clause}",
                (gid, int(wake_floor_id), int(batch_max_id)),
            )
            over_max = (
                int(cnt_row["cnt"]) if cnt_row else 0
            ) > self._config.group_context_max_messages
            if over_max:
                rows = await self._fetch_range_messages(
                    group_id=gid,
                    user_id="",
                    start_id=wake_floor_id,
                    up_to_id=batch_max_id,
                    include_dry_run=include_dry_run,
                )
                win_id = max(_pick_keep_start(rows, trim_keep=True), wake_floor_id)
                compacted = format_compacted_prefix_summary(
                    active_topics, list(recent_archived_topics)[:2]
                )
                compacted_flag = True
            else:
                win_id = wake_floor_id
                compacted = ""
                compacted_flag = False
            return await _reset_and_persist(
                win_id,
                compacted,
                "sleep_wakeup",
                compacted_flag,
                True,
                advance_extracted=False,
            )

        if (
            wake_ts is not None
            and wake_floor_id is not None
            and session.last_message_at > 0
            and (session.last_message_at < wake_ts or has_pre_wake_in_window)
        ):
            return await _sleep_wakeup_reset()

        if pending_idle_reset_reason in ("idle_hard", "idle_no_active"):
            if has_pre_wake_in_window:
                return await _sleep_wakeup_reset()
            win_id = (
                session.window_start_id
                if 0 < session.window_start_id <= first_new_msg_id
                else first_new_msg_id
            )
            cnt_row = await self._db.fetchone(
                "SELECT COUNT(*) AS cnt FROM messages "
                f"WHERE group_id = ? AND id >= ? AND id <= ?{dry_clause}",
                (gid, int(win_id), int(batch_max_id)),
            )
            over_max = (
                int(cnt_row["cnt"]) if cnt_row else 0
            ) > self._config.group_context_max_messages
            if over_max:
                rows = await self._fetch_range_messages(
                    group_id=gid,
                    user_id="",
                    start_id=win_id,
                    up_to_id=batch_max_id,
                    include_dry_run=include_dry_run,
                )
                win_id = _pick_keep_start(rows, trim_keep=True)
                compacted = format_compacted_prefix_summary(
                    active_topics, list(recent_archived_topics)[:2]
                )
                compacted_flag = True
            else:
                compacted = session.compacted_prefix_summary or (
                    format_compacted_prefix_summary(active_topics, ())
                    if (pending_idle_reset_reason == "idle_hard" and active_topics)
                    else ""
                )
                compacted_flag = bool(compacted)
            return await _reset_and_persist(
                win_id,
                compacted,
                pending_idle_reset_reason,
                compacted_flag,
                True,
            )

        if session.last_message_at == 0:
            compacted_summary = ""
            compacted_flag = False
            reset_reason = "initial"
            advance_extracted = True
            if 0 < session.window_start_id <= first_new_msg_id:
                effective_start = session.window_start_id
                if wake_floor_id is not None and wake_floor_id > effective_start:
                    effective_start = wake_floor_id
                    if has_pre_wake_in_window:
                        reset_reason = "sleep_wakeup"
                        advance_extracted = False
                cnt_row = await self._db.fetchone(
                    "SELECT COUNT(*) AS cnt FROM messages "
                    f"WHERE group_id = ? AND id >= ? AND id <= ?{dry_clause}",
                    (gid, int(effective_start), int(batch_max_id)),
                )
                over_max = (
                    int(cnt_row["cnt"]) if cnt_row else 0
                ) > self._config.group_context_max_messages
                rows = await self._fetch_range_messages(
                    group_id=gid,
                    user_id="",
                    start_id=effective_start,
                    up_to_id=batch_max_id,
                    include_dry_run=include_dry_run,
                )
                win_id = _pick_keep_start(rows, trim_keep=over_max)
                if wake_floor_id is not None:
                    win_id = max(win_id, wake_floor_id)
                if over_max:
                    compacted_summary = format_compacted_prefix_summary(
                        active_topics, list(recent_archived_topics)[:2]
                    )
                    compacted_flag = True
            else:
                min_created_at = int(batch_ts - hard_sec)
                if wake_ts is not None:
                    min_created_at = max(min_created_at, wake_ts)
                msg_cols = await self._message_columns()
                raw_rows = await self._db.fetchall(
                    f"SELECT {msg_cols} FROM messages WHERE group_id = ? "
                    f"AND id <= ? AND created_at >= ?{dry_clause} "
                    "ORDER BY id DESC LIMIT ?",
                    (
                        gid,
                        int(batch_max_id),
                        min_created_at,
                        self._config.group_context_keep_messages,
                    ),
                )
                raw_rows.reverse()
                win_id = _pick_keep_start(
                    [_row_to_message(r) for r in raw_rows], trim_keep=False
                )
                if wake_floor_id is not None:
                    win_id = max(win_id, wake_floor_id)
            return await _reset_and_persist(
                win_id,
                compacted_summary,
                reset_reason,
                compacted_flag,
                True,
                advance_extracted=advance_extracted,
            )

        prev_row = await self._db.fetchone(
            "SELECT MAX(created_at) AS prev_ts FROM messages "
            f"WHERE group_id = ? AND id < ?{dry_clause}",
            (gid, int(first_new_msg_id)),
        )
        prev_ts = (
            int(prev_row["prev_ts"])
            if prev_row is not None and prev_row["prev_ts"] is not None
            else 0
        )
        idle_sec = max(0, batch_ts - max(session.last_message_at, prev_ts))
        if idle_sec >= hard_sec:
            compacted = (
                format_compacted_prefix_summary(active_topics, ())
                if active_topics
                else ""
            )
            return await _reset_and_persist(
                first_new_msg_id,
                compacted,
                "idle_hard",
                bool(compacted),
                True,
            )

        if (
            not active_topics
            and idle_sec >= self._config.group_idle_reset_no_active_hours * 3600.0
        ):
            return await _reset_and_persist(
                first_new_msg_id, "", "idle_no_active", False, True
            )

        effective_start = session.window_start_id or first_new_msg_id
        cnt_row = await self._db.fetchone(
            "SELECT COUNT(*) AS cnt FROM messages "
            f"WHERE group_id = ? AND id >= ? AND id <= ?{dry_clause}",
            (gid, int(effective_start), int(batch_max_id)),
        )
        if (
            int(cnt_row["cnt"]) if cnt_row else 0
        ) > self._config.group_context_max_messages:
            active = await self._fetch_range_messages(
                group_id=gid,
                user_id="",
                start_id=effective_start,
                up_to_id=batch_max_id,
                include_dry_run=include_dry_run,
            )
            new_start_id = _pick_keep_start(active, trim_keep=True)
            return await _reset_and_persist(
                new_start_id,
                format_compacted_prefix_summary(
                    active_topics, list(recent_archived_topics)[:2]
                ),
                "block_compact",
                True,
                False,
            )

        await self._db.execute(
            "UPDATE sessions SET episode_start_id=0, last_message_at=?, updated_at=? "
            "WHERE session_key=?",
            (next_last_msg, next_updated, session_key),
        )
        return DirectorGroupContextState(
            SessionRecord(
                session.session_key,
                session.episode_id,
                0,
                session.window_start_id,
                next_last_msg,
                session.last_extracted_id,
                session.profile_snapshot,
                next_updated,
                session.injected_speaker_ids,
                session.compacted_prefix_summary,
                session.known_bot_user_ids,
            ),
            "continue",
        )

    async def list_window_message_texts(
        self,
        *,
        group_id: str,
        start_id: int,
        up_to_id: int | None = None,
        include_dry_run: bool = False,
    ) -> list[str]:
        """Return non-empty message texts currently visible in a group window."""
        rows = await self._fetch_range_messages(
            group_id=str(group_id).strip(),
            user_id="",
            start_id=start_id,
            up_to_id=up_to_id,
            include_later_assistant=True,
            include_dry_run=include_dry_run,
        )
        texts: list[str] = []
        for r in rows:
            text = (
                render_assistant_history(r.content, r.media)
                if r.role == "assistant"
                else r.content.strip()
            )
            if text:
                texts.append(text)
        return texts

    def _format_group_speaker_message(
        self,
        rec: MessageRecord,
        *,
        speaker_tracker: _GroupSpeakerNameTracker,
        seen_image_hashes: dict[str, str] | None = None,
        owner_ids: AbstractSet[str] = frozenset(),
        bot_user_ids: AbstractSet[str] = frozenset(),
    ) -> str:
        """Format a group Speaker user message as ``[HH:MM #seq] [身份] 昵称: 内容``."""
        content = rec.content
        if "[图片识别中]" in content:
            content = content.replace("[图片识别中]", "[图片]")
        if "[表情包识别中]" in content:
            content = content.replace("[表情包识别中]", "[表情包]")
        content = format_content_with_duplicate_image_tags(
            content,
            rec.media,
            sender_name=rec.sender_name,
            seen_image_hashes=seen_image_hashes,
        )
        hh_mm = datetime.fromtimestamp(rec.created_at, tz=self._tz).strftime("%H:%M")
        seq_part = (
            f" #{rec.group_seq}"
            if rec.group_seq is not None and rec.group_seq > 0
            else ""
        )
        label = speaker_tracker.resolve(rec.sender_name, rec.user_id)
        badge = resolve_sender_identity_badge(
            user_id=rec.user_id,
            sender_role=rec.sender_role,
            owner_ids=owner_ids,
            bot_user_ids=bot_user_ids,
            is_group=True,
        )
        if badge:
            return f"[{hh_mm}{seq_part}] {badge} {label}: {content}"
        return f"[{hh_mm}{seq_part}] {label}: {content}"

    def _format_group_speaker_fallback_batch(
        self,
        messages: Sequence[Any],
        *,
        speaker_tracker: _GroupSpeakerNameTracker,
        owner_ids: AbstractSet[str] = frozenset(),
        bot_user_ids: AbstractSet[str] = frozenset(),
    ) -> str:
        """Format an inbound group fallback batch in Speaker style."""
        lines: list[str] = []
        for msg in messages:
            content = str(msg.content)
            if not content.strip():
                continue
            hh_mm = datetime.fromtimestamp(int(msg.timestamp), tz=self._tz).strftime(
                "%H:%M"
            )
            raw_seq = getattr(msg, "group_seq", None)
            seq_part = (
                f" #{raw_seq}"
                if isinstance(raw_seq, int)
                and not isinstance(raw_seq, bool)
                and raw_seq > 0
                else ""
            )
            uid = str(getattr(msg, "user_id", "") or "")
            label = speaker_tracker.resolve(
                getattr(msg, "sender_name", ""),
                uid,
            )
            badge = resolve_sender_identity_badge(
                user_id=uid,
                sender_role=str(getattr(msg, "sender_role", "") or ""),
                owner_ids=owner_ids,
                bot_user_ids=bot_user_ids,
                is_group=True,
            )
            if badge:
                lines.append(f"[{hh_mm}{seq_part}] {badge} {label}: {content}")
            else:
                lines.append(f"[{hh_mm}{seq_part}] {label}: {content}")
        return "\n".join(lines)

    async def build_director_group_messages(
        self,
        *,
        session: SessionRecord,
        group_id: str,
        system_prompt: str,
        begin_dialogs: Sequence[str] = (),
        up_to_id: int | None = None,
        dynamic_reminder: str | Callable[[Callable[[Any, Any], str]], str] = "",
        fallback_batch: Sequence[Any] = (),
        include_dry_run: bool = False,
        owner_ids: AbstractSet[str] = frozenset(),
    ) -> list[dict[str, Any]]:
        """Assemble the 4-stage append-only cache-friendly OpenAI messages array."""
        style_examples = format_begin_dialogs_system_section(begin_dialogs)
        sys_parts: list[str] = []
        if base_prompt := system_prompt.strip():
            sys_parts.append(base_prompt)
        if style_examples:
            sys_parts.append(style_examples)
        if snapshot := session.profile_snapshot.strip():
            sys_parts.append(snapshot)
        if compacted := session.compacted_prefix_summary.strip():
            sys_parts.append(compacted)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "\n\n".join(sys_parts)}
        ]
        prefix_len = 1
        rows = await self._fetch_range_messages(
            group_id=str(group_id).strip(),
            user_id="",
            start_id=session.window_start_id,
            up_to_id=up_to_id,
            include_later_assistant=True,
            include_dry_run=include_dry_run,
        )
        speaker_tracker = _GroupSpeakerNameTracker(
            profile_snapshot=session.profile_snapshot
        )
        frozen_bot_user_ids = frozenset(
            session.known_bot_user_ids
        ) | extract_bot_user_ids_from_profile_snapshot(session.profile_snapshot)
        seen_image_hashes: dict[str, str] = {}
        for rec in rows:
            if rec.role == "assistant":
                formatted = render_assistant_history(rec.content, rec.media)
                if not formatted or len(messages) == prefix_len:
                    continue
            else:
                if not rec.content.strip():
                    continue
                formatted = self._format_group_speaker_message(
                    rec,
                    speaker_tracker=speaker_tracker,
                    seen_image_hashes=seen_image_hashes,
                    owner_ids=owner_ids,
                    bot_user_ids=frozen_bot_user_ids,
                )
            if len(messages) > prefix_len and messages[-1]["role"] == rec.role:
                messages[-1]["content"] = f"{messages[-1]['content']}\n{formatted}"
            else:
                messages.append({"role": rec.role, "content": formatted})

        if len(messages) == prefix_len and fallback_batch:
            if fb := self._format_group_speaker_fallback_batch(
                fallback_batch,
                speaker_tracker=speaker_tracker,
                owner_ids=owner_ids,
                bot_user_ids=frozen_bot_user_ids,
            ):
                messages.append({"role": "user", "content": fb})
        raw_reminder = (
            dynamic_reminder(speaker_tracker.resolve)
            if callable(dynamic_reminder)
            else dynamic_reminder
        )
        reminder = raw_reminder.strip()
        if len(messages) > prefix_len and messages[-1].get("role") == "assistant":
            trailing = reminder or (
                "<system-reminder>\n"
                "请结合上方最新群聊记录继续回应。\n"
                "</system-reminder>"
            )
            messages.append({"role": "user", "content": trailing})
        elif reminder:
            for idx in range(len(messages) - 1, prefix_len - 1, -1):
                if messages[idx].get("role") == "user":
                    base = str(messages[idx].get("content") or "")
                    messages[idx] = {
                        **messages[idx],
                        "content": f"{base}\n\n{reminder}",
                    }
                    break
        return messages

    async def has_nightly_cleanup_run(self, cleanup_date: str) -> bool:
        """Return whether nightly group cleanup already ran on ``cleanup_date``."""
        row = await self._db.fetchone(
            "SELECT 1 FROM nightly_cleanup_log WHERE cleanup_date = ?",
            (cleanup_date,),
        )
        return row is not None

    async def record_nightly_cleanup_run(
        self,
        cleanup_date: str,
        *,
        executed_at: int,
        groups_reset: int,
        episodes_closed: int,
    ) -> bool:
        """Persist idempotent nightly cleanup execution log for ``cleanup_date``."""
        res = await self._db.execute(
            """
            INSERT OR IGNORE INTO nightly_cleanup_log (
                cleanup_date, executed_at, groups_reset, episodes_closed
            )
            VALUES (?, ?, ?, ?)
            """,
            (cleanup_date, int(executed_at), int(groups_reset), int(episodes_closed)),
        )
        return res.rowcount > 0

    async def has_goodnight_sent(
        self,
        sleep_date: str,
        group_id: str | int,
        *,
        include_dry_run: bool = False,
    ) -> bool:
        """Return whether bedtime goodnight was already sent to ``group_id``."""
        dry_clause = "" if include_dry_run else " AND dry_run = 0"
        row = await self._db.fetchone(
            "SELECT 1 FROM goodnight_log "
            f"WHERE sleep_date = ? AND group_id = ?{dry_clause}",
            (sleep_date, str(group_id).strip()),
        )
        return row is not None

    async def record_goodnight_sent(
        self,
        sleep_date: str,
        group_id: str | int,
        *,
        sent_at: int,
        dry_run: bool = False,
    ) -> bool:
        """Persist idempotent bedtime goodnight log for ``(sleep_date, group_id)``.

        A live send (``dry_run=False``) is allowed to overwrite a same-day
        dry-run record so earlier dry-run testing never locks out live bedtime
        goodnight delivery.
        """
        gid = str(group_id).strip()
        if dry_run:
            res = await self._db.execute(
                """
                INSERT OR IGNORE INTO goodnight_log (
                    sleep_date, group_id, sent_at, dry_run
                )
                VALUES (?, ?, ?, 1)
                """,
                (sleep_date, gid, int(sent_at)),
            )
            return res.rowcount > 0
        res = await self._db.execute(
            """
            INSERT INTO goodnight_log (
                sleep_date, group_id, sent_at, dry_run
            )
            VALUES (?, ?, ?, 0)
            ON CONFLICT(sleep_date, group_id) DO UPDATE SET
                sent_at = excluded.sent_at,
                dry_run = 0
            WHERE goodnight_log.dry_run = 1
            """,
            (sleep_date, gid, int(sent_at)),
        )
        return res.rowcount > 0

    async def list_goodnight_groups(
        self, sleep_date: str, *, include_dry_run: bool = False
    ) -> set[str]:
        """Return group IDs (str) that already received goodnight on ``sleep_date``."""
        dry_clause = "" if include_dry_run else " AND dry_run = 0"
        rows = await self._db.fetchall(
            f"SELECT group_id FROM goodnight_log WHERE sleep_date = ?{dry_clause}",
            (sleep_date,),
        )
        return {str(row["group_id"]) for row in rows}

    async def reset_group_contexts_for_nightly_cleanup(
        self,
        *,
        now: int | None = None,
        session_lock_getter: Callable[[str], asyncio.Lock] | None = None,
        advance_extracted_on_close: bool = False,
        on_group_reset: (
            Callable[[str, ClosedEpisode | None, int], Awaitable[None] | None] | None
        ) = None,
        stats_out: dict[str, int] | None = None,
    ) -> list[ClosedEpisode]:
        """Reset active working contexts for all ``group:*`` sessions only.

        Private sessions (``private:*``) and persisted ``messages`` history rows
        are never modified or deleted. Active group episodes are closed with
        ``end_reason='nightly_reset'`` and returned for memory consolidation;
        each group's context cursor is advanced past the latest message and its
        frozen profile snapshot is cleared so the next daytime turn starts fresh.
        """
        ts = int(time.time()) if now is None else int(now)
        key_rows = await self._db.fetchall(
            """
            SELECT session_key
            FROM sessions
            WHERE session_key LIKE 'group:%'
            ORDER BY session_key ASC
            """
        )
        candidate_keys: set[str] = {str(r["session_key"]) for r in key_rows}
        has_topics_tbl = True
        try:
            topic_key_rows = await self._db.fetchall(
                """
                SELECT DISTINCT session_key
                FROM topics
                WHERE status = 'active' AND session_key LIKE 'group:%'
                """
            )
            candidate_keys.update(str(r["session_key"]) for r in topic_key_rows)
        except sqlite3.OperationalError:
            has_topics_tbl = False

        closed_episodes: list[ClosedEpisode] = []
        groups_reset = 0

        async def _reset_one(session_key: str) -> None:
            nonlocal groups_reset
            sess_cols = await self._session_columns()
            row = await self._db.fetchone(
                f"SELECT {sess_cols} FROM sessions WHERE session_key = ?",
                (session_key,),
            )
            has_active_topics = False
            if has_topics_tbl:
                has_active_topics = (
                    await self._db.fetchone(
                        """
                        SELECT 1
                        FROM topics
                        WHERE session_key = ? AND status = 'active'
                        LIMIT 1
                        """,
                        (session_key,),
                    )
                    is not None
                )
            if row is None:
                if not has_active_topics:
                    return
                groups_reset += 1
                if on_group_reset is not None:
                    res = on_group_reset(session_key, None, ts)
                    if inspect.isawaitable(res):
                        await res
                return
            session = _row_to_session(row)
            gid = session_key[6:]
            max_row = await self._db.fetchone(
                "SELECT MAX(id) AS max_id FROM messages WHERE group_id = ?",
                (gid,),
            )
            max_msg_id = (
                int(max_row["max_id"])
                if max_row is not None and max_row["max_id"] is not None
                else None
            )
            has_active_state = (
                session.episode_start_id > 0
                or session.last_message_at > 0
                or bool(session.profile_snapshot.strip())
                or bool(session.compacted_prefix_summary.strip())
                or bool(session.injected_speaker_ids)
                or (max_msg_id is not None and session.window_start_id <= max_msg_id)
                or has_active_topics
            )
            if not has_active_state:
                return

            has_group_topics = False
            if has_topics_tbl:
                has_group_topics = (
                    await self._db.fetchone(
                        "SELECT 1 FROM topics WHERE session_key = ? LIMIT 1",
                        (session_key,),
                    )
                    is not None
                )

            closed_ep: ClosedEpisode | None = None
            if (
                not has_group_topics
                and session.episode_start_id > 0
                and max_msg_id is not None
                and max_msg_id >= session.episode_start_id
            ):
                bounds = await self._fetch_episode_bounds(
                    group_id=gid,
                    user_id="",
                    start_id=session.episode_start_id,
                    end_id=max_msg_id,
                )
                if bounds is not None:
                    min_id, max_id = bounds
                    await self._extend_episode(
                        session_key=session_key,
                        episode_id=session.episode_id,
                        end_msg_id=max_id,
                        ended_at=float(ts),
                        fallback_start_msg_id=min_id,
                    )
                    await self._db.execute(
                        """
                        UPDATE episodes
                        SET end_reason = 'nightly_reset',
                            ended_at = MAX(ended_at, ?)
                        WHERE session_key = ? AND episode_id = ?
                        """,
                        (float(ts), session_key, int(session.episode_id)),
                    )
                    if max_id > session.last_extracted_id:
                        closed_ep = ClosedEpisode(
                            session_key=session_key,
                            group_id=gid,
                            user_id="",
                            episode_id=session.episode_id,
                            start_msg_id=min_id,
                            end_msg_id=max_id,
                            closed_at=ts,
                        )
                        closed_episodes.append(closed_ep)

            had_active_episode = session.episode_start_id > 0
            next_episode_id = (
                session.episode_id + 1
                if had_active_episode
                else max(1, session.episode_id)
            )
            next_window_start_id = (
                max(session.window_start_id, max_msg_id + 1)
                if max_msg_id is not None
                else session.window_start_id
            )
            next_extracted = session.last_extracted_id
            if closed_ep is not None and advance_extracted_on_close:
                next_extracted = max(next_extracted, closed_ep.end_msg_id)
            elif closed_ep is None and max_msg_id is not None:
                next_extracted = max(next_extracted, max_msg_id)

            await self._db.execute(
                """
                UPDATE sessions
                SET episode_id = ?,
                    episode_start_id = 0,
                    window_start_id = ?,
                    last_message_at = 0,
                    last_extracted_id = ?,
                    profile_snapshot = '',
                    injected_speaker_ids_json = '[]',
                    compacted_prefix_summary = '',
                    known_bot_user_ids_json = '[]',
                    updated_at = MAX(updated_at, ?)
                WHERE session_key = ?
                """,
                (
                    next_episode_id,
                    next_window_start_id,
                    next_extracted,
                    ts,
                    session_key,
                ),
            )
            groups_reset += 1
            if on_group_reset is not None:
                res = on_group_reset(session_key, closed_ep, ts)
                if inspect.isawaitable(res):
                    await res

        for sk in sorted(candidate_keys):
            if session_lock_getter is not None:
                async with session_lock_getter(sk):
                    await _reset_one(sk)
            else:
                await _reset_one(sk)

        if stats_out is not None:
            stats_out["groups_reset"] = groups_reset
            stats_out["episodes_closed"] = len(closed_episodes)
        return closed_episodes
