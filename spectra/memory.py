"""Long-term memory store with SQLite persistence, privacy isolation, and reranking.

Owns the ``memory`` migration module with four tables:
``group_profiles``, ``user_profiles``, ``memory_items``, and ``group_jargon``.
Enforces strict SQL-level privacy boundaries between private chats and groups,
and never holds SQLite transactions open across network calls.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal
from uuid import uuid4

import aiosqlite

from spectra.affinity import clamp_delta, clamp_score
from spectra.config import MemoryConfig
from spectra.db import Database
from spectra.embedding import (
    EmbeddingClient,
    EmbeddingResult,
    unpack_vector,
)
from spectra.jev import JevClient
from spectra.llm import ToolSpec
from spectra.model_transport import model_call_scope
from spectra.vector_index import VectorIndex

logger = logging.getLogger(__name__)

MemoryKind = Literal["fact", "preference", "event", "promise"]
MemoryVisibility = Literal["public", "group_only", "private"]
MemoryStatus = Literal["active", "superseded", "deleted"]
ObservationScope = Literal["group", "user_public", "user_private"]

_VALID_MEMORY_KINDS: frozenset[str] = frozenset(
    {"fact", "preference", "event", "promise"}
)
_VALID_VISIBILITIES: frozenset[str] = frozenset({"public", "group_only", "private"})
_VALID_OBS_SCOPES: frozenset[str] = frozenset({"group", "user_public", "user_private"})

_ASCII_WORD_CHAR_RE = re.compile(r"^[A-Za-z0-9_]$")
_QUERY_EMBEDDING_CACHE_MAXSIZE = 128
_DEFAULT_REEMBED_BATCH_SIZE = 10
_DEFAULT_REEMBED_CONCURRENCY = 2
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_+#]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE group_profiles (
        group_id TEXT PRIMARY KEY CHECK (length(trim(group_id)) > 0),
        interaction_style TEXT NOT NULL DEFAULT '',
        frequent_topics TEXT NOT NULL DEFAULT '',
        taboos_and_boundaries TEXT NOT NULL DEFAULT '',
        member_notes TEXT NOT NULL DEFAULT '',
        updated_at INTEGER NOT NULL
    );

    CREATE TABLE user_profiles (
        user_id TEXT PRIMARY KEY CHECK (length(trim(user_id)) > 0),
        aliases TEXT NOT NULL DEFAULT '[]'
            CHECK (json_valid(aliases) AND json_type(aliases) = 'array'),
        interaction_style TEXT NOT NULL DEFAULT '',
        topic_preferences TEXT NOT NULL DEFAULT '',
        relationship TEXT NOT NULL DEFAULT '',
        recent_focus TEXT NOT NULL DEFAULT '',
        private_notes TEXT NOT NULL DEFAULT '',
        updated_at INTEGER NOT NULL
    );

    CREATE TABLE memory_items (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kind TEXT NOT NULL CHECK (kind IN ('fact', 'preference', 'event', 'promise')),
        content TEXT NOT NULL CHECK (length(trim(content)) > 0),
        owner_user_id TEXT,
        source_group_id TEXT,
        visibility TEXT NOT NULL
            CHECK (visibility IN ('public', 'group_only', 'private')),
        embedding BLOB,
        embedding_model TEXT,
        status TEXT NOT NULL DEFAULT 'active'
            CHECK (status IN ('active', 'superseded', 'deleted')),
        superseded_by INTEGER REFERENCES memory_items(id) ON DELETE SET NULL,
        confidence REAL NOT NULL DEFAULT 0.7
            CHECK (confidence >= 0.0 AND confidence <= 1.0),
        evidence_count INTEGER NOT NULL DEFAULT 1 CHECK (evidence_count >= 1),
        source_msg_start_id INTEGER,
        source_msg_end_id INTEGER,
        event_time TEXT,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        last_accessed_at INTEGER NOT NULL DEFAULT 0,
        CHECK (owner_user_id IS NULL OR length(trim(owner_user_id)) > 0),
        CHECK (source_group_id IS NULL OR length(trim(source_group_id)) > 0),
        CHECK (
            visibility != 'private'
            OR (owner_user_id IS NOT NULL AND source_group_id IS NULL)
        ),
        CHECK (visibility != 'group_only' OR source_group_id IS NOT NULL),
        CHECK (owner_user_id IS NOT NULL OR source_group_id IS NOT NULL),
        CHECK (superseded_by IS NULL OR superseded_by != id)
    );

    CREATE INDEX idx_memory_items_active_group
        ON memory_items(source_group_id, visibility)
        WHERE status = 'active';

    CREATE INDEX idx_memory_items_active_owner
        ON memory_items(owner_user_id, visibility)
        WHERE status = 'active';

    CREATE TABLE group_jargon (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        group_id TEXT NOT NULL CHECK (length(trim(group_id)) > 0),
        term TEXT NOT NULL COLLATE NOCASE CHECK (length(trim(term)) > 0),
        meaning TEXT NOT NULL CHECK (length(trim(meaning)) > 0),
        confidence REAL NOT NULL DEFAULT 0.7
            CHECK (confidence >= 0.0 AND confidence <= 1.0),
        evidence_count INTEGER NOT NULL DEFAULT 1 CHECK (evidence_count >= 1),
        updated_at INTEGER NOT NULL,
        UNIQUE (group_id, term)
    );

    CREATE INDEX idx_group_jargon_group_conf
        ON group_jargon(group_id, confidence DESC, evidence_count DESC);
    """,
    """
    ALTER TABLE group_profiles ADD COLUMN summary TEXT NOT NULL DEFAULT '';
    ALTER TABLE group_profiles ADD COLUMN last_source_msg_id INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE user_profiles ADD COLUMN brief_profile TEXT NOT NULL DEFAULT '';
    ALTER TABLE user_profiles ADD COLUMN brief_last_msg_id INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE user_profiles ADD COLUMN detailed_profile TEXT NOT NULL DEFAULT '';
    ALTER TABLE user_profiles
        ADD COLUMN detailed_last_msg_id INTEGER NOT NULL DEFAULT 0;
    CREATE TABLE profile_observations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scope TEXT NOT NULL CHECK (scope IN ('group', 'user_public', 'user_private')),
        group_id TEXT, user_id TEXT,
        aliases_json TEXT NOT NULL DEFAULT '[]'
            CHECK (json_valid(aliases_json) AND json_type(aliases_json) = 'array'),
        note TEXT NOT NULL CHECK (length(trim(note)) > 0),
        source_episode_id INTEGER, created_at INTEGER NOT NULL,
        consumed INTEGER NOT NULL DEFAULT 0 CHECK (consumed IN (0, 1))
    );
    CREATE INDEX idx_obs_grp ON profile_observations(scope, group_id, consumed, id);
    CREATE INDEX idx_obs_usr ON profile_observations(scope, user_id, consumed, id);
    """,
    """
    ALTER TABLE user_profiles ADD COLUMN affinity_score INTEGER NOT NULL DEFAULT 20;
    ALTER TABLE user_profiles ADD COLUMN affinity_locked INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE user_profiles ADD COLUMN affinity_updated_at REAL;
    """,
    """
    ALTER TABLE user_profiles
        ADD COLUMN is_bot INTEGER NOT NULL DEFAULT 0 CHECK (is_bot IN (0, 1));
    ALTER TABLE user_profiles
        ADD COLUMN bot_evidence_count INTEGER NOT NULL DEFAULT 0
            CHECK (bot_evidence_count >= 0);
    ALTER TABLE user_profiles
        ADD COLUMN is_bot_reason TEXT NOT NULL DEFAULT '';
    ALTER TABLE user_profiles
        ADD COLUMN is_bot_locked INTEGER NOT NULL DEFAULT 0
            CHECK (is_bot_locked IN (0, 1));
    """,
)

_GROUP_PROFILE_COLUMNS = (
    "group_id, interaction_style, frequent_topics, "
    "taboos_and_boundaries, member_notes, updated_at, summary, last_source_msg_id"
)
_USER_PROFILE_COLUMNS = (
    "user_id, aliases, interaction_style, topic_preferences, "
    "relationship, recent_focus, private_notes, updated_at, "
    "brief_profile, brief_last_msg_id, detailed_profile, detailed_last_msg_id, "
    "affinity_score, affinity_locked, affinity_updated_at, "
    "is_bot, bot_evidence_count, is_bot_reason, is_bot_locked"
)
_PUBLIC_USER_PROFILE_COLUMNS = (
    "user_id, aliases, interaction_style, topic_preferences, "
    "relationship, recent_focus, updated_at, brief_profile, brief_last_msg_id, "
    "is_bot, bot_evidence_count, is_bot_reason, is_bot_locked"
)
_PROFILE_OBS_COLUMNS = (
    "id, scope, group_id, user_id, aliases_json, note, "
    "source_episode_id, created_at, consumed"
)
_MEMORY_ITEM_COLUMNS = (
    "id, kind, content, owner_user_id, source_group_id, visibility, "
    "embedding, embedding_model, status, superseded_by, confidence, "
    "evidence_count, source_msg_start_id, source_msg_end_id, event_time, "
    "created_at, updated_at, last_accessed_at"
)
_JARGON_COLUMNS = "id, group_id, term, meaning, confidence, evidence_count, updated_at"


@dataclass(slots=True, frozen=True)
class GroupProfile:
    """Immutable row from ``group_profiles``."""

    group_id: str
    interaction_style: str
    frequent_topics: str
    taboos_and_boundaries: str
    member_notes: str
    updated_at: int
    summary: str = ""
    last_source_msg_id: int = 0


@dataclass(slots=True, frozen=True)
class UserProfile:
    """Immutable row from ``user_profiles`` including private DM fields."""

    user_id: str
    aliases: tuple[str, ...]
    interaction_style: str
    topic_preferences: str
    relationship: str
    recent_focus: str
    private_notes: str
    updated_at: int
    brief_profile: str = ""
    brief_last_msg_id: int = 0
    detailed_profile: str = ""
    detailed_last_msg_id: int = 0
    affinity_score: int = 20
    affinity_locked: bool = False
    affinity_updated_at: float | None = None
    is_bot: bool = False
    bot_evidence_count: int = 0
    is_bot_reason: str = ""
    is_bot_locked: bool = False


@dataclass(slots=True, frozen=True)
class PublicUserProfile:
    """Public projection of ``user_profiles`` excluding all private fields."""

    user_id: str
    aliases: tuple[str, ...]
    interaction_style: str
    topic_preferences: str
    relationship: str
    recent_focus: str
    updated_at: int
    brief_profile: str = ""
    brief_last_msg_id: int = 0
    is_bot: bool = False
    bot_evidence_count: int = 0
    is_bot_reason: str = ""
    is_bot_locked: bool = False


@dataclass(slots=True, frozen=True)
class ProfileObservation:
    """Immutable row from ``profile_observations``."""

    id: int
    scope: ObservationScope
    group_id: str | None
    user_id: str | None
    aliases: tuple[str, ...]
    note: str
    source_episode_id: int | None
    created_at: int
    consumed: bool


@dataclass(slots=True, frozen=True)
class MemoryItem:
    """Immutable row from ``memory_items``."""

    id: int
    kind: MemoryKind
    content: str
    owner_user_id: str | None
    source_group_id: str | None
    visibility: MemoryVisibility
    embedding: bytes | None
    embedding_model: str | None
    status: MemoryStatus
    superseded_by: int | None
    confidence: float
    evidence_count: int
    source_msg_start_id: int | None
    source_msg_end_id: int | None
    event_time: str | None
    created_at: int
    updated_at: int
    last_accessed_at: int


@dataclass(slots=True, frozen=True)
class MemorySearchHit:
    """Single memory item returned by :meth:`MemoryStore.search_memories`."""

    item: MemoryItem
    vector_score: float | None
    rerank_score: float | None


@dataclass(slots=True, frozen=True)
class JargonEntry:
    """Immutable row from ``group_jargon``."""

    id: int
    group_id: str
    term: str
    meaning: str
    confidence: float
    evidence_count: int
    updated_at: int


@dataclass(slots=True, frozen=True)
class _Stage1Candidate:
    item: MemoryItem
    vector_score: float | None
    sort_key: tuple[int, float, float, int, int]


def _resolve_timestamp(now: int | None) -> int:
    return int(time.time()) if now is None else int(now)


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _normalize_optional_id(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Expected string or None, got {type(value).__name__}.")
    cleaned = value.strip()
    return cleaned if cleaned else None


def _validate_unit_float(value: float, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or not (0.0 <= float(value) <= 1.0)
    ):
        raise ValueError(
            f"{field_name} must be a finite float in [0.0, 1.0], got {value!r}."
        )
    return float(value)


def _validate_non_negative_float(value: float, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(f"{field_name} must be a finite float >= 0.0, got {value!r}.")
    return float(value)


def _validate_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be an integer >= 1, got {value!r}.")
    return value


def _validate_non_negative_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be an integer >= 0, got {value!r}.")
    return value


def _validate_optional_int(value: int | None, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer or None, got {value!r}.")
    return value


_BIDI_CONTROL_RE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]+")


def _filter_conflicting_aliases(
    aliases: Sequence[str],
    excluded_aliases: Sequence[str] = (),
) -> list[str]:
    """Remove aliases that collide (case-insensitively) with ``excluded_aliases``."""
    if not aliases:
        return []
    excluded_cf = {
        s.casefold() for raw in excluded_aliases if (s := str(raw or "").strip())
    }
    if not excluded_cf:
        return list(aliases)
    return [a for a in aliases if a.strip().casefold() not in excluded_cf]


def _dedupe_aliases(raw_aliases: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for entry in raw_aliases:
        cleaned = _BIDI_CONTROL_RE.sub("", str(entry)).strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _parse_aliases_json(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, str):
        return ()
    try:
        parsed = json.loads(raw)
    except Exception:
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(_dedupe_aliases([str(item) for item in parsed]))


def _normalize_speaker_ids(active_speaker_ids: Sequence[str]) -> list[str]:
    if isinstance(active_speaker_ids, (str, bytes, bytearray)):
        raise TypeError(
            "active_speaker_ids must be a sequence of user IDs, not a single str."
        )
    seen: set[str] = set()
    result: list[str] = []
    for raw in active_speaker_ids:
        cleaned = _normalize_optional_id(raw)
        if cleaned is not None and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _validate_memory_fields(
    *,
    kind: MemoryKind,
    content: str,
    visibility: MemoryVisibility,
    owner_user_id: str | None,
    source_group_id: str | None,
    confidence: float,
    evidence_count: int,
    source_msg_start_id: int | None,
    source_msg_end_id: int | None,
    event_time: str | None,
) -> tuple[
    MemoryKind,
    str,
    MemoryVisibility,
    str | None,
    str | None,
    float,
    int,
    int | None,
    int | None,
    str | None,
]:
    if kind not in _VALID_MEMORY_KINDS:
        raise ValueError(f"Invalid memory kind: {kind!r}")
    norm_content = _require_non_empty(content, "content")
    if visibility not in _VALID_VISIBILITIES:
        raise ValueError(f"Invalid memory visibility: {visibility!r}")

    norm_owner = _normalize_optional_id(owner_user_id)
    norm_group = _normalize_optional_id(source_group_id)
    norm_event_time = _normalize_optional_id(event_time)

    if visibility == "private" and (norm_owner is None or norm_group is not None):
        raise ValueError(
            "Private memories require non-empty owner_user_id and source_group_id=None."
        )
    if visibility == "group_only" and norm_group is None:
        raise ValueError("Group-only memories require non-empty source_group_id.")
    if norm_owner is None and norm_group is None:
        raise ValueError(
            "Memory item requires at least one of owner_user_id or source_group_id."
        )

    norm_conf = _validate_unit_float(confidence, "confidence")
    norm_evidence = _validate_positive_int(evidence_count, "evidence_count")
    norm_start = _validate_optional_int(source_msg_start_id, "source_msg_start_id")
    norm_end = _validate_optional_int(source_msg_end_id, "source_msg_end_id")
    return (
        kind,
        norm_content,
        visibility,
        norm_owner,
        norm_group,
        norm_conf,
        norm_evidence,
        norm_start,
        norm_end,
        norm_event_time,
    )


def _row_to_group_profile(row: aiosqlite.Row) -> GroupProfile:
    return GroupProfile(
        group_id=str(row["group_id"]),
        interaction_style=str(row["interaction_style"]),
        frequent_topics=str(row["frequent_topics"]),
        taboos_and_boundaries=str(row["taboos_and_boundaries"]),
        member_notes=str(row["member_notes"]),
        updated_at=int(row["updated_at"]),
        summary=str(row["summary"]),
        last_source_msg_id=int(row["last_source_msg_id"]),
    )


def _row_to_user_profile(row: aiosqlite.Row) -> UserProfile:
    raw_aff_ts = row["affinity_updated_at"]
    return UserProfile(
        user_id=str(row["user_id"]),
        aliases=_parse_aliases_json(row["aliases"]),
        interaction_style=str(row["interaction_style"]),
        topic_preferences=str(row["topic_preferences"]),
        relationship=str(row["relationship"]),
        recent_focus=str(row["recent_focus"]),
        private_notes=str(row["private_notes"]),
        updated_at=int(row["updated_at"]),
        brief_profile=str(row["brief_profile"]),
        brief_last_msg_id=int(row["brief_last_msg_id"]),
        detailed_profile=str(row["detailed_profile"]),
        detailed_last_msg_id=int(row["detailed_last_msg_id"]),
        affinity_score=int(row["affinity_score"]),
        affinity_locked=bool(row["affinity_locked"]),
        affinity_updated_at=(float(raw_aff_ts) if raw_aff_ts is not None else None),
        is_bot=bool(row["is_bot"]),
        bot_evidence_count=int(row["bot_evidence_count"]),
        is_bot_reason=str(row["is_bot_reason"]),
        is_bot_locked=bool(row["is_bot_locked"]),
    )


def _extract_public_brief_text(profile: PublicUserProfile) -> str:
    """Extract compact public brief text from a :class:`PublicUserProfile`."""
    if profile.brief_profile.strip():
        return profile.brief_profile.strip()
    parts: list[str] = []
    if profile.interaction_style.strip():
        parts.append(f"相处风格：{profile.interaction_style.strip()}")
    if profile.topic_preferences.strip():
        parts.append(f"话题偏好：{profile.topic_preferences.strip()}")
    if profile.relationship.strip():
        parts.append(f"关系：{profile.relationship.strip()}")
    return "；".join(parts)


def _row_to_public_user_profile(row: aiosqlite.Row) -> PublicUserProfile:
    return PublicUserProfile(
        user_id=str(row["user_id"]),
        aliases=_parse_aliases_json(row["aliases"]),
        interaction_style=str(row["interaction_style"]),
        topic_preferences=str(row["topic_preferences"]),
        relationship=str(row["relationship"]),
        recent_focus=str(row["recent_focus"]),
        updated_at=int(row["updated_at"]),
        brief_profile=str(row["brief_profile"]),
        brief_last_msg_id=int(row["brief_last_msg_id"]),
        is_bot=bool(row["is_bot"]),
        bot_evidence_count=int(row["bot_evidence_count"]),
        is_bot_reason=str(row["is_bot_reason"]),
        is_bot_locked=bool(row["is_bot_locked"]),
    )


def _row_to_profile_observation(r: aiosqlite.Row) -> ProfileObservation:
    ep = r["source_episode_id"]
    return ProfileObservation(
        int(r["id"]),
        r["scope"],
        r["group_id"],
        r["user_id"],
        _parse_aliases_json(r["aliases_json"]),
        str(r["note"]),
        int(ep) if ep is not None else None,
        int(r["created_at"]),
        bool(r["consumed"]),
    )


def _row_to_memory_item(row: aiosqlite.Row) -> MemoryItem:
    raw_emb = row["embedding"]
    emb_bytes = bytes(raw_emb) if raw_emb is not None else None
    return MemoryItem(
        id=int(row["id"]),
        kind=row["kind"],
        content=str(row["content"]),
        owner_user_id=row["owner_user_id"],
        source_group_id=row["source_group_id"],
        visibility=row["visibility"],
        embedding=emb_bytes,
        embedding_model=row["embedding_model"],
        status=row["status"],
        superseded_by=(
            int(row["superseded_by"]) if row["superseded_by"] is not None else None
        ),
        confidence=float(row["confidence"]),
        evidence_count=int(row["evidence_count"]),
        source_msg_start_id=(
            int(row["source_msg_start_id"])
            if row["source_msg_start_id"] is not None
            else None
        ),
        source_msg_end_id=(
            int(row["source_msg_end_id"])
            if row["source_msg_end_id"] is not None
            else None
        ),
        event_time=row["event_time"],
        created_at=int(row["created_at"]),
        updated_at=int(row["updated_at"]),
        last_accessed_at=int(row["last_accessed_at"]),
    )


def _row_to_jargon_entry(row: aiosqlite.Row) -> JargonEntry:
    return JargonEntry(
        id=int(row["id"]),
        group_id=str(row["group_id"]),
        term=str(row["term"]),
        meaning=str(row["meaning"]),
        confidence=float(row["confidence"]),
        evidence_count=int(row["evidence_count"]),
        updated_at=int(row["updated_at"]),
    )


def _extract_lexical_tokens(query_cf: str) -> list[str]:
    seen: set[str] = set()
    tokens: list[str] = []

    def _add(tok: str) -> None:
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    for word in _ASCII_TOKEN_RE.findall(query_cf):
        _add(word)
    for run in _CJK_RUN_RE.findall(query_cf):
        for i in range(len(run) - 1):
            _add(run[i : i + 2])
    return tokens


def _lexical_match_score(query: str, content: str) -> float:
    """Compute a lightweight case-insensitive lexical relevance score in [0, 1]."""
    query_cf = query.strip().casefold()
    if not query_cf:
        return 0.0
    content_cf = content.casefold()
    full_hit = len(query_cf) >= 2 and query_cf in content_cf

    tokens = _extract_lexical_tokens(query_cf)
    if not tokens:
        if full_hit:
            return 1.0
        return 1.0 if len(query_cf) == 1 and query_cf in content_cf else 0.0

    hit_count = sum(1 for tok in tokens if tok in content_cf)
    ratio = hit_count / len(tokens)
    if full_hit:
        return 1.0
    return ratio


_SINGLE_CJK_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbf]$")


def _compile_jargon_pattern(term: str) -> re.Pattern[str]:
    if len(term) == 1 and _SINGLE_CJK_RE.match(term):
        return re.compile(
            rf"(?<![\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9_]){re.escape(term)}"
            rf"(?![\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9_+#])"
        )
    prefix = r"(?<![A-Za-z0-9_])" if _ASCII_WORD_CHAR_RE.match(term[0]) else ""
    suffix = r"(?![A-Za-z0-9_+#])" if _ASCII_WORD_CHAR_RE.match(term[-1]) else ""
    return re.compile(f"{prefix}{re.escape(term)}{suffix}", re.IGNORECASE | re.ASCII)


def _build_visible_active_query(
    *,
    group_id: str | None,
    user_id: str | None,
    active_speaker_ids: Sequence[str] = (),
) -> tuple[str, list[Any]]:
    """Build SQL query and params enforcing strict active-memory privacy rules."""
    if group_id is not None:
        norm_group = _require_non_empty(group_id, "group_id")
        speakers = _normalize_speaker_ids(active_speaker_ids)
        if speakers:
            placeholders = ", ".join("?" for _ in speakers)
            sql = f"""
                SELECT {_MEMORY_ITEM_COLUMNS}
                FROM memory_items
                WHERE id IN (
                    SELECT id FROM memory_items
                    WHERE status = 'active'
                      AND source_group_id = ?
                      AND visibility IN ('group_only', 'public')
                    UNION
                    SELECT id FROM memory_items
                    WHERE status = 'active'
                      AND visibility = 'public'
                      AND owner_user_id IN ({placeholders})
                )
            """
            return sql, [norm_group, *speakers]
        sql = f"""
            SELECT {_MEMORY_ITEM_COLUMNS}
            FROM memory_items
            WHERE status = 'active'
              AND source_group_id = ?
              AND visibility IN ('group_only', 'public')
        """
        return sql, [norm_group]

    norm_user = _normalize_optional_id(user_id)
    if norm_user is None:
        raise ValueError("user_id must be non-empty when group_id is None.")
    sql = f"""
        SELECT {_MEMORY_ITEM_COLUMNS}
        FROM memory_items
        WHERE status = 'active'
          AND owner_user_id = ?
          AND visibility IN ('private', 'public')
    """
    return sql, [norm_user]


class MemoryStore:
    """Async store for profiles, long-term memories, and group jargon.

    Args:
        db: Connected :class:`spectra.db.Database` instance.
        config: :class:`spectra.config.MemoryConfig` controlling recall and
            jargon thresholds.
        embedding_client: Optional :class:`spectra.embedding.EmbeddingClient`
            used to embed memory content and search queries outside SQLite
            transactions.
        jev_client: Optional :class:`spectra.jev.JevClient` used for stage-2
            relevance reranking outside SQLite transactions.
    """

    def __init__(
        self,
        db: Database,
        config: MemoryConfig,
        *,
        embedding_client: EmbeddingClient | None = None,
        jev_client: JevClient | None = None,
    ) -> None:
        self._db = db
        self._config = config
        self._embedding_client = embedding_client
        self._jev_client = jev_client
        self._vector_index = VectorIndex()
        self._query_emb_cache: OrderedDict[str, EmbeddingResult] = OrderedDict()
        self._reembed_task: asyncio.Task[tuple[int, int]] | None = None
        self._kb_store: Any = None

    def set_kb_store(self, kb_store: Any) -> None:
        """Attach active :class:`KnowledgeBase` so jargon fallbacks share its cache."""
        self._kb_store = kb_store

    async def init(self) -> None:
        """Apply schema migrations for the ``memory`` module."""
        await self._db.migrate("memory", _MIGRATIONS)
        self._vector_index.invalidate()

    async def close(self) -> None:
        """Cancel and await any running background re-embedding task."""
        task = self._reembed_task
        self._reembed_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    @property
    def vector_index(self) -> VectorIndex:
        """Return the internal domain-agnostic :class:`VectorIndex`."""
        return self._vector_index

    def _resolve_target_model_tag(self) -> str | None:
        client = self._embedding_client
        if client is None:
            return None
        resolver = getattr(client, "resolve_target_model_tag", None)
        if callable(resolver):
            tag = resolver(asymmetric=True)
            return str(tag) if isinstance(tag, str) and tag else None
        return None

    def _embedding_scope_signature(self) -> str:
        """Return a stable signature of the active embedding client configuration."""
        client = self._embedding_client
        if client is None:
            return ""
        cfg = getattr(client, "_config", None)
        if cfg is not None:
            model = str(getattr(cfg, "model", "")).strip()
            dims = getattr(cfg, "dimensions", None)
            dim_mode = str(getattr(cfg, "dimensions_mode", ""))
            tt_mode = str(getattr(cfg, "text_type_mode", ""))
            return f"{model}|{dims}|{dim_mode}|{tt_mode}"
        tag = self._resolve_target_model_tag()
        return tag or type(client).__name__

    def _query_cache_key(self, text: str) -> str:
        scope = self._embedding_scope_signature()
        payload = f"{scope}\0{text}".encode()
        return hashlib.blake2b(payload, digest_size=16).hexdigest()

    def _get_cached_query_embedding(self, text: str) -> EmbeddingResult | None:
        key = self._query_cache_key(text)
        cached = self._query_emb_cache.get(key)
        if cached is not None:
            self._query_emb_cache.move_to_end(key)
        return cached

    def _put_cached_query_embedding(self, text: str, emb: EmbeddingResult) -> None:
        key = self._query_cache_key(text)
        self._query_emb_cache[key] = emb
        self._query_emb_cache.move_to_end(key)
        while len(self._query_emb_cache) > _QUERY_EMBEDDING_CACHE_MAXSIZE:
            self._query_emb_cache.popitem(last=False)

    async def embed_query_texts(
        self,
        texts: Sequence[str],
        *,
        scene: str = "embedding_memory",
    ) -> list[EmbeddingResult | None]:
        """Embed query strings in a single batched API call with text-hash LRU cache.

        Returns a list aligned 1:1 with ``texts``. Blank inputs or failed calls
        yield ``None`` at those positions.
        """
        if not texts:
            return []
        results: list[EmbeddingResult | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, raw in enumerate(texts):
            cleaned = raw.strip() if isinstance(raw, str) else ""
            if not cleaned:
                continue
            cached = self._get_cached_query_embedding(cleaned)
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(cleaned)

        if not missing_texts or self._embedding_client is None:
            return results

        # Deduplicate identical cache-miss texts within the same batch.
        unique_texts: list[str] = list(dict.fromkeys(missing_texts))
        batch_embs = await self._embedding_client.embed_texts(
            unique_texts,
            scene=scene,
            text_type="query",
        )
        by_text: dict[str, EmbeddingResult] = {}
        for txt, emb in zip(unique_texts, batch_embs, strict=True):
            if emb is not None:
                by_text[txt] = emb
                self._put_cached_query_embedding(txt, emb)

        for idx, txt in zip(missing_indices, missing_texts, strict=True):
            results[idx] = by_text.get(txt)
        return results

    def start_reembed_task(
        self,
        *,
        batch_size: int = _DEFAULT_REEMBED_BATCH_SIZE,
        max_concurrency: int = _DEFAULT_REEMBED_CONCURRENCY,
        target_model_tag: str | None = None,
    ) -> asyncio.Task[tuple[int, int]] | None:
        """Start a background task to re-embed stale active memory items.

        Idempotent: returns the existing task if one is already running.
        """
        if not self._config.enabled or self._embedding_client is None:
            return None
        resolved_tag = target_model_tag or self._resolve_target_model_tag()
        if not resolved_tag:
            return None
        if self._reembed_task is not None and not self._reembed_task.done():
            return self._reembed_task

        async def _runner() -> tuple[int, int]:
            try:
                return await self.reembed_stale_memories(
                    batch_size=batch_size,
                    max_concurrency=max_concurrency,
                    target_model_tag=resolved_tag,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Background memory re-embedding failed.", exc_info=True)
                return (0, 0)

        task = asyncio.create_task(_runner(), name="spectra-memory-reembed")
        self._reembed_task = task
        return task

    async def reembed_stale_memories(
        self,
        *,
        batch_size: int = _DEFAULT_REEMBED_BATCH_SIZE,
        max_concurrency: int = _DEFAULT_REEMBED_CONCURRENCY,
        target_model_tag: str | None = None,
    ) -> tuple[int, int]:
        """Re-embed active ``memory_items`` whose ``embedding_model`` differs.

        HTTP calls run strictly outside any SQLite transaction with bounded
        concurrency (default 2) and batch size (default 10). Write-backs use a
        compare-and-swap (CAS) ``WHERE`` predicate so concurrent consolidation
        updates are never overwritten. Failed batches preserve the old tag and
        never alter or drop memory text.

        Returns:
            Tuple of ``(updated_count, failed_count)``.
        """
        if not self._config.enabled or self._embedding_client is None:
            return (0, 0)
        resolved_tag = target_model_tag or self._resolve_target_model_tag()
        if not resolved_tag:
            return (0, 0)

        eff_batch = max(1, int(batch_size))
        eff_conc = max(1, int(max_concurrency))

        rows = await self._db.fetchall(
            """
            SELECT id, content, embedding_model
            FROM memory_items
            WHERE status = 'active'
              AND (
                  embedding IS NULL
                  OR embedding_model IS NULL
                  OR embedding_model != ?
              )
            ORDER BY id ASC
            """,
            (resolved_tag,),
        )
        if not rows:
            return (0, 0)

        batches: list[list[tuple[int, str, str | None]]] = []
        current: list[tuple[int, str, str | None]] = []
        for row in rows:
            old_model = row["embedding_model"]
            current.append(
                (
                    int(row["id"]),
                    str(row["content"]),
                    str(old_model) if old_model is not None else None,
                )
            )
            if len(current) >= eff_batch:
                batches.append(current)
                current = []
        if current:
            batches.append(current)

        sem = asyncio.Semaphore(eff_conc)
        updated_total = 0
        failed_total = 0

        async def _process_batch(
            batch: list[tuple[int, str, str | None]],
        ) -> tuple[int, int]:
            async with sem:
                texts = [item[1] for item in batch]
                try:
                    embeddings = await self._embedding_client.embed_texts(  # type: ignore[union-attr]
                        texts,
                        scene="embedding_reembed",
                        text_type="document",
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "Memory re-embed batch (%d item(s)) failed; keeping old tags.",
                        len(batch),
                        exc_info=True,
                    )
                    return (0, len(batch))

            to_write: list[tuple[int, str, str | None, EmbeddingResult]] = []
            batch_failed = 0
            for (item_id, content, old_model), emb in zip(
                batch, embeddings, strict=True
            ):
                if emb is None:
                    batch_failed += 1
                    continue
                to_write.append((item_id, content, old_model, emb))

            if not to_write:
                return (0, batch_failed)

            batch_updated = 0
            refreshed: list[tuple[int, bytes, str]] = []
            async with self._db.transaction() as tx:
                for item_id, content, old_model, emb in to_write:
                    res = await tx.execute(
                        """
                        UPDATE memory_items
                        SET embedding = ?, embedding_model = ?
                        WHERE id = ?
                          AND status = 'active'
                          AND embedding_model IS ?
                          AND content = ?
                        """,
                        (emb.blob, emb.model_tag, item_id, old_model, content),
                    )
                    if res.rowcount == 1:
                        batch_updated += 1
                        refreshed.append((item_id, emb.blob, emb.model_tag))

            if refreshed:
                for item_id, blob, tag in refreshed:
                    if not self._vector_index.is_dirty and (
                        self._vector_index.model_tag == tag
                    ):
                        self._vector_index.upsert(item_id, blob, model_tag=tag)
                    else:
                        self._vector_index.invalidate()
                        break

            return (batch_updated, batch_failed)

        with model_call_scope(
            trace_id=f"reembed:memory:{uuid4().hex[:8]}",
            session_key="reembed:memory",
        ):
            outcomes = await asyncio.gather(*(_process_batch(b) for b in batches))
        for upd, fail in outcomes:
            updated_total += upd
            failed_total += fail

        if updated_total > 0 or failed_total > 0:
            logger.info(
                "Memory re-embedding completed for tag %r: updated=%d, failed=%d.",
                resolved_tag,
                updated_total,
                failed_total,
            )
        return (updated_total, failed_total)

    # ------------------------------------------------------------------
    # Group profiles
    # ------------------------------------------------------------------

    async def get_group_profile(self, group_id: str) -> GroupProfile | None:
        """Fetch the profile for ``group_id``, or ``None`` if absent."""
        norm_gid = _normalize_optional_id(group_id)
        if norm_gid is None:
            return None
        row = await self._db.fetchone(
            f"SELECT {_GROUP_PROFILE_COLUMNS} FROM group_profiles WHERE group_id = ?",
            (norm_gid,),
        )
        return _row_to_group_profile(row) if row is not None else None

    async def patch_group_profile(
        self,
        group_id: str,
        *,
        interaction_style: str | None = None,
        frequent_topics: str | None = None,
        taboos_and_boundaries: str | None = None,
        member_notes: str | None = None,
        now: int | None = None,
    ) -> GroupProfile:
        """Create or partially update a group profile.

        Arguments left as ``None`` preserve existing column values; string
        arguments replace them (empty string clears a field).
        """
        norm_gid = _require_non_empty(group_id, "group_id")
        ts = _resolve_timestamp(now)

        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                f"""
                SELECT {_GROUP_PROFILE_COLUMNS}
                FROM group_profiles
                WHERE group_id = ?
                """,
                (norm_gid,),
            )
            existing = _row_to_group_profile(row) if row is not None else None

            next_style = (
                (existing.interaction_style if existing else "")
                if interaction_style is None
                else interaction_style.strip()
            )
            next_topics = (
                (existing.frequent_topics if existing else "")
                if frequent_topics is None
                else frequent_topics.strip()
            )
            next_taboos = (
                (existing.taboos_and_boundaries if existing else "")
                if taboos_and_boundaries is None
                else taboos_and_boundaries.strip()
            )
            next_notes = (
                (existing.member_notes if existing else "")
                if member_notes is None
                else member_notes.strip()
            )

            await tx.execute(
                """
                INSERT INTO group_profiles (
                    group_id,
                    interaction_style,
                    frequent_topics,
                    taboos_and_boundaries,
                    member_notes,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(group_id) DO UPDATE SET
                    interaction_style = excluded.interaction_style,
                    frequent_topics = excluded.frequent_topics,
                    taboos_and_boundaries = excluded.taboos_and_boundaries,
                    member_notes = excluded.member_notes,
                    updated_at = excluded.updated_at
                """,
                (
                    norm_gid,
                    next_style,
                    next_topics,
                    next_taboos,
                    next_notes,
                    ts,
                ),
            )

        return GroupProfile(
            group_id=norm_gid,
            interaction_style=next_style,
            frequent_topics=next_topics,
            taboos_and_boundaries=next_taboos,
            member_notes=next_notes,
            updated_at=ts,
            summary=existing.summary if existing else "",
            last_source_msg_id=existing.last_source_msg_id if existing else 0,
        )

    async def upsert_group_profile_summary(
        self,
        group_id: str,
        summary: str,
        *,
        last_source_msg_id: int,
        now: int | None = None,
    ) -> GroupProfile:
        gid = _require_non_empty(group_id, "group_id")
        msg_id = _validate_non_negative_int(last_source_msg_id, "last_source_msg_id")
        ts = _resolve_timestamp(now)
        async with self._db.transaction() as tx:
            await tx.execute(
                "INSERT INTO group_profiles"
                "(group_id,summary,last_source_msg_id,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(group_id) DO UPDATE SET summary=excluded.summary,"
                "last_source_msg_id=MAX(group_profiles.last_source_msg_id,"
                "excluded.last_source_msg_id),updated_at=excluded.updated_at",
                (gid, summary.strip(), msg_id, ts),
            )
            row = await tx.fetchone(
                f"SELECT {_GROUP_PROFILE_COLUMNS} FROM group_profiles WHERE group_id=?",
                (gid,),
            )
        assert row is not None
        return _row_to_group_profile(row)

    async def render_group_profile(self, group_id: str) -> str:
        """Render a compact Chinese Markdown section for the group profile."""
        profile = await self.get_group_profile(group_id)
        if profile is None:
            return ""
        if profile.summary:
            return f"## 当前群聊画像\n{profile.summary}"
        lines: list[str] = []
        if profile.interaction_style:
            lines.append(f"- 相处风格：{profile.interaction_style}")
        if profile.frequent_topics:
            lines.append(f"- 常见话题：{profile.frequent_topics}")
        if profile.taboos_and_boundaries:
            lines.append(f"- 禁忌与边界：{profile.taboos_and_boundaries}")
        if profile.member_notes:
            lines.append(f"- 成员备注：{profile.member_notes}")
        if not lines:
            return ""
        return "## 当前群聊画像\n" + "\n".join(lines)

    # ------------------------------------------------------------------
    # User profiles
    # ------------------------------------------------------------------

    async def get_user_profile(self, user_id: str) -> UserProfile | None:
        """Fetch full user profile (including ``private_notes``) for DM use."""
        norm_uid = _normalize_optional_id(user_id)
        if norm_uid is None:
            return None
        row = await self._db.fetchone(
            f"SELECT {_USER_PROFILE_COLUMNS} FROM user_profiles WHERE user_id = ?",
            (norm_uid,),
        )
        return _row_to_user_profile(row) if row is not None else None

    async def get_public_user_profile(
        self,
        user_id: str,
    ) -> PublicUserProfile | None:
        """Fetch public-only user profile; SQL explicitly excludes ``private_notes``."""
        norm_uid = _normalize_optional_id(user_id)
        if norm_uid is None:
            return None
        row = await self._db.fetchone(
            f"""
            SELECT {_PUBLIC_USER_PROFILE_COLUMNS}
            FROM user_profiles
            WHERE user_id = ?
            """,
            (norm_uid,),
        )
        return _row_to_public_user_profile(row) if row is not None else None

    async def patch_user_profile(
        self,
        user_id: str,
        *,
        aliases: Sequence[str] | None = None,
        add_aliases: Sequence[str] = (),
        interaction_style: str | None = None,
        topic_preferences: str | None = None,
        relationship: str | None = None,
        recent_focus: str | None = None,
        private_notes: str | None = None,
        now: int | None = None,
    ) -> UserProfile:
        """Create or partially update a user profile with alias deduplication."""
        norm_uid = _require_non_empty(user_id, "user_id")
        if aliases is not None and isinstance(aliases, (str, bytes, bytearray)):
            raise TypeError("aliases must be a sequence of strings, not a single str.")
        if isinstance(add_aliases, (str, bytes, bytearray)):
            raise TypeError(
                "add_aliases must be a sequence of strings, not a single str."
            )
        ts = _resolve_timestamp(now)

        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                f"""
                SELECT {_USER_PROFILE_COLUMNS}
                FROM user_profiles
                WHERE user_id = ?
                """,
                (norm_uid,),
            )
            existing = _row_to_user_profile(row) if row is not None else None

            base_aliases: list[str] = (
                list(aliases)
                if aliases is not None
                else list(existing.aliases if existing else ())
            )
            if add_aliases:
                base_aliases.extend(add_aliases)
            merged_aliases = _dedupe_aliases(base_aliases)

            next_style = (
                (existing.interaction_style if existing else "")
                if interaction_style is None
                else interaction_style.strip()
            )
            next_topics = (
                (existing.topic_preferences if existing else "")
                if topic_preferences is None
                else topic_preferences.strip()
            )
            next_relationship = (
                (existing.relationship if existing else "")
                if relationship is None
                else relationship.strip()
            )
            next_focus = (
                (existing.recent_focus if existing else "")
                if recent_focus is None
                else recent_focus.strip()
            )
            next_private = (
                (existing.private_notes if existing else "")
                if private_notes is None
                else private_notes.strip()
            )

            await tx.execute(
                """
                INSERT INTO user_profiles (
                    user_id,
                    aliases,
                    interaction_style,
                    topic_preferences,
                    relationship,
                    recent_focus,
                    private_notes,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    aliases = excluded.aliases,
                    interaction_style = excluded.interaction_style,
                    topic_preferences = excluded.topic_preferences,
                    relationship = excluded.relationship,
                    recent_focus = excluded.recent_focus,
                    private_notes = excluded.private_notes,
                    updated_at = excluded.updated_at
                """,
                (
                    norm_uid,
                    json.dumps(merged_aliases, ensure_ascii=False),
                    next_style,
                    next_topics,
                    next_relationship,
                    next_focus,
                    next_private,
                    ts,
                ),
            )

        return UserProfile(
            user_id=norm_uid,
            aliases=tuple(merged_aliases),
            interaction_style=next_style,
            topic_preferences=next_topics,
            relationship=next_relationship,
            recent_focus=next_focus,
            private_notes=next_private,
            updated_at=ts,
            brief_profile=existing.brief_profile if existing else "",
            brief_last_msg_id=existing.brief_last_msg_id if existing else 0,
            detailed_profile=existing.detailed_profile if existing else "",
            detailed_last_msg_id=existing.detailed_last_msg_id if existing else 0,
            affinity_score=existing.affinity_score if existing else 20,
            affinity_locked=existing.affinity_locked if existing else False,
            affinity_updated_at=existing.affinity_updated_at if existing else None,
        )

    async def upsert_user_brief_profile(
        self,
        user_id: str,
        brief_profile: str,
        *,
        add_aliases: Sequence[str] = (),
        last_msg_id: int = 0,
        now: int | None = None,
    ) -> PublicUserProfile:
        """Upsert public ``brief_profile`` & aliases (NEVER touches private cols)."""
        uid = _require_non_empty(user_id, "user_id")
        if isinstance(add_aliases, (str, bytes, bytearray)):
            raise TypeError("add_aliases must be a sequence of strings.")
        msg_id = _validate_non_negative_int(last_msg_id, "last_msg_id")
        ts = _resolve_timestamp(now)
        sel = (
            f"SELECT {_PUBLIC_USER_PROFILE_COLUMNS} FROM user_profiles "
            "WHERE user_id = ?"
        )
        async with self._db.transaction() as tx:
            row = await tx.fetchone(sel, (uid,))
            prev_als = _row_to_public_user_profile(row).aliases if row else ()
            als_json = json.dumps(
                _dedupe_aliases([*prev_als, *add_aliases]), ensure_ascii=False
            )
            await tx.execute(
                "INSERT INTO user_profiles "
                "(user_id, aliases, brief_profile, brief_last_msg_id, updated_at) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(user_id) DO UPDATE SET "
                "aliases=excluded.aliases, brief_profile=excluded.brief_profile, "
                "brief_last_msg_id="
                "MAX(user_profiles.brief_last_msg_id, excluded.brief_last_msg_id), "
                "updated_at=excluded.updated_at",
                (uid, als_json, brief_profile.strip(), msg_id, ts),
            )
            updated = await tx.fetchone(sel, (uid,))
        assert updated is not None
        return _row_to_public_user_profile(updated)

    async def upsert_user_detailed_profile(
        self,
        user_id: str,
        detailed_profile: str,
        *,
        last_msg_id: int = 0,
        now: int | None = None,
    ) -> UserProfile:
        """Upsert private ``detailed_profile`` (NEVER touches public cols)."""
        uid = _require_non_empty(user_id, "user_id")
        msg_id = _validate_non_negative_int(last_msg_id, "last_msg_id")
        ts = _resolve_timestamp(now)
        async with self._db.transaction() as tx:
            await tx.execute(
                "INSERT INTO user_profiles "
                "(user_id, detailed_profile, detailed_last_msg_id, updated_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(user_id) DO UPDATE SET "
                "detailed_profile=excluded.detailed_profile, detailed_last_msg_id="
                "MAX(user_profiles.detailed_last_msg_id, "
                "excluded.detailed_last_msg_id), updated_at=excluded.updated_at",
                (uid, detailed_profile.strip(), msg_id, ts),
            )
            updated = await tx.fetchone(
                f"SELECT {_USER_PROFILE_COLUMNS} FROM user_profiles WHERE user_id = ?",
                (uid,),
            )
        assert updated is not None
        return _row_to_user_profile(updated)

    async def get_user_affinity(
        self,
        user_id: str,
        *,
        default_score: int = 20,
    ) -> tuple[int, bool, float | None]:
        """Read ``(score, locked, updated_at)`` without creating empty profile rows."""
        norm_uid = _normalize_optional_id(user_id)
        if norm_uid is None:
            return int(default_score), False, None
        row = await self._db.fetchone(
            """
            SELECT affinity_score, affinity_locked, affinity_updated_at
            FROM user_profiles
            WHERE user_id = ?
            """,
            (norm_uid,),
        )
        if row is None:
            return int(default_score), False, None
        raw_ts = row["affinity_updated_at"]
        if raw_ts is None:
            return int(default_score), bool(row["affinity_locked"]), None
        return (
            int(row["affinity_score"]),
            bool(row["affinity_locked"]),
            float(raw_ts),
        )

    async def adjust_user_affinity(
        self,
        user_id: str,
        delta: int,
        *,
        default_score: int = 20,
        min_score: int = 0,
        max_score: int = 120,
        max_delta: int = 3,
        now: float | None = None,
    ) -> tuple[int, int, bool]:
        """Apply a clamped affinity delta; skips locked users and zero deltas."""
        uid = _require_non_empty(user_id, "user_id")
        clamped_delta = clamp_delta(delta, max_delta=max_delta)
        def_score = clamp_score(default_score, min_score=min_score, max_score=max_score)
        ts_float = time.time() if now is None else float(now)

        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                """
                SELECT affinity_score, affinity_locked, affinity_updated_at
                FROM user_profiles
                WHERE user_id = ?
                """,
                (uid,),
            )
            if row is not None:
                old_score = (
                    def_score
                    if row["affinity_updated_at"] is None
                    else int(row["affinity_score"])
                )
                if bool(row["affinity_locked"]) or clamped_delta == 0:
                    return old_score, old_score, False
                new_score = clamp_score(
                    old_score + clamped_delta,
                    min_score=min_score,
                    max_score=max_score,
                )
                if new_score == old_score:
                    return old_score, new_score, False
                await tx.execute(
                    """
                    UPDATE user_profiles
                    SET affinity_score = ?, affinity_updated_at = ?
                    WHERE user_id = ?
                    """,
                    (new_score, ts_float, uid),
                )
                return old_score, new_score, True

            old_score = def_score
            if clamped_delta == 0:
                return old_score, old_score, False
            new_score = clamp_score(
                old_score + clamped_delta,
                min_score=min_score,
                max_score=max_score,
            )
            if new_score == old_score:
                return old_score, new_score, False
            await tx.execute(
                """
                INSERT INTO user_profiles (
                    user_id, updated_at, affinity_score,
                    affinity_locked, affinity_updated_at
                )
                VALUES (?, ?, ?, 0, ?)
                """,
                (uid, int(ts_float), new_score, ts_float),
            )
            return old_score, new_score, True

    async def set_user_affinity(
        self,
        user_id: str,
        score: int,
        *,
        locked: bool | None = None,
        min_score: int = 0,
        max_score: int = 120,
        now: float | None = None,
    ) -> UserProfile:
        """Explicitly set affinity score and optional lock flag (for WebUI)."""
        uid = _require_non_empty(user_id, "user_id")
        clamped = clamp_score(score, min_score=min_score, max_score=max_score)
        ts_float = time.time() if now is None else float(now)
        ts_int = int(ts_float)

        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                "SELECT affinity_locked FROM user_profiles WHERE user_id = ?",
                (uid,),
            )
            if locked is None:
                eff_locked = bool(row["affinity_locked"]) if row is not None else False
            else:
                eff_locked = bool(locked)
            lock_int = 1 if eff_locked else 0
            await tx.execute(
                """
                INSERT INTO user_profiles (
                    user_id, updated_at, affinity_score,
                    affinity_locked, affinity_updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    affinity_score = excluded.affinity_score,
                    affinity_locked = excluded.affinity_locked,
                    affinity_updated_at = excluded.affinity_updated_at,
                    updated_at = MAX(user_profiles.updated_at, excluded.updated_at)
                """,
                (uid, ts_int, clamped, lock_int, ts_float),
            )
            updated = await tx.fetchone(
                f"SELECT {_USER_PROFILE_COLUMNS} FROM user_profiles WHERE user_id = ?",
                (uid,),
            )
        assert updated is not None
        return _row_to_user_profile(updated)

    async def list_bot_user_ids(self) -> list[str]:
        """Return all user IDs currently confirmed with ``is_bot = 1``."""
        rows = await self._db.fetchall(
            "SELECT user_id FROM user_profiles WHERE is_bot = 1 ORDER BY user_id ASC"
        )
        return [
            uid
            for row in rows
            if (uid := str(row["user_id"] or "").strip())
        ]

    async def get_user_bot_flags(
        self,
        user_ids: Sequence[str],
    ) -> dict[str, bool]:
        """Batch-query confirmed ``is_bot`` flags for ``user_ids``."""
        norm_ids: list[str] = []
        seen: set[str] = set()
        for raw in user_ids:
            uid = str(raw or "").strip()
            if uid and uid not in seen:
                seen.add(uid)
                norm_ids.append(uid)
        if not norm_ids:
            return {}
        flags: dict[str, bool] = dict.fromkeys(norm_ids, False)
        placeholders = ",".join("?" for _ in norm_ids)
        rows = await self._db.fetchall(
            f"SELECT user_id, is_bot FROM user_profiles "
            f"WHERE user_id IN ({placeholders})",
            tuple(norm_ids),
        )
        for row in rows:
            flags[str(row["user_id"])] = bool(row["is_bot"])
        return flags

    async def get_user_bot_status(
        self,
        user_id: str,
    ) -> tuple[bool, int, str, bool]:
        """Return ``(is_bot, bot_evidence_count, is_bot_reason, is_bot_locked)``."""
        uid = str(user_id or "").strip()
        if not uid:
            return False, 0, "", False
        row = await self._db.fetchone(
            """
            SELECT is_bot, bot_evidence_count, is_bot_reason, is_bot_locked
            FROM user_profiles
            WHERE user_id = ?
            """,
            (uid,),
        )
        if row is None:
            return False, 0, "", False
        return (
            bool(row["is_bot"]),
            int(row["bot_evidence_count"]),
            str(row["is_bot_reason"]),
            bool(row["is_bot_locked"]),
        )

    async def set_user_bot_status(
        self,
        user_id: str,
        *,
        is_bot: bool,
        reason: str = "",
        locked: bool | None = None,
        reset_evidence: bool = False,
        respect_lock: bool = False,
        now: int | None = None,
    ) -> bool:
        """Atomically upsert external-bot classification for ``user_id``."""
        uid = _require_non_empty(user_id, "user_id")
        ts = _resolve_timestamp(now)
        is_bot_int = 1 if is_bot else 0
        eff_reason = str(reason or "").strip()

        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                """
                SELECT bot_evidence_count, is_bot_locked
                FROM user_profiles
                WHERE user_id = ?
                """,
                (uid,),
            )
            if row is not None and respect_lock and bool(row["is_bot_locked"]):
                return False
            if locked is None:
                eff_locked = bool(row["is_bot_locked"]) if row is not None else False
            else:
                eff_locked = bool(locked)
            lock_int = 1 if eff_locked else 0
            old_evidence = int(row["bot_evidence_count"]) if row is not None else 0
            eff_evidence = 0 if (reset_evidence and not is_bot) else old_evidence
            await tx.execute(
                """
                INSERT INTO user_profiles (
                    user_id, updated_at, is_bot, bot_evidence_count,
                    is_bot_reason, is_bot_locked
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    is_bot = excluded.is_bot,
                    bot_evidence_count = excluded.bot_evidence_count,
                    is_bot_reason = excluded.is_bot_reason,
                    is_bot_locked = excluded.is_bot_locked,
                    updated_at = MAX(user_profiles.updated_at, excluded.updated_at)
                """,
                (uid, ts, is_bot_int, eff_evidence, eff_reason, lock_int),
            )
        return True

    async def record_bot_evidence(
        self,
        user_id: str,
        *,
        reason: str,
        threshold: int = 2,
        now: int | None = None,
    ) -> tuple[bool, int]:
        """Increment bot evidence for ``user_id`` and promote once threshold is met."""
        uid = _require_non_empty(user_id, "user_id")
        ts = _resolve_timestamp(now)
        eff_threshold = max(1, int(threshold))
        eff_reason = str(reason or "").strip()

        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                """
                SELECT is_bot, bot_evidence_count, is_bot_reason, is_bot_locked
                FROM user_profiles
                WHERE user_id = ?
                """,
                (uid,),
            )
            if row is not None and bool(row["is_bot_locked"]):
                return bool(row["is_bot"]), int(row["bot_evidence_count"])
            old_is_bot = bool(row["is_bot"]) if row is not None else False
            old_count = int(row["bot_evidence_count"]) if row is not None else 0
            old_reason = str(row["is_bot_reason"]) if row is not None else ""
            new_count = old_count + 1
            new_is_bot = old_is_bot or (new_count >= eff_threshold)
            final_reason = eff_reason or old_reason
            await tx.execute(
                """
                INSERT INTO user_profiles (
                    user_id, updated_at, is_bot, bot_evidence_count,
                    is_bot_reason, is_bot_locked
                )
                VALUES (?, ?, ?, ?, ?, 0)
                ON CONFLICT(user_id) DO UPDATE SET
                    is_bot = excluded.is_bot,
                    bot_evidence_count = excluded.bot_evidence_count,
                    is_bot_reason = excluded.is_bot_reason,
                    updated_at = MAX(user_profiles.updated_at, excluded.updated_at)
                """,
                (uid, ts, 1 if new_is_bot else 0, new_count, final_reason),
            )
        return new_is_bot, new_count

    async def clear_bot_evidence(
        self,
        user_id: str,
        *,
        reason: str = "",
        now: int | None = None,
    ) -> bool:
        """Reset bot flag & evidence when ``is_bot_locked == 0``."""
        uid = _require_non_empty(user_id, "user_id")
        ts = _resolve_timestamp(now)
        eff_reason = str(reason or "").strip()

        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                "SELECT is_bot_locked FROM user_profiles WHERE user_id = ?",
                (uid,),
            )
            if row is None or bool(row["is_bot_locked"]):
                return False
            await tx.execute(
                """
                UPDATE user_profiles
                SET is_bot = 0,
                    bot_evidence_count = 0,
                    is_bot_reason = ?,
                    updated_at = MAX(updated_at, ?)
                WHERE user_id = ? AND is_bot_locked = 0
                """,
                (eff_reason, ts, uid),
            )
        return True

    async def list_user_ids_by_min_affinity(
        self, min_score: int, *, default_score: int = 20
    ) -> list[str]:
        """Return user IDs whose effective ``affinity_score`` is ``>= min_score``."""
        d_score = int(default_score)
        rows = await self._db.fetchall(
            """
            SELECT user_id
            FROM user_profiles
            WHERE (
                CASE WHEN affinity_updated_at IS NULL THEN ? ELSE affinity_score END
            ) >= ?
            ORDER BY
                (
                    CASE WHEN affinity_updated_at IS NULL THEN ? ELSE affinity_score END
                ) DESC,
                user_id ASC
            """,
            (d_score, int(min_score), d_score),
        )
        return [str(r["user_id"]) for r in rows]

    async def render_private_profile(
        self,
        user_id: str,
        *,
        excluded_aliases: Sequence[str] = (),
        is_owner: bool = False,
        owner_name: str = "",
        owner_aliases: Sequence[str] = (),
    ) -> str:
        """Render a compact Chinese Markdown section for a DM user profile."""
        owner_line = ""
        if is_owner:
            resolved_name = str(owner_name or "").strip() or "主人"
            safe_owner_aliases = [
                a
                for a in _filter_conflicting_aliases(owner_aliases, excluded_aliases)
                if a.casefold() != resolved_name.casefold()
            ]
            if safe_owner_aliases:
                owner_line = (
                    f"- 身份：我的主人（称呼：{resolved_name}；"
                    f"常用群名：{'、'.join(safe_owner_aliases)}）"
                )
            else:
                owner_line = f"- 身份：我的主人（称呼：{resolved_name}）"

        profile = await self.get_user_profile(user_id)
        if profile is None:
            return f"## 当前私聊对象画像\n{owner_line}" if owner_line else ""
        if profile.detailed_profile:
            if owner_line:
                return f"## 当前私聊对象画像\n{owner_line}\n{profile.detailed_profile}"
            return f"## 当前私聊对象画像\n{profile.detailed_profile}"
        lines: list[str] = []
        if owner_line:
            lines.append(owner_line)
        safe_aliases = _filter_conflicting_aliases(profile.aliases, excluded_aliases)
        if safe_aliases:
            lines.append(f"- 昵称/别名：{'、'.join(safe_aliases)}")
        if profile.brief_profile:
            lines.append(f"- 公开简版画像：{profile.brief_profile}")
        if profile.interaction_style:
            lines.append(f"- 相处风格：{profile.interaction_style}")
        if profile.topic_preferences:
            lines.append(f"- 话题偏好：{profile.topic_preferences}")
        if profile.relationship:
            lines.append(f"- 关系定位：{profile.relationship}")
        if profile.private_notes:
            lines.append(f"- 私聊备注：{profile.private_notes}")
        return "## 当前私聊对象画像\n" + "\n".join(lines) if lines else ""

    async def render_public_user_brief(self, user_id: str) -> str:
        """Render a compact public brief line for ``user_id`` (public SQL only)."""
        return await self.render_public_user_hint(user_id)

    async def get_public_user_brief_entry(
        self,
        user_id: str,
        *,
        fallback_name: str = "",
        excluded_aliases: Sequence[str] = (),
    ) -> tuple[str, str] | None:
        """Return ``(display_label, brief_text)`` using public SQL columns only.

        NEVER reads ``private_notes`` or ``detailed_profile``. Returns ``None``
        when the user has no public profile or no non-empty public brief.
        """
        profile = await self.get_public_user_profile(user_id)
        if profile is None:
            return None
        brief_text = _extract_public_brief_text(profile)
        if not brief_text:
            return None
        safe_aliases = _filter_conflicting_aliases(profile.aliases, excluded_aliases)
        display_name = (
            safe_aliases[0] if safe_aliases else (fallback_name.strip() or "用户")
        )
        return (f"{display_name}({profile.user_id})", brief_text)

    async def render_group_snapshot_with_top_users(
        self,
        group_id: str,
        top_user_ids: Sequence[str],
        *,
        excluded_aliases: Sequence[str] = (),
        owner_qq: str = "",
        owner_name: str = "",
    ) -> tuple[str, tuple[str, ...]]:
        """Render group profile plus public briefs for top active members.

        Strictly uses :meth:`get_public_user_profile` (never touches
        ``private_notes`` or ``detailed_profile``) and returns
        ``(combined_snapshot_text, actually_included_user_ids)``.
        """
        group_block = await self.render_group_profile(group_id)
        norm_owner_qq = str(owner_qq or "").strip()
        _ = owner_name  # Omitted in group snapshots to protect owner privacy.
        member_lines: list[str] = []
        included_ids: list[str] = []
        for uid in _normalize_speaker_ids(top_user_ids):
            entry = await self.get_public_user_brief_entry(
                uid, excluded_aliases=excluded_aliases
            )
            if entry is None:
                continue
            label, brief_text = entry
            if norm_owner_qq and uid == norm_owner_qq:
                member_lines.append(f"- [主人] {label}：{brief_text}")
            else:
                member_lines.append(f"- {label}：{brief_text}")
            included_ids.append(uid)

        sections: list[str] = []
        if group_block:
            sections.append(group_block)
        if member_lines:
            sections.append("## 本群核心活跃成员印象\n" + "\n".join(member_lines))
        return "\n\n".join(sections), tuple(included_ids)

    async def render_public_user_hint(
        self,
        user_id: str,
        *,
        excluded_aliases: Sequence[str] = (),
    ) -> str:
        """Render a public user hint using :meth:`get_public_user_profile` only."""
        profile = await self.get_public_user_profile(user_id)
        if profile is None:
            return ""
        safe_aliases = _filter_conflicting_aliases(profile.aliases, excluded_aliases)
        if profile.brief_profile:
            alias_s = f"（{'、'.join(safe_aliases)}）" if safe_aliases else ""
            return f"- 用户 {profile.user_id}{alias_s}：{profile.brief_profile}"
        parts: list[str] = []
        if safe_aliases:
            parts.append(f"别名：{'、'.join(safe_aliases)}")
        if profile.interaction_style:
            parts.append(f"相处风格：{profile.interaction_style}")
        if profile.topic_preferences:
            parts.append(f"话题偏好：{profile.topic_preferences}")
        if profile.relationship:
            parts.append(f"关系：{profile.relationship}")
        return f"- 用户 {profile.user_id}：{'；'.join(parts)}" if parts else ""

    async def add_profile_observation(
        self,
        scope: ObservationScope,
        *,
        note: str,
        group_id: str | None = None,
        user_id: str | None = None,
        aliases: Sequence[str] = (),
        source_episode_id: int | None = None,
        now: int | None = None,
    ) -> int:
        """Insert a single unconsumed profile observation and return its ID."""
        if scope not in _VALID_OBS_SCOPES:
            raise ValueError(f"Invalid observation scope: {scope!r}")
        if isinstance(aliases, (str, bytes, bytearray)):
            raise TypeError("aliases must be a sequence of strings.")
        norm_note = _require_non_empty(note, "note")
        gid, uid = _normalize_optional_id(group_id), _normalize_optional_id(user_id)
        ep = _validate_optional_int(source_episode_id, "source_episode_id")
        bad = (
            (scope == "group" and not gid)
            or (scope == "user_public" and (not gid or not uid))
            or (scope == "user_private" and not uid)
        )
        if bad:
            raise ValueError(f"{scope} observation missing required group_id/user_id.")
        if scope == "user_private":
            gid = None
        als = _dedupe_aliases(aliases) if scope == "user_public" else []
        als_j, ts = json.dumps(als, ensure_ascii=False), _resolve_timestamp(now)
        sql = (
            "INSERT INTO profile_observations (scope,group_id,user_id,aliases_json,"
            "note,source_episode_id,created_at,consumed) VALUES (?,?,?,?,?,?,?,0)"
        )
        return (
            await self._db.execute(sql, (scope, gid, uid, als_j, norm_note, ep, ts))
        ).lastrowid

    async def _fetch_obs(
        self, where: str, params: tuple[Any, ...], limit: int
    ) -> list[ProfileObservation]:
        sql = (
            f"SELECT {_PROFILE_OBS_COLUMNS} FROM profile_observations "
            f"WHERE {where} AND consumed=0 ORDER BY id ASC LIMIT ?"
        )
        lim = _validate_positive_int(limit, "limit")
        return [
            _row_to_profile_observation(r)
            for r in await self._db.fetchall(sql, (*params, lim))
        ]

    async def list_unconsumed_group_observations(
        self, group_id: str, *, limit: int = 200
    ) -> list[ProfileObservation]:
        gid = _normalize_optional_id(group_id)
        if not gid:
            return []
        w = "scope IN ('group','user_public') AND group_id=?"
        return await self._fetch_obs(w, (gid,), limit)

    async def list_unconsumed_group_scope_observations(
        self, group_id: str, *, limit: int = 200
    ) -> list[ProfileObservation]:
        gid = _normalize_optional_id(group_id)
        if not gid:
            return []
        return await self._fetch_obs("scope='group' AND group_id=?", (gid,), limit)

    async def list_unconsumed_group_user_observations(
        self, group_id: str, *, limit: int = 200
    ) -> list[ProfileObservation]:
        gid = _normalize_optional_id(group_id)
        if not gid:
            return []
        return await self._fetch_obs(
            "scope='user_public' AND group_id=?", (gid,), limit
        )

    async def expire_stale_orphan_user_public_observations(
        self,
        group_id: str,
        *,
        older_than_ts: int,
        min_count: int = 2,
    ) -> int:
        """Mark stale orphan ``user_public`` observations (< ``min_count``) consumed."""
        gid = _normalize_optional_id(group_id)
        if not gid or min_count <= 1:
            return 0
        res = await self._db.execute(
            """
            UPDATE profile_observations
            SET consumed = 1
            WHERE scope = 'user_public'
              AND group_id = ?
              AND consumed = 0
              AND user_id IN (
                  SELECT user_id
                  FROM profile_observations
                  WHERE scope = 'user_public'
                    AND group_id = ?
                    AND consumed = 0
                    AND user_id IS NOT NULL
                  GROUP BY user_id
                  HAVING COUNT(*) < ? AND MAX(created_at) < ?
              )
            """,
            (gid, gid, int(min_count), int(older_than_ts)),
        )
        return res.rowcount

    async def list_unconsumed_private_observations(
        self, user_id: str, *, limit: int = 200
    ) -> list[ProfileObservation]:
        uid = _normalize_optional_id(user_id)
        if not uid:
            return []
        return await self._fetch_obs(
            "scope='user_private' AND user_id=?", (uid,), limit
        )

    async def _distinct_obs_col(self, col: str, scope_sql: str) -> list[str]:
        rows = await self._db.fetchall(
            f"SELECT DISTINCT {col} AS v FROM profile_observations "
            f"WHERE {scope_sql} AND {col} IS NOT NULL AND consumed = 0 ORDER BY {col}"
        )
        return [str(r["v"]) for r in rows]

    async def list_groups_with_unconsumed_observations(self) -> list[str]:
        return await self._distinct_obs_col(
            "group_id", "scope IN ('group', 'user_public')"
        )

    async def list_private_users_with_unconsumed_observations(self) -> list[str]:
        return await self._distinct_obs_col("user_id", "scope = 'user_private'")

    async def mark_observations_consumed(self, obs_ids: Sequence[int]) -> int:
        ids = [
            i
            for i in obs_ids
            if isinstance(i, int) and not isinstance(i, bool) and i > 0
        ]
        if not ids:
            return 0
        ph = ",".join("?" * len(ids))
        sql = f"UPDATE profile_observations SET consumed=1 WHERE id IN({ph}) AND consumed=0"  # noqa: E501
        return (await self._db.execute(sql, tuple(ids))).rowcount

    # ------------------------------------------------------------------
    # Memory items
    # ------------------------------------------------------------------

    async def add_memory(
        self,
        *,
        kind: MemoryKind,
        content: str,
        visibility: MemoryVisibility,
        owner_user_id: str | None = None,
        source_group_id: str | None = None,
        confidence: float = 0.7,
        evidence_count: int = 1,
        source_msg_start_id: int | None = None,
        source_msg_end_id: int | None = None,
        event_time: str | None = None,
        embedding: EmbeddingResult | None = None,
        now: int | None = None,
    ) -> int:
        """Insert a new active memory item, computing its embedding outside any tx."""
        (
            norm_kind,
            norm_content,
            norm_vis,
            norm_owner,
            norm_group,
            norm_conf,
            norm_evidence,
            norm_start,
            norm_end,
            norm_event_time,
        ) = _validate_memory_fields(
            kind=kind,
            content=content,
            visibility=visibility,
            owner_user_id=owner_user_id,
            source_group_id=source_group_id,
            confidence=confidence,
            evidence_count=evidence_count,
            source_msg_start_id=source_msg_start_id,
            source_msg_end_id=source_msg_end_id,
            event_time=event_time,
        )

        resolved_embedding = embedding
        if resolved_embedding is None and self._embedding_client is not None:
            resolved_embedding = await self._embedding_client.embed_one(
                norm_content,
                scene="embedding_memory",
                text_type="document",
            )

        emb_blob = resolved_embedding.blob if resolved_embedding is not None else None
        emb_model = (
            resolved_embedding.model_tag if resolved_embedding is not None else None
        )
        ts = _resolve_timestamp(now)

        result = await self._db.execute(
            """
            INSERT INTO memory_items (
                kind,
                content,
                owner_user_id,
                source_group_id,
                visibility,
                embedding,
                embedding_model,
                status,
                superseded_by,
                confidence,
                evidence_count,
                source_msg_start_id,
                source_msg_end_id,
                event_time,
                created_at,
                updated_at,
                last_accessed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                norm_kind,
                norm_content,
                norm_owner,
                norm_group,
                norm_vis,
                emb_blob,
                emb_model,
                norm_conf,
                norm_evidence,
                norm_start,
                norm_end,
                norm_event_time,
                ts,
                ts,
            ),
        )
        self._vector_index.invalidate()
        return result.lastrowid

    async def get_memory(self, memory_id: int) -> MemoryItem | None:
        """Fetch a single memory item by primary key, regardless of status."""
        row = await self._db.fetchone(
            f"SELECT {_MEMORY_ITEM_COLUMNS} FROM memory_items WHERE id = ?",
            (int(memory_id),),
        )
        return _row_to_memory_item(row) if row is not None else None

    async def list_active_memories(
        self,
        *,
        group_id: str | None = None,
        user_id: str | None = None,
        active_speaker_ids: Sequence[str] = (),
        limit: int = 50,
    ) -> list[MemoryItem]:
        """List active memories visible in the given group or private scope."""
        norm_limit = _validate_non_negative_int(limit, "limit")
        base_sql, params = _build_visible_active_query(
            group_id=group_id,
            user_id=user_id,
            active_speaker_ids=active_speaker_ids,
        )
        if norm_limit == 0:
            return []
        rows = await self._db.fetchall(
            f"{base_sql}\nORDER BY updated_at DESC, id DESC\nLIMIT ?",
            [*params, norm_limit],
        )
        return [_row_to_memory_item(row) for row in rows]

    async def reinforce_memory(
        self,
        memory_id: int,
        *,
        confidence_boost: float = 0.05,
        source_msg_end_id: int | None = None,
        now: int | None = None,
    ) -> bool:
        """Increment ``evidence_count`` and boost confidence of an active memory."""
        boost = _validate_non_negative_float(confidence_boost, "confidence_boost")
        norm_end = _validate_optional_int(source_msg_end_id, "source_msg_end_id")
        ts = _resolve_timestamp(now)
        result = await self._db.execute(
            """
            UPDATE memory_items
            SET evidence_count = evidence_count + 1,
                confidence = ROUND(MIN(1.0, confidence + ?), 4),
                source_msg_end_id = COALESCE(?, source_msg_end_id),
                updated_at = ?
            WHERE id = ? AND status = 'active'
            """,
            (boost, norm_end, ts, int(memory_id)),
        )
        return result.rowcount > 0

    async def supersede_memory(
        self,
        old_memory_id: int,
        *,
        kind: MemoryKind,
        content: str,
        visibility: MemoryVisibility,
        owner_user_id: str | None = None,
        source_group_id: str | None = None,
        confidence: float = 0.7,
        source_msg_start_id: int | None = None,
        source_msg_end_id: int | None = None,
        event_time: str | None = None,
        embedding: EmbeddingResult | None = None,
        now: int | None = None,
    ) -> int:
        """Atomically replace an active memory item with a newer version.

        Computes any required embedding outside the SQLite transaction, then
        inserts the new row and marks ``old_memory_id`` as ``superseded`` in
        one atomic ``BEGIN IMMEDIATE`` transaction.
        """
        (
            norm_kind,
            norm_content,
            norm_vis,
            norm_owner,
            norm_group,
            norm_conf,
            _,
            norm_start,
            norm_end,
            norm_event_time,
        ) = _validate_memory_fields(
            kind=kind,
            content=content,
            visibility=visibility,
            owner_user_id=owner_user_id,
            source_group_id=source_group_id,
            confidence=confidence,
            evidence_count=1,
            source_msg_start_id=source_msg_start_id,
            source_msg_end_id=source_msg_end_id,
            event_time=event_time,
        )
        old_id = int(old_memory_id)

        # Pre-check outside tx so we avoid paying an embedding API call for an
        # obviously missing/inactive row; the authoritative check still runs
        # inside the transaction below.
        pre_row = await self._db.fetchone(
            "SELECT status FROM memory_items WHERE id = ?",
            (old_id,),
        )
        if pre_row is None:
            raise ValueError(f"Memory item {old_id} does not exist.")
        if str(pre_row["status"]) != "active":
            raise ValueError(
                f"Memory item {old_id} is not active (status={pre_row['status']!r})."
            )

        resolved_embedding = embedding
        if resolved_embedding is None and self._embedding_client is not None:
            resolved_embedding = await self._embedding_client.embed_one(
                norm_content,
                scene="embedding_memory",
                text_type="document",
            )

        emb_blob = resolved_embedding.blob if resolved_embedding is not None else None
        emb_model = (
            resolved_embedding.model_tag if resolved_embedding is not None else None
        )
        ts = _resolve_timestamp(now)

        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                "SELECT status FROM memory_items WHERE id = ?",
                (old_id,),
            )
            if row is None:
                raise ValueError(f"Memory item {old_id} does not exist.")
            if str(row["status"]) != "active":
                raise ValueError(
                    f"Memory item {old_id} is not active (status={row['status']!r})."
                )

            insert_res = await tx.execute(
                """
                INSERT INTO memory_items (
                    kind,
                    content,
                    owner_user_id,
                    source_group_id,
                    visibility,
                    embedding,
                    embedding_model,
                    status,
                    superseded_by,
                    confidence,
                    evidence_count,
                    source_msg_start_id,
                    source_msg_end_id,
                    event_time,
                    created_at,
                    updated_at,
                    last_accessed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?, 1, ?, ?, ?, ?, ?, 0)
                """,
                (
                    norm_kind,
                    norm_content,
                    norm_owner,
                    norm_group,
                    norm_vis,
                    emb_blob,
                    emb_model,
                    norm_conf,
                    norm_start,
                    norm_end,
                    norm_event_time,
                    ts,
                    ts,
                ),
            )
            new_id = insert_res.lastrowid
            update_res = await tx.execute(
                """
                UPDATE memory_items
                SET status = 'superseded',
                    superseded_by = ?,
                    updated_at = ?
                WHERE id = ? AND status = 'active'
                """,
                (new_id, ts, old_id),
            )
            if update_res.rowcount != 1:
                raise RuntimeError(
                    f"Failed to mark memory item {old_id} as superseded."
                )
        self._vector_index.invalidate()
        return new_id

    async def delete_memory(
        self,
        memory_id: int,
        *,
        now: int | None = None,
    ) -> bool:
        """Soft-delete a memory item by setting ``status = 'deleted'``."""
        ts = _resolve_timestamp(now)
        result = await self._db.execute(
            """
            UPDATE memory_items
            SET status = 'deleted',
                updated_at = ?
            WHERE id = ? AND status != 'deleted'
            """,
            (ts, int(memory_id)),
        )
        if result.rowcount > 0:
            self._vector_index.invalidate()
        return result.rowcount > 0

    async def _load_vector_entries(
        self,
        model_tag: str | None,
        expected_bytes: int,
    ) -> list[tuple[int, bytes]]:
        if model_tag is not None:
            rows = await self._db.fetchall(
                """
                SELECT id, embedding
                FROM memory_items
                WHERE status = 'active'
                  AND embedding IS NOT NULL
                  AND embedding_model = ?
                  AND length(embedding) = ?
                """,
                (model_tag, expected_bytes),
            )
        else:
            rows = await self._db.fetchall(
                """
                SELECT id, embedding
                FROM memory_items
                WHERE status = 'active'
                  AND embedding IS NOT NULL
                  AND length(embedding) = ?
                """,
                (expected_bytes,),
            )
        return [(int(r["id"]), bytes(r["embedding"])) for r in rows]

    async def search_memories(
        self,
        query: str,
        *,
        group_id: str | None,
        user_id: str | None = None,
        active_speaker_ids: Sequence[str] = (),
        limit: int | None = None,
        now: int | None = None,
        skip_rerank: bool = False,
        query_embedding: Sequence[float] | EmbeddingResult | None = None,
        query_embedding_model_tag: str | None = None,
        allow_embed_fetch: bool = True,
    ) -> list[MemorySearchHit]:
        """Search visible active memories using vector/lexical recall + Jev rerank.

        Never performs HTTP requests inside a SQLite transaction. Updates
        ``last_accessed_at`` for the returned memory items.

        Args:
            query: Natural-language query text (also used for lexical fallback
                and optional Jev reranking).
            group_id: Target group ID, or ``None`` for private chat.
            user_id: Target user ID for private chat scope.
            active_speaker_ids: Active speaker user IDs in group scope.
            limit: Optional maximum number of hits to return.
            now: Optional Unix timestamp override for ``last_accessed_at``.
            skip_rerank: When ``True``, skips Stage-2 Jev reranking.
            query_embedding: Optional precomputed query vector (either an
                :class:`EmbeddingResult` or a numeric sequence) to avoid
                redundant embedding API calls.
            query_embedding_model_tag: Optional model tag paired with a raw
                sequence ``query_embedding``.
        """
        if not self._config.enabled:
            return []
        cleaned_query = query.strip() if isinstance(query, str) else ""
        if not cleaned_query:
            return []

        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int)
        ):
            raise ValueError(f"limit must be an int or None, got {limit!r}.")
        effective_limit = self._config.max_recall_items if limit is None else limit

        base_sql, params = _build_visible_active_query(
            group_id=group_id,
            user_id=user_id,
            active_speaker_ids=active_speaker_ids,
        )
        if effective_limit <= 0:
            return []

        rows = await self._db.fetchall(
            f"{base_sql}\nORDER BY updated_at DESC, id DESC",
            params,
        )
        if not rows:
            return []
        visible_items = [_row_to_memory_item(row) for row in rows]
        items_by_id = {item.id: item for item in visible_items}

        # Stage 1: Resolve query vector (precomputed, LRU cache, or API outside tx).
        q_vec: Sequence[float] | None = None
        q_dim: int = 0
        q_model_tag: str | None = None
        if isinstance(query_embedding, EmbeddingResult):
            q_vec = unpack_vector(query_embedding.blob)
            q_dim = query_embedding.dimension
            q_model_tag = query_embedding.model_tag
        elif query_embedding is not None:
            q_vec = query_embedding
            q_dim = len(query_embedding)
            if query_embedding_model_tag is not None:
                q_model_tag = query_embedding_model_tag
            else:
                inferred = self._resolve_target_model_tag()
                cfg = getattr(self._embedding_client, "_config", None)
                cfg_dim = getattr(cfg, "dimensions", None) if cfg is not None else None
                q_model_tag = inferred if (inferred and cfg_dim == q_dim) else None
        elif self._embedding_client is not None and allow_embed_fetch:
            cached = self._get_cached_query_embedding(cleaned_query)
            if cached is not None:
                q_emb: EmbeddingResult | None = cached
            else:
                q_emb = await self._embedding_client.embed_one(
                    cleaned_query,
                    scene="embedding_memory",
                    text_type="query",
                )
                if q_emb is not None:
                    self._put_cached_query_embedding(cleaned_query, q_emb)
            if q_emb is not None:
                q_vec = unpack_vector(q_emb.blob)
                q_dim = q_emb.dimension
                q_model_tag = q_emb.model_tag

        stage1: list[_Stage1Candidate] = []
        if q_vec is not None and q_dim > 0:
            expected_bytes = q_dim * 4
            eligible_ids: set[int] = set()
            for item in visible_items:
                if (
                    item.embedding is not None
                    and len(item.embedding) == expected_bytes
                    and (q_model_tag is None or item.embedding_model == q_model_tag)
                ):
                    eligible_ids.add(item.id)

            # Force rebuild if index is missing any eligible row not known invalid
            # (handles out-of-band direct SQL edits in tests/migrations) or if an
            # untagged query's dimension differs.
            if (
                not self._vector_index.is_dirty
                and self._vector_index.dimension not in (0, q_dim)
            ) or (
                not self._vector_index.is_dirty
                and q_model_tag == self._vector_index.model_tag
                and any(
                    iid not in self._vector_index
                    and iid not in self._vector_index.invalid_ids
                    for iid in eligible_ids
                )
            ):
                self._vector_index.invalidate()

            vec_hits = await self._vector_index.search(
                q_vec,
                top_k=len(eligible_ids),
                min_score=self._config.min_vector_similarity,
                allowed_ids=eligible_ids,
                loader=lambda: self._load_vector_entries(q_model_tag, expected_bytes),
                model_tag=q_model_tag,
            )
            for iid, sim in vec_hits:
                item = items_by_id[iid]
                stage1.append(
                    _Stage1Candidate(
                        item=item,
                        vector_score=sim,
                        sort_key=(
                            1,
                            sim,
                            item.confidence,
                            item.updated_at,
                            item.id,
                        ),
                    )
                )

            # Lexical fallback for visible items lacking a valid indexed vector.
            for item in visible_items:
                if item.id in eligible_ids and item.id in self._vector_index:
                    continue
                if (
                    item.id in eligible_ids
                    and item.id in self._vector_index.invalid_ids
                ):
                    logger.warning(
                        "Invalid stored embedding on memory %d; falling back to "
                        "lexical matching.",
                        item.id,
                    )
                lex = _lexical_match_score(cleaned_query, item.content)
                if lex > 0.0:
                    stage1.append(
                        _Stage1Candidate(
                            item=item,
                            vector_score=None,
                            sort_key=(
                                0,
                                lex + 0.05 * item.confidence,
                                item.confidence,
                                item.updated_at,
                                item.id,
                            ),
                        )
                    )
        else:
            for item in visible_items:
                lex = _lexical_match_score(cleaned_query, item.content)
                if lex > 0.0:
                    stage1.append(
                        _Stage1Candidate(
                            item=item,
                            vector_score=None,
                            sort_key=(
                                0,
                                lex + 0.05 * item.confidence,
                                item.confidence,
                                item.updated_at,
                                item.id,
                            ),
                        )
                    )

        if not stage1:
            return []

        stage1.sort(key=lambda c: c.sort_key, reverse=True)
        stage1 = stage1[: self._config.vector_top_k]

        # Stage 2: Single-shot Jev relevance rerank (outside any DB tx).
        hits: list[MemorySearchHit]
        if self._jev_client is not None and not skip_rerank:
            rerank = await self._jev_client.rerank_memories(
                query=cleaned_query,
                candidates=[c.item.content for c in stage1],
                threshold=self._config.rerank_threshold,
            )
            if not rerank.degraded:
                hits = [
                    MemorySearchHit(
                        item=stage1[idx].item,
                        vector_score=stage1[idx].vector_score,
                        rerank_score=rerank.scores[idx],
                    )
                    for idx in rerank.ranked_indices
                ]
            else:
                hits = [
                    MemorySearchHit(
                        item=c.item,
                        vector_score=c.vector_score,
                        rerank_score=None,
                    )
                    for c in stage1
                ]
        else:
            hits = [
                MemorySearchHit(
                    item=c.item,
                    vector_score=c.vector_score,
                    rerank_score=None,
                )
                for c in stage1
            ]

        hits = hits[:effective_limit]
        if not hits:
            return []

        ts = _resolve_timestamp(now)
        hit_ids = [hit.item.id for hit in hits]
        placeholders = ", ".join("?" for _ in hit_ids)
        await self._db.execute(
            f"""
            UPDATE memory_items
            SET last_accessed_at = ?
            WHERE id IN ({placeholders})
            """,
            [ts, *hit_ids],
        )
        return [
            MemorySearchHit(
                item=replace(hit.item, last_accessed_at=ts),
                vector_score=hit.vector_score,
                rerank_score=hit.rerank_score,
            )
            for hit in hits
        ]

    # ------------------------------------------------------------------
    # Group jargon (delegates to kb_entity once group_jargon is renamed)
    # ------------------------------------------------------------------

    async def _table_exists(self, name: str) -> bool:
        row = await self._db.fetchone(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
            (name,),
        )
        return row is not None

    async def upsert_jargon(
        self,
        group_id: str,
        term: str,
        meaning: str,
        *,
        confidence: float = 0.7,
        confidence_boost: float = 0.05,
        now: int | None = None,
    ) -> int:
        """Insert or reinforce a group-scoped jargon/meme term (case-insensitive)."""
        norm_gid = _require_non_empty(group_id, "group_id")
        norm_term = _require_non_empty(term, "term")
        norm_meaning = _require_non_empty(meaning, "meaning")
        norm_conf = _validate_unit_float(confidence, "confidence")
        boost = _validate_non_negative_float(confidence_boost, "confidence_boost")
        ts = _resolve_timestamp(now)

        if not await self._table_exists("group_jargon"):
            if self._kb_store is not None:
                eid, _ = await self._kb_store.upsert_entity(
                    scope=norm_gid,
                    name=norm_term,
                    card=norm_meaning,
                    basis="manual",
                    verified=norm_conf >= self._config.jargon_min_confidence,
                    now=ts,
                )
                return int(eid)
            return 0

        async with self._db.transaction() as tx:
            await tx.execute(
                """
                INSERT INTO group_jargon (
                    group_id, term, meaning, confidence, evidence_count, updated_at
                )
                VALUES (?, ?, ?, ?, 1, ?)
                ON CONFLICT(group_id, term) DO UPDATE SET
                    meaning = excluded.meaning,
                    evidence_count = group_jargon.evidence_count + 1,
                    confidence = MIN(
                        1.0,
                        MAX(group_jargon.confidence, excluded.confidence) + ?
                    ),
                    updated_at = excluded.updated_at
                """,
                (norm_gid, norm_term, norm_meaning, norm_conf, ts, boost),
            )
            row = await tx.fetchone(
                "SELECT id FROM group_jargon WHERE group_id = ? AND term = ?",
                (norm_gid, norm_term),
            )
            if row is None:
                raise RuntimeError(
                    f"Failed to retrieve upserted jargon ID for ({norm_gid!r}, "
                    f"{norm_term!r})."
                )
            return int(row["id"])

    async def list_group_jargon(
        self,
        group_id: str,
        *,
        min_confidence: float = 0.0,
        limit: int = 100,
    ) -> list[JargonEntry]:
        """List jargon entries for a group filtered by ``min_confidence``."""
        norm_min = _validate_unit_float(min_confidence, "min_confidence")
        norm_limit = _validate_non_negative_int(limit, "limit")
        norm_gid = _normalize_optional_id(group_id)
        if norm_gid is None or norm_limit == 0:
            return []
        if not await self._table_exists("group_jargon"):
            if not await self._table_exists("kb_entity"):
                return []
            where = ["scope IN (?, 'global')"]
            params: list[Any] = [norm_gid]
            if norm_min >= self._config.jargon_min_confidence:
                where.append("verified_at IS NOT NULL")
            params.append(norm_limit)
            rows = await self._db.fetchall(
                f"""
                SELECT id, scope, name, card, updated_at, verified_at
                FROM kb_entity
                WHERE {" AND ".join(where)}
                ORDER BY (scope != 'global') DESC, updated_at DESC, id ASC
                LIMIT ?
                """,
                tuple(params),
            )
            return [
                JargonEntry(
                    id=int(r["id"]),
                    group_id=str(r["scope"]),
                    term=str(r["name"]),
                    meaning=str(r["card"]),
                    confidence=1.0 if r["verified_at"] is not None else 0.0,
                    evidence_count=1,
                    updated_at=int(r["updated_at"]),
                )
                for r in rows
            ]
        rows = await self._db.fetchall(
            f"""
            SELECT {_JARGON_COLUMNS}
            FROM group_jargon
            WHERE group_id = ? AND confidence >= ?
            ORDER BY confidence DESC, evidence_count DESC, id ASC
            LIMIT ?
            """,
            (norm_gid, norm_min, norm_limit),
        )
        return [_row_to_jargon_entry(row) for row in rows]

    async def match_jargon_in_text(
        self,
        group_id: str,
        text: str,
    ) -> list[JargonEntry]:
        """Match high-confidence group jargon terms appearing in ``text``.

        Uses ASCII-safe boundary lookarounds (avoiding ``\\b`` so CJK neighbors
        like ``"今晚go吗"`` match ``"go"``, while ``"good"`` and ``"C++"`` for
        ``"C"`` do not false-match).
        """
        if not isinstance(text, str) or not text.strip():
            return []
        norm_gid = _normalize_optional_id(group_id)
        if norm_gid is None:
            return []
        if not await self._table_exists("group_jargon"):
            if not await self._table_exists("kb_entity"):
                return []
            entries = await self.list_group_jargon(
                norm_gid,
                min_confidence=self._config.jargon_min_confidence,
                limit=500,
            )
            matched_kb: list[JargonEntry] = []
            max_matches = self._config.jargon_max_matches
            for entry in entries:
                if _compile_jargon_pattern(entry.term).search(text) is not None:
                    matched_kb.append(entry)
                    if len(matched_kb) >= max_matches:
                        break
            return matched_kb

        rows = await self._db.fetchall(
            f"""
            SELECT {_JARGON_COLUMNS}
            FROM group_jargon
            WHERE group_id = ? AND confidence >= ?
            ORDER BY confidence DESC, evidence_count DESC, id ASC
            """,
            (norm_gid, self._config.jargon_min_confidence),
        )
        if not rows:
            return []

        matched: list[JargonEntry] = []
        max_matches = self._config.jargon_max_matches
        for row in rows:
            entry = _row_to_jargon_entry(row)
            if _compile_jargon_pattern(entry.term).search(text) is not None:
                matched.append(entry)
                if len(matched) >= max_matches:
                    break
        return matched

    async def get_summary_counts(self) -> dict[str, int]:
        """Return aggregate row counts across memory tables for the WebUI."""
        has_jargon = await self._table_exists("group_jargon")
        has_kb = (not has_jargon) and await self._table_exists("kb_entity")
        jargon_sub = (
            "(SELECT COUNT(*) FROM group_jargon)"
            if has_jargon
            else ("(SELECT COUNT(*) FROM kb_entity)" if has_kb else "0")
        )
        row = await self._db.fetchone(
            f"""
            SELECT
                (SELECT COUNT(*) FROM memory_items WHERE status = 'active')
                    AS active_items,
                (SELECT COUNT(*) FROM memory_items WHERE status = 'superseded')
                    AS superseded_items,
                (SELECT COUNT(*) FROM group_profiles) AS groups_count,
                (SELECT COUNT(*) FROM user_profiles) AS users_count,
                {jargon_sub} AS jargon_count
            """
        )
        if row is None:
            return {
                "active_items": 0,
                "superseded_items": 0,
                "groups_count": 0,
                "users_count": 0,
                "jargon_count": 0,
            }
        return {
            "active_items": int(row["active_items"]),
            "superseded_items": int(row["superseded_items"]),
            "groups_count": int(row["groups_count"]),
            "users_count": int(row["users_count"]),
            "jargon_count": int(row["jargon_count"]),
        }

    async def query_webui_memories(
        self,
        *,
        status: str = "active",
        kind: str = "",
        visibility: str = "",
        group_id: str = "",
        user_id: str = "",
        q: str = "",
        limit: int = 100,
    ) -> dict[str, Any]:
        """Query memory items, profiles, and jargon for the read-only WebUI."""
        norm_limit = max(1, min(200, int(limit)))
        norm_status = status.strip().lower()
        if norm_status not in {"active", "superseded", "all"}:
            norm_status = "active"
        norm_kind = kind.strip().lower()
        norm_vis = visibility.strip().lower()
        norm_gid = group_id.strip()
        norm_uid = user_id.strip()
        norm_q = q.strip().lower()
        escaped_q = norm_q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like_pat = f"%{escaped_q}%" if escaped_q else ""

        counts = await self.get_summary_counts()
        has_jargon = await self._table_exists("group_jargon")
        has_kb = (not has_jargon) and await self._table_exists("kb_entity")
        has_messages = await self._table_exists("messages")

        available_groups = await self._query_available_groups(has_messages=has_messages)

        jargon_gid_union = (
            "UNION SELECT group_id AS gid FROM group_jargon"
            if has_jargon
            else (
                "UNION SELECT scope AS gid FROM kb_entity WHERE scope != 'global'"
                if has_kb
                else ""
            )
        )
        gid_rows = await self._db.fetchall(
            f"""
            SELECT DISTINCT gid FROM (
                SELECT source_group_id AS gid FROM memory_items
                WHERE source_group_id IS NOT NULL AND length(trim(source_group_id)) > 0
                {jargon_gid_union}
            )
            WHERE gid IS NOT NULL AND length(trim(gid)) > 0
            ORDER BY gid ASC
            """
        )
        uid_rows = await self._db.fetchall(
            """
            SELECT DISTINCT uid FROM (
                SELECT user_id AS uid FROM user_profiles
                UNION
                SELECT owner_user_id AS uid FROM memory_items
                WHERE owner_user_id IS NOT NULL AND length(trim(owner_user_id)) > 0
            )
            WHERE uid IS NOT NULL AND length(trim(uid)) > 0
            ORDER BY uid ASC
            """
        )
        gid_set = {
            str(g["group_id"]).strip()
            for g in available_groups
            if str(g.get("group_id") or "").strip()
        }
        for r in gid_rows:
            gid_val = str(r["gid"] or "").strip()
            if gid_val:
                gid_set.add(gid_val)
        group_ids = sorted(gid_set)
        user_ids = [str(r["uid"]) for r in uid_rows]

        # 1. memory_items (never serialize raw binary embedding bytes)
        item_where: list[str] = []
        item_params: list[Any] = []
        if norm_status == "all":
            item_where.append("status IN ('active', 'superseded')")
        else:
            item_where.append("status = ?")
            item_params.append(norm_status)
        if norm_kind:
            item_where.append("kind = ?")
            item_params.append(norm_kind)
        if norm_vis:
            item_where.append("visibility = ?")
            item_params.append(norm_vis)
        if norm_gid:
            item_where.append("source_group_id = ?")
            item_params.append(norm_gid)
        if norm_uid:
            item_where.append("owner_user_id = ?")
            item_params.append(norm_uid)
        if like_pat:
            item_where.append(
                "(LOWER(content) LIKE ? ESCAPE '\\' "
                "OR LOWER(COALESCE(owner_user_id, '')) LIKE ? ESCAPE '\\' "
                "OR LOWER(COALESCE(source_group_id, '')) LIKE ? ESCAPE '\\' "
                "OR LOWER(COALESCE(event_time, '')) LIKE ? ESCAPE '\\')"
            )
            item_params.extend([like_pat, like_pat, like_pat, like_pat])
        item_params.append(norm_limit)

        item_rows = await self._db.fetchall(
            f"""
            SELECT id, kind, content, owner_user_id, source_group_id, visibility,
                   (embedding IS NOT NULL AND length(embedding) > 0) AS has_embedding,
                   embedding_model, status, superseded_by, confidence,
                   evidence_count, event_time, created_at, updated_at, last_accessed_at
            FROM memory_items
            WHERE {" AND ".join(item_where)}
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
            """,
            tuple(item_params),
        )
        items = [
            {
                "id": int(r["id"]),
                "kind": str(r["kind"]),
                "content": str(r["content"]),
                "owner_user_id": r["owner_user_id"],
                "source_group_id": r["source_group_id"],
                "visibility": str(r["visibility"]),
                "has_embedding": bool(r["has_embedding"]),
                "embedding_model": r["embedding_model"],
                "status": str(r["status"]),
                "superseded_by": r["superseded_by"],
                "confidence": float(r["confidence"]),
                "evidence_count": int(r["evidence_count"]),
                "event_time": r["event_time"],
                "created_at": int(r["created_at"]),
                "updated_at": int(r["updated_at"]),
                "last_accessed_at": int(r["last_accessed_at"]),
            }
            for r in item_rows
        ]

        # 2. group_profiles
        grp_where: list[str] = []
        grp_params: list[Any] = []
        if norm_gid:
            grp_where.append("group_id = ?")
            grp_params.append(norm_gid)
        if like_pat:
            grp_where.append(
                "(LOWER(group_id) LIKE ? ESCAPE '\\' "
                "OR LOWER(summary) LIKE ? ESCAPE '\\' "
                "OR LOWER(interaction_style) LIKE ? ESCAPE '\\' "
                "OR LOWER(frequent_topics) LIKE ? ESCAPE '\\' "
                "OR LOWER(taboos_and_boundaries) LIKE ? ESCAPE '\\' "
                "OR LOWER(member_notes) LIKE ? ESCAPE '\\')"
            )
            grp_params.extend([like_pat] * 6)
        grp_sql = f"SELECT {_GROUP_PROFILE_COLUMNS} FROM group_profiles"
        if grp_where:
            grp_sql += " WHERE " + " AND ".join(grp_where)
        grp_sql += " ORDER BY updated_at DESC LIMIT ?"
        grp_params.append(norm_limit)
        grp_rows = await self._db.fetchall(grp_sql, tuple(grp_params))
        groups = [
            {
                "group_id": str(r["group_id"]),
                "summary": str(r["summary"]),
                "interaction_style": str(r["interaction_style"]),
                "frequent_topics": str(r["frequent_topics"]),
                "taboos_and_boundaries": str(r["taboos_and_boundaries"]),
                "member_notes": str(r["member_notes"]),
                "updated_at": int(r["updated_at"]),
            }
            for r in grp_rows
        ]

        # 3. group_jargon (or kb_entity after PR2 migration)
        jargon: list[dict[str, Any]] = []
        if has_jargon:
            jrg_where: list[str] = []
            jrg_params: list[Any] = []
            if norm_gid:
                jrg_where.append("group_id = ?")
                jrg_params.append(norm_gid)
            if like_pat:
                jrg_where.append(
                    "(LOWER(group_id) LIKE ? ESCAPE '\\' "
                    "OR LOWER(term) LIKE ? ESCAPE '\\' "
                    "OR LOWER(meaning) LIKE ? ESCAPE '\\')"
                )
                jrg_params.extend([like_pat] * 3)
            jrg_sql = f"SELECT {_JARGON_COLUMNS} FROM group_jargon"
            if jrg_where:
                jrg_sql += " WHERE " + " AND ".join(jrg_where)
            jrg_sql += " ORDER BY updated_at DESC, confidence DESC LIMIT ?"
            jrg_params.append(norm_limit)
            jrg_rows = await self._db.fetchall(jrg_sql, tuple(jrg_params))
            jargon = [
                {
                    "id": int(r["id"]),
                    "group_id": str(r["group_id"]),
                    "term": str(r["term"]),
                    "meaning": str(r["meaning"]),
                    "confidence": float(r["confidence"]),
                    "evidence_count": int(r["evidence_count"]),
                    "updated_at": int(r["updated_at"]),
                }
                for r in jrg_rows
            ]
        elif has_kb:
            jrg_where = []
            jrg_params = []
            if norm_gid:
                jrg_where.append("scope = ?")
                jrg_params.append(norm_gid)
            if like_pat:
                jrg_where.append(
                    "(LOWER(scope) LIKE ? ESCAPE '\\' "
                    "OR LOWER(name) LIKE ? ESCAPE '\\' "
                    "OR LOWER(card) LIKE ? ESCAPE '\\')"
                )
                jrg_params.extend([like_pat] * 3)
            jrg_sql = (
                "SELECT id, scope, name, card, basis, verified_at, updated_at "
                "FROM kb_entity"
            )
            if jrg_where:
                jrg_sql += " WHERE " + " AND ".join(jrg_where)
            jrg_sql += " ORDER BY updated_at DESC LIMIT ?"
            jrg_params.append(norm_limit)
            jrg_rows = await self._db.fetchall(jrg_sql, tuple(jrg_params))

            ev_stats: dict[int, tuple[int, int]] = {}
            if jrg_rows and await self._table_exists("kb_evidence"):
                entity_ids = [int(r["id"]) for r in jrg_rows]
                placeholders = ",".join("?" for _ in entity_ids)
                if await self._table_exists("kb_alias"):
                    ev_sql = (
                        "SELECT e.id AS entity_id, "
                        "COUNT(DISTINCT ev.id) AS evidence_count, "
                        "COUNT(DISTINCT CASE WHEN ev.user_id != '' "
                        "THEN ev.user_id END) AS distinct_speakers "
                        "FROM kb_entity e "
                        "LEFT JOIN kb_alias a ON a.entity_id = e.id "
                        "JOIN kb_evidence ev "
                        "  ON (ev.term_norm = a.alias_norm "
                        "      OR ev.term_norm = LOWER(TRIM(e.name))) "
                        " AND (ev.group_id = e.scope OR e.scope = 'global') "
                        " AND ev.kind NOT IN ('veto', 'shadow') "
                        f"WHERE e.id IN ({placeholders}) "
                        "GROUP BY e.id"
                    )
                else:
                    ev_sql = (
                        "SELECT e.id AS entity_id, "
                        "COUNT(DISTINCT ev.id) AS evidence_count, "
                        "COUNT(DISTINCT CASE WHEN ev.user_id != '' "
                        "THEN ev.user_id END) AS distinct_speakers "
                        "FROM kb_entity e "
                        "JOIN kb_evidence ev "
                        "  ON ev.term_norm = LOWER(TRIM(e.name)) "
                        " AND (ev.group_id = e.scope OR e.scope = 'global') "
                        " AND ev.kind NOT IN ('veto', 'shadow') "
                        f"WHERE e.id IN ({placeholders}) "
                        "GROUP BY e.id"
                    )
                ev_rows = await self._db.fetchall(ev_sql, tuple(entity_ids))
                for er in ev_rows:
                    ev_stats[int(er["entity_id"])] = (
                        int(er["evidence_count"] or 0),
                        int(er["distinct_speakers"] or 0),
                    )

            jargon = []
            for r in jrg_rows:
                eid = int(r["id"])
                ev_cnt, spk_cnt = ev_stats.get(eid, (0, 0))
                verified_at = (
                    int(r["verified_at"]) if r["verified_at"] is not None else None
                )
                verified = verified_at is not None
                jargon.append(
                    {
                        "id": eid,
                        "group_id": str(r["scope"]),
                        "term": str(r["name"]),
                        "meaning": str(r["card"]),
                        "basis": str(r["basis"]),
                        "verified": verified,
                        "verified_at": verified_at,
                        "confidence": 1.0 if verified else 0.0,
                        "evidence_count": ev_cnt,
                        "distinct_speakers": spk_cnt,
                        "source": "kb",
                        "updated_at": int(r["updated_at"]),
                    }
                )

        # 4. user_profiles (or group-scoped human speakers when group_id is provided)
        users: list[dict[str, Any]] = []
        group_member_stats: dict[str, int] | None = None
        if norm_gid:
            total_members, profiled_members = await self._query_group_member_stats(
                norm_gid,
                has_messages=has_messages,
            )
            group_member_stats = {
                "total": total_members,
                "profiled": profiled_members,
            }
            if has_messages:
                gm_where: list[str] = []
                gm_params: list[Any] = [norm_gid]
                if norm_uid:
                    gm_where.append("gm.user_id = ?")
                    gm_params.append(norm_uid)
                if like_pat:
                    gm_where.append(
                        "(LOWER(gm.user_id) LIKE ? ESCAPE '\\' "
                        "OR LOWER(COALESCE(gm.group_latest_name, '')) "
                        "LIKE ? ESCAPE '\\' "
                        "OR LOWER(COALESCE(up.aliases, '')) LIKE ? ESCAPE '\\' "
                        "OR LOWER(COALESCE(up.brief_profile, '')) LIKE ? ESCAPE '\\' "
                        "OR LOWER(COALESCE(up.interaction_style, '')) "
                        "LIKE ? ESCAPE '\\' "
                        "OR LOWER(COALESCE(up.topic_preferences, '')) "
                        "LIKE ? ESCAPE '\\' "
                        "OR LOWER(COALESCE(up.relationship, '')) LIKE ? ESCAPE '\\')"
                    )
                    gm_params.extend([like_pat] * 7)
                gm_sql = """
                    WITH ranked_msgs AS (
                        SELECT
                            user_id,
                            sender_name,
                            created_at,
                            id,
                            ROW_NUMBER() OVER (
                                PARTITION BY user_id
                                ORDER BY
                                    CASE
                                        WHEN length(trim(sender_name)) > 0 THEN 0
                                        ELSE 1
                                    END,
                                    id DESC
                            ) AS rn
                        FROM messages
                        WHERE group_id = ?
                          AND role = 'user'
                          AND is_dry_run = 0
                          AND recalled = 0
                          AND length(trim(user_id)) > 0
                    ),
                    group_members AS (
                        SELECT
                            user_id,
                            COUNT(*) AS group_msg_count,
                            MAX(created_at) AS group_last_active_at,
                            MAX(
                                CASE WHEN rn = 1 THEN sender_name ELSE '' END
                            ) AS group_latest_name
                        FROM ranked_msgs
                        GROUP BY user_id
                    )
                    SELECT
                        gm.user_id,
                        gm.group_msg_count,
                        gm.group_last_active_at,
                        gm.group_latest_name,
                        up.aliases,
                        up.brief_profile,
                        up.interaction_style,
                        up.topic_preferences,
                        up.relationship,
                        up.updated_at,
                        up.affinity_score,
                        up.affinity_locked,
                        up.affinity_updated_at,
                        up.is_bot,
                        up.bot_evidence_count,
                        up.is_bot_reason,
                        up.is_bot_locked
                    FROM group_members gm
                    LEFT JOIN user_profiles up ON up.user_id = gm.user_id
                """
                if gm_where:
                    gm_sql += " WHERE " + " AND ".join(gm_where)
                gm_sql += (
                    " ORDER BY gm.group_last_active_at DESC, "
                    "gm.group_msg_count DESC, gm.user_id ASC LIMIT ?"
                )
                gm_params.append(norm_limit)
                gm_rows = await self._db.fetchall(gm_sql, tuple(gm_params))
                for r in gm_rows:
                    brief = str(r["brief_profile"] or "")
                    users.append(
                        {
                            "user_id": str(r["user_id"]),
                            "aliases": list(_parse_aliases_json(r["aliases"]))
                            if r["aliases"]
                            else [],
                            "brief_profile": brief,
                            "interaction_style": str(r["interaction_style"] or ""),
                            "topic_preferences": str(r["topic_preferences"] or ""),
                            "relationship": str(r["relationship"] or ""),
                            "updated_at": int(r["updated_at"])
                            if r["updated_at"] is not None
                            else 0,
                            "affinity_score": int(r["affinity_score"])
                            if r["affinity_score"] is not None
                            else 20,
                            "affinity_locked": bool(r["affinity_locked"])
                            if r["affinity_locked"] is not None
                            else False,
                            "affinity_updated_at": (
                                float(r["affinity_updated_at"])
                                if r["affinity_updated_at"] is not None
                                else None
                            ),
                            "group_msg_count": int(r["group_msg_count"]),
                            "group_last_active_at": int(r["group_last_active_at"]),
                            "group_latest_name": str(r["group_latest_name"] or ""),
                            "has_profile": bool(brief.strip()),
                            "is_bot": bool(r["is_bot"])
                            if r["is_bot"] is not None
                            else False,
                            "bot_evidence_count": int(r["bot_evidence_count"])
                            if r["bot_evidence_count"] is not None
                            else 0,
                            "is_bot_reason": str(r["is_bot_reason"] or ""),
                            "is_bot_locked": bool(r["is_bot_locked"])
                            if r["is_bot_locked"] is not None
                            else False,
                        }
                    )
        else:
            usr_where: list[str] = []
            usr_params: list[Any] = []
            if norm_uid:
                usr_where.append("user_id = ?")
                usr_params.append(norm_uid)
            if like_pat:
                usr_where.append(
                    "(LOWER(user_id) LIKE ? ESCAPE '\\' "
                    "OR LOWER(aliases) LIKE ? ESCAPE '\\' "
                    "OR LOWER(brief_profile) LIKE ? ESCAPE '\\' "
                    "OR LOWER(detailed_profile) LIKE ? ESCAPE '\\' "
                    "OR LOWER(interaction_style) LIKE ? ESCAPE '\\' "
                    "OR LOWER(topic_preferences) LIKE ? ESCAPE '\\' "
                    "OR LOWER(relationship) LIKE ? ESCAPE '\\' "
                    "OR LOWER(private_notes) LIKE ? ESCAPE '\\')"
                )
                usr_params.extend([like_pat] * 8)
            usr_sql = f"SELECT {_USER_PROFILE_COLUMNS} FROM user_profiles"
            if usr_where:
                usr_sql += " WHERE " + " AND ".join(usr_where)
            usr_sql += " ORDER BY updated_at DESC LIMIT ?"
            usr_params.append(norm_limit)
            usr_rows = await self._db.fetchall(usr_sql, tuple(usr_params))
            users = [
                {
                    "user_id": str(r["user_id"]),
                    "aliases": list(_parse_aliases_json(r["aliases"])),
                    "brief_profile": str(r["brief_profile"]),
                    "detailed_profile": str(r["detailed_profile"]),
                    "interaction_style": str(r["interaction_style"]),
                    "topic_preferences": str(r["topic_preferences"]),
                    "relationship": str(r["relationship"]),
                    "private_notes": str(r["private_notes"]),
                    "updated_at": int(r["updated_at"]),
                    "has_profile": bool(str(r["brief_profile"]).strip()),
                    "affinity_score": int(r["affinity_score"]),
                    "affinity_locked": bool(r["affinity_locked"]),
                    "affinity_updated_at": (
                        float(r["affinity_updated_at"])
                        if r["affinity_updated_at"] is not None
                        else None
                    ),
                    "is_bot": bool(r["is_bot"]),
                    "bot_evidence_count": int(r["bot_evidence_count"]),
                    "is_bot_reason": str(r["is_bot_reason"]),
                    "is_bot_locked": bool(r["is_bot_locked"]),
                }
                for r in usr_rows
            ]

        return {
            "counts": counts,
            "available_groups": available_groups,
            "group_member_stats": group_member_stats,
            "filter_options": {
                "group_ids": group_ids,
                "user_ids": user_ids,
            },
            "items": items,
            "groups": groups,
            "jargon": jargon,
            "users": users,
        }

    async def _query_available_groups(
        self,
        *,
        has_messages: bool,
    ) -> list[dict[str, Any]]:
        """Merge ``group_profiles`` and active ``messages`` groups by recency."""
        merged: dict[str, dict[str, Any]] = {}

        gp_rows = await self._db.fetchall(
            f"SELECT {_GROUP_PROFILE_COLUMNS} FROM group_profiles"
        )
        for r in gp_rows:
            gid = str(r["group_id"] or "").strip()
            if not gid:
                continue
            has_profile = any(
                str(r[col] or "").strip()
                for col in (
                    "summary",
                    "interaction_style",
                    "frequent_topics",
                    "taboos_and_boundaries",
                    "member_notes",
                )
            )
            merged[gid] = {
                "group_id": gid,
                "msg_count": 0,
                "last_active_at": int(r["updated_at"] or 0),
                "has_profile": has_profile,
            }

        if has_messages:
            msg_rows = await self._db.fetchall(
                """
                SELECT
                    group_id,
                    COUNT(*) AS msg_count,
                    MAX(created_at) AS last_active_at
                FROM messages
                WHERE group_id IS NOT NULL
                  AND length(trim(group_id)) > 0
                  AND is_dry_run = 0
                  AND recalled = 0
                GROUP BY group_id
                """
            )
            for r in msg_rows:
                gid = str(r["group_id"] or "").strip()
                if not gid:
                    continue
                msg_count = int(r["msg_count"] or 0)
                msg_last = int(r["last_active_at"] or 0)
                existing = merged.get(gid)
                if existing is None:
                    merged[gid] = {
                        "group_id": gid,
                        "msg_count": msg_count,
                        "last_active_at": msg_last,
                        "has_profile": False,
                    }
                else:
                    existing["msg_count"] = msg_count
                    existing["last_active_at"] = max(
                        int(existing["last_active_at"]),
                        msg_last,
                    )

        result = list(merged.values())
        result.sort(
            key=lambda item: (
                -int(item["last_active_at"]),
                -int(item["msg_count"]),
                str(item["group_id"]),
            )
        )
        return result

    async def _query_group_member_stats(
        self,
        group_id: str,
        *,
        has_messages: bool | None = None,
    ) -> tuple[int, int]:
        """Return ``(total, profiled)`` counts for active group human speakers."""
        norm_gid = str(group_id or "").strip()
        if not norm_gid:
            return 0, 0
        if has_messages is None:
            has_messages = await self._table_exists("messages")
        if not has_messages:
            return 0, 0
        stat_row = await self._db.fetchone(
            """
            WITH speakers AS (
                SELECT DISTINCT user_id
                FROM messages
                WHERE group_id = ?
                  AND role = 'user'
                  AND is_dry_run = 0
                  AND recalled = 0
                  AND length(trim(user_id)) > 0
            )
            SELECT
                COUNT(*) AS member_total,
                SUM(
                    CASE
                        WHEN up.brief_profile IS NOT NULL
                         AND length(trim(up.brief_profile)) > 0
                        THEN 1
                        ELSE 0
                    END
                ) AS profiled_member_count
            FROM speakers s
            LEFT JOIN user_profiles up ON up.user_id = s.user_id
            """,
            (norm_gid,),
        )
        if stat_row is None:
            return 0, 0
        return (
            int(stat_row["member_total"] or 0),
            int(stat_row["profiled_member_count"] or 0),
        )

    async def get_webui_group_profile_detail(
        self,
        group_id: str,
    ) -> dict[str, Any]:
        """Return group profile plus group human speaker profile stats for WebUI."""
        norm_gid = str(group_id or "").strip()
        row = await self._db.fetchone(
            f"SELECT {_GROUP_PROFILE_COLUMNS} FROM group_profiles WHERE group_id = ?",
            (norm_gid,),
        )
        profile: dict[str, Any] | None = None
        if row is not None:
            profile = {
                "group_id": str(row["group_id"]),
                "summary": str(row["summary"]),
                "interaction_style": str(row["interaction_style"]),
                "frequent_topics": str(row["frequent_topics"]),
                "taboos_and_boundaries": str(row["taboos_and_boundaries"]),
                "member_notes": str(row["member_notes"]),
                "updated_at": int(row["updated_at"]),
            }

        member_total, profiled_member_count = await self._query_group_member_stats(
            norm_gid
        )

        return {
            "group_id": norm_gid,
            "profile": profile,
            "member_total": member_total,
            "profiled_member_count": profiled_member_count,
        }

    async def get_webui_user_profile_detail(
        self,
        user_id: str,
        *,
        scope: str = "group",
        group_id: str = "",
    ) -> dict[str, Any]:
        """Return user profile payload for WebUI with strict group/private scoping."""
        norm_uid = str(user_id or "").strip()
        norm_scope = (
            "private" if str(scope or "").strip().lower() == "private" else "group"
        )
        norm_gid = str(group_id or "").strip()

        row = await self._db.fetchone(
            f"SELECT {_USER_PROFILE_COLUMNS} FROM user_profiles WHERE user_id = ?",
            (norm_uid,),
        )
        brief_profile = str(row["brief_profile"]) if row is not None else ""
        payload: dict[str, Any] = {
            "user_id": norm_uid,
            "aliases": list(_parse_aliases_json(row["aliases"]))
            if row is not None
            else [],
            "brief_profile": brief_profile,
            "interaction_style": str(row["interaction_style"])
            if row is not None
            else "",
            "topic_preferences": str(row["topic_preferences"])
            if row is not None
            else "",
            "relationship": str(row["relationship"]) if row is not None else "",
            "updated_at": int(row["updated_at"]) if row is not None else 0,
            "has_profile": bool(brief_profile.strip()),
            "affinity_score": int(row["affinity_score"]) if row is not None else 20,
            "affinity_locked": bool(row["affinity_locked"])
            if row is not None
            else False,
            "affinity_updated_at": (
                float(row["affinity_updated_at"])
                if row is not None and row["affinity_updated_at"] is not None
                else None
            ),
            "is_bot": bool(row["is_bot"]) if row is not None else False,
            "bot_evidence_count": int(row["bot_evidence_count"])
            if row is not None
            else 0,
            "is_bot_reason": str(row["is_bot_reason"]) if row is not None else "",
            "is_bot_locked": bool(row["is_bot_locked"]) if row is not None else False,
        }
        if norm_scope == "private":
            payload["detailed_profile"] = (
                str(row["detailed_profile"]) if row is not None else ""
            )

        if norm_gid:
            group_msg_count = 0
            group_last_active_at = 0
            group_latest_name = ""
            if await self._table_exists("messages"):
                stat_row = await self._db.fetchone(
                    """
                    SELECT
                        COUNT(*) AS group_msg_count,
                        MAX(created_at) AS group_last_active_at
                    FROM messages
                    WHERE group_id = ?
                      AND user_id = ?
                      AND role = 'user'
                      AND is_dry_run = 0
                      AND recalled = 0
                    """,
                    (norm_gid, norm_uid),
                )
                if stat_row is not None:
                    group_msg_count = int(stat_row["group_msg_count"] or 0)
                    group_last_active_at = int(stat_row["group_last_active_at"] or 0)
                name_row = await self._db.fetchone(
                    """
                    SELECT sender_name
                    FROM messages
                    WHERE group_id = ?
                      AND user_id = ?
                      AND role = 'user'
                      AND is_dry_run = 0
                      AND recalled = 0
                      AND length(trim(sender_name)) > 0
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (norm_gid, norm_uid),
                )
                if name_row is not None:
                    group_latest_name = str(name_row["sender_name"] or "")
            payload["group_id"] = norm_gid
            payload["group_msg_count"] = group_msg_count
            payload["group_last_active_at"] = group_last_active_at
            payload["group_latest_name"] = group_latest_name

        return payload


def format_jargon_reminder(
    entries: Sequence[JargonEntry],
    *,
    wrap_tag: bool = True,
) -> str:
    """Format matched group jargon entries as an ephemeral reminder block."""
    lines = [f"- {entry.term}：{entry.meaning}" for entry in entries]
    if not lines:
        return ""
    body = "本群黑话/梗词参考（仅供理解语境，请自然交流勿生硬解释）：\n" + "\n".join(
        lines
    )
    if not wrap_tag:
        return body
    return f"<system-reminder>\n{body}\n</system-reminder>"


def format_mid_episode_user_reminder(
    entries: Sequence[tuple[str, str]],
    *,
    wrap_tag: bool = True,
) -> str:
    """Format mid-episode newcomer public briefs as an ephemeral reminder block."""
    lines: list[str] = []
    for label, brief in entries:
        clean_brief = str(brief).strip()
        if not clean_brief:
            continue
        clean_label = str(label).strip()
        if clean_brief.startswith("- "):
            lines.append(clean_brief)
        elif clean_label:
            lines.append(f"- {clean_label}：{clean_brief}")
        else:
            lines.append(f"- {clean_brief}")
    if not lines:
        return ""
    body = "【新加入对话成员印象】\n" + "\n".join(lines)
    if not wrap_tag:
        return body
    return f"<system-reminder>\n{body}\n</system-reminder>"


def build_recall_memory_tool(
    memory_store: MemoryStore,
    *,
    group_id: str | None,
    user_id: str,
    active_speaker_ids: Sequence[str] = (),
) -> ToolSpec:
    """Build a context-scoped ``recall_memory`` :class:`ToolSpec`.

    ``group_id``, ``user_id``, and ``active_speaker_ids`` are captured in the
    Python closure and never exposed in the tool schema so the LLM cannot spoof
    retrieval scope across chats or users.

    Args:
        memory_store: Initialized :class:`MemoryStore` instance.
        group_id: Current group QQ ID, or ``None`` for private chat.
        user_id: Current user/peer QQ ID.
        active_speaker_ids: Human speaker QQ IDs active in the current turn or
            window (used for group-scoped public memory recall).

    Returns:
        Configured :class:`spectra.llm.ToolSpec` named ``"recall_memory"``.
    """
    bound_group_id = _normalize_optional_id(group_id)
    bound_user_id = _require_non_empty(user_id, "user_id")
    bound_speakers = tuple(_normalize_speaker_ids(active_speaker_ids))

    async def _recall_memory(
        query: Any = "",
        limit: Any = None,
        **_ignored: Any,
    ) -> str:
        if not isinstance(query, str) or not query.strip():
            return "Error: 'query' must be a non-empty string."

        effective_limit: int | None
        if limit is None:
            effective_limit = None
        elif isinstance(limit, bool) or not isinstance(limit, int):
            return "Error: 'limit' must be an integer between 1 and 20."
        else:
            effective_limit = max(1, min(20, limit))

        hits = await memory_store.search_memories(
            query.strip(),
            group_id=bound_group_id,
            user_id=bound_user_id,
            active_speaker_ids=bound_speakers,
            limit=effective_limit,
        )
        payload = {
            "memories": [
                {
                    "id": hit.item.id,
                    "kind": hit.item.kind,
                    "content": hit.item.content,
                    "event_time": hit.item.event_time,
                    "confidence": round(hit.item.confidence, 4),
                }
                for hit in hits
            ]
        }
        return json.dumps(payload, ensure_ascii=False)

    return ToolSpec(
        name="recall_memory",
        description=(
            "按关键词或语义检索当前会话可见的长期记忆（事实、偏好、经历与约定）。"
            "仅在需要回忆过往信息时调用。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "要回忆的关键词或自然语言查询语句。",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "最多返回的记忆条数（可选，范围 1~20）。",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=_recall_memory,
    )
