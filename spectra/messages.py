"""Append-only chat message store backed by :class:`spectra.db.Database`.

Owns the ``messages`` and ``message_platform_ids`` SQLite tables and their
incremental schema migrations.
"""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
import time
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

import aiosqlite

from spectra.db import Database
from spectra.sanitizer import clean_assistant_text

MessageRole = Literal["user", "assistant"]

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        group_id TEXT,
        user_id TEXT NOT NULL,
        sender_name TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        content TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        platform_message_id TEXT
            CHECK (
                platform_message_id IS NULL
                OR length(trim(platform_message_id)) > 0
            ),
        reply_to_message_id TEXT
            CHECK (
                reply_to_message_id IS NULL
                OR length(trim(reply_to_message_id)) > 0
            )
    );
    CREATE INDEX idx_messages_group_id_id ON messages (group_id, id);
    CREATE INDEX idx_messages_private_user_id ON messages (user_id, id)
        WHERE group_id IS NULL;
    CREATE INDEX idx_messages_created_at ON messages (created_at);
    CREATE INDEX idx_messages_platform_id ON messages (platform_message_id)
        WHERE platform_message_id IS NOT NULL;

    CREATE TABLE message_platform_ids (
        message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
        platform_message_id TEXT NOT NULL
            CHECK (length(trim(platform_message_id)) > 0),
        PRIMARY KEY (message_id, platform_message_id)
    );
    CREATE INDEX idx_message_platform_ids_lookup
        ON message_platform_ids (platform_message_id, message_id);
    """,
    """
    ALTER TABLE messages ADD COLUMN media_json TEXT NOT NULL DEFAULT '[]';
    """,
    """
    ALTER TABLE messages ADD COLUMN group_seq INTEGER;
    ALTER TABLE messages ADD COLUMN topic_id INTEGER;
    CREATE INDEX IF NOT EXISTS idx_messages_group_seq
        ON messages (group_id, group_seq);
    CREATE INDEX IF NOT EXISTS idx_messages_group_topic
        ON messages (group_id, topic_id);
    CREATE TABLE IF NOT EXISTS group_seq_counters (
        group_id TEXT PRIMARY KEY,
        last_seq INTEGER NOT NULL DEFAULT 0
    );
    """,
    """
    ALTER TABLE messages ADD COLUMN is_dry_run INTEGER NOT NULL DEFAULT 0;
    """,
    """
    ALTER TABLE messages ADD COLUMN recalled INTEGER NOT NULL DEFAULT 0;
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_messages_active_group_user
        ON messages (group_id, user_id, id)
        WHERE group_id IS NOT NULL
          AND role = 'user'
          AND is_dry_run = 0
          AND recalled = 0;
    CREATE INDEX IF NOT EXISTS idx_messages_active_group_created
        ON messages (group_id, created_at)
        WHERE group_id IS NOT NULL
          AND is_dry_run = 0
          AND recalled = 0;
    """,
    """
    ALTER TABLE messages ADD COLUMN msg_uuid TEXT;
    CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_msg_uuid
        ON messages (msg_uuid)
        WHERE msg_uuid IS NOT NULL;
    """,
    """
    ALTER TABLE messages ADD COLUMN sender_role TEXT;
    """,
)

_RECALL_TOMBSTONE_TTL_SEC = 180.0
_RECALL_TOMBSTONE_MAX_SIZE = 2048

_SELECT_COLUMNS_NO_UUID = (
    "id, group_id, user_id, sender_name, role, content, created_at, "
    "platform_message_id, reply_to_message_id, media_json, group_seq, topic_id, "
    "is_dry_run, recalled"
)
_SELECT_COLUMNS = f"{_SELECT_COLUMNS_NO_UUID}, msg_uuid, sender_role"


def generate_message_uuid() -> str:
    """Generate a compact globally-unique message ID (e.g. ``msg_8f3a2c91b4e0``)."""
    return f"msg_{secrets.token_hex(6)}"


_MEDIA_TAG_RE = re.compile(
    r"\[(?:表情包|图片|梗图|擦边/色图|表情)(?:\s*[:：][^\]]*)?\]"
)
_BRACKET_TAG_RE = re.compile(
    r"\[(?:表情包|图片|梗图|擦边/色图|动画表情|表情|回复|语音|视频|文件|合并转发|分享卡片|图片识别中|表情包识别中)(?:[^\]]*)\]"
)
_AT_MENTION_QQ_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])@([^@\n]+?)\((\d+)\)|(?<![A-Za-z0-9._%+-])@(\d+)\b"
)
_TAIL_PUNCT_STRIP_CHARS = " \t\r\n。！？!?,，、~～…·.()（）[]【】"
_FAST_REPLY_WINDOW_SEC = 15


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


_NON_CONTENT_RE = re.compile(
    r"[\s\.,!?;:\"'`~\-_=+\(\)\[\]\{\}<>/\\|@#$%^&*"
    r"，。！？、；：“”‘’（）【】《》…—～·]+"
)
_PURE_STICKER_TAG_RE = re.compile(
    r"\[(?:表情包(?:识别中|\([^\]\n]*\))?(?:\s*[:：][^\]\n]*)?|动画表情(?:\s*[:：][^\]\n]*)?)\]"
)
_GENERIC_STICKER_CAPTIONS = frozenset({"[动画表情]", "[表情包]", "[表情]", "[图片]"})


def _is_sticker_media_item(item: Any) -> bool:
    if not isinstance(item, Mapping):
        return False
    kind = str(item.get("kind") or "").strip().lower()
    category = str(item.get("category") or "").strip().lower()
    return kind in {"sticker", "mface"} or category == "sticker"


def render_assistant_history(
    content: str,
    media: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Render an assistant history message with truthful outbound sticker markers.

    Combines cleaned assistant text with single-line ``[已发表情包：…]`` markers
    derived from authoritative ``media`` sticker entries. Suppresses legacy
    synthetic sticker-only ``content`` (e.g. ``[动画表情: ...]``) when sticker
    media is present so the sticker is never duplicated.
    """
    cleaned = clean_assistant_text(str(content or ""))
    sticker_items = [
        item
        for item in (media or ())
        if isinstance(item, Mapping)
        and str(item.get("kind") or "").strip().lower() == "sticker"
    ]
    if sticker_items and cleaned and is_pure_sticker_content(cleaned):
        cleaned = ""

    parts: list[str] = []
    if cleaned:
        parts.append(cleaned)
    for item in sticker_items:
        raw_caption = (
            str(item.get("caption") or "").strip()
            or str(item.get("description") or "").strip()
        )
        if raw_caption in _GENERIC_STICKER_CAPTIONS:
            norm_caption = ""
        else:
            norm_caption = " ".join(raw_caption.split())
            norm_caption = norm_caption.replace("[", "(").replace("]", ")").strip()
        if norm_caption:
            parts.append(f"[已发表情包：{norm_caption}]")
        else:
            parts.append("[已发表情包]")
    return "\n".join(parts)


def is_pure_sticker_content(
    content: str,
    media: Sequence[Any] = (),
) -> bool:
    """Return ``True`` if a message consists solely of sticker(s) with no other text."""
    text = str(content or "").strip()
    if not text:
        return bool(media) and all(_is_sticker_media_item(item) for item in media)
    if not _PURE_STICKER_TAG_RE.search(text):
        return False
    remainder = _PURE_STICKER_TAG_RE.sub("", text).strip()
    if remainder:
        return False
    if media and not all(_is_sticker_media_item(item) for item in media):
        return False
    return True


def is_effective_profile_message(content: str, *, min_chars: int = 5) -> bool:
    """Return whether ``content`` carries enough non-media text for profile gating."""
    if not isinstance(content, str) or not content:
        return False
    without_media = _MEDIA_TAG_RE.sub("", content)
    cleaned = _NON_CONTENT_RE.sub("", without_media)
    return len(cleaned) >= max(1, int(min_chars))


@dataclass(slots=True, frozen=True)
class MessageRecord:
    """Immutable chat message row from the ``messages`` table.

    Attributes:
        id: Monotonically increasing primary key and cursor.
        group_id: Group QQ ID for group messages, or ``None`` for private chat.
        user_id: Speaker QQ ID in group chat; peer user QQ ID in private chat
            (including when ``role == 'assistant'``).
        sender_name: Snapshot of sender display name at message time.
        role: Message role (``'user'`` or ``'assistant'``).
        content: Flattened text content of the message.
        created_at: Unix timestamp in seconds.
        platform_message_id: Primary OneBot platform message ID, if known.
        reply_to_message_id: Quoted OneBot platform message ID, if any.
    """

    id: int
    group_id: str | None
    user_id: str
    sender_name: str
    role: MessageRole
    content: str
    created_at: int
    platform_message_id: str | None = None
    reply_to_message_id: str | None = None
    media: list[dict[str, Any]] = field(default_factory=list)
    group_seq: int | None = None
    topic_id: int | None = None
    is_dry_run: bool = False
    recalled: bool = False
    msg_uuid: str = ""
    sender_role: str = ""


def _normalize_optional_id(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _normalize_sender_role(value: str | None) -> str | None:
    """Normalize group member role to ``'owner'``, ``'admin'``, or ``None``."""
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    if cleaned in ("owner", "admin"):
        return cleaned
    return None


def _parse_media_json(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    return [dict(item) for item in parsed if isinstance(item, Mapping)]


def _serialize_media_json(media: Sequence[Mapping[str, Any]] | None) -> str:
    if not media:
        return "[]"
    items = [dict(item) for item in media if isinstance(item, Mapping)]
    if not items:
        return "[]"
    return json.dumps(items, ensure_ascii=False, separators=(",", ":"))


def _row_to_record(row: aiosqlite.Row) -> MessageRecord:
    keys = row.keys()
    raw_media = row["media_json"] if "media_json" in keys else "[]"
    raw_group_seq = row["group_seq"] if "group_seq" in keys else None
    raw_topic_id = row["topic_id"] if "topic_id" in keys else None
    raw_is_dry_run = row["is_dry_run"] if "is_dry_run" in keys else 0
    raw_recalled = row["recalled"] if "recalled" in keys else 0
    raw_msg_uuid = row["msg_uuid"] if "msg_uuid" in keys else ""
    raw_sender_role = row["sender_role"] if "sender_role" in keys else ""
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
        topic_id=int(raw_topic_id) if raw_topic_id is not None else None,
        is_dry_run=bool(raw_is_dry_run),
        recalled=bool(raw_recalled),
        msg_uuid=str(raw_msg_uuid or ""),
        sender_role=_normalize_sender_role(raw_sender_role) or "",
    )


class MessageStore:
    """Async store for appending, querying, and pruning chat messages.

    Args:
        db: Connected :class:`spectra.db.Database` instance.
    """

    def __init__(self, db: Database) -> None:
        self._db = db
        self._recall_tombstones: dict[tuple[str, str], float] = {}
        self._has_msg_uuid_col: bool | None = None
        self._has_sender_role_col: bool | None = None
        self._has_media_json_col: bool | None = None

    async def _detect_optional_columns(self) -> None:
        """Detect optional columns on the underlying ``messages`` table."""
        if (
            self._has_msg_uuid_col is not None
            and self._has_sender_role_col is not None
            and self._has_media_json_col is not None
        ):
            return
        rows = await self._db.fetchall("PRAGMA table_info(messages)")
        col_names = {str(row["name"]) for row in rows}
        self._has_msg_uuid_col = "msg_uuid" in col_names
        self._has_sender_role_col = "sender_role" in col_names
        self._has_media_json_col = "media_json" in col_names

    async def _has_media_json_column(self) -> bool:
        """Return whether the underlying ``messages`` table has ``media_json``."""
        await self._detect_optional_columns()
        return bool(self._has_media_json_col)

    async def _has_msg_uuid_column(self) -> bool:
        """Return whether the underlying ``messages`` table has ``msg_uuid``."""
        await self._detect_optional_columns()
        return bool(self._has_msg_uuid_col)

    async def _has_sender_role_column(self) -> bool:
        """Return whether the underlying ``messages`` table has ``sender_role``."""
        await self._detect_optional_columns()
        return bool(self._has_sender_role_col)

    async def _select_columns(self) -> str:
        await self._detect_optional_columns()
        cols = _SELECT_COLUMNS_NO_UUID
        if self._has_msg_uuid_col:
            cols = f"{cols}, msg_uuid"
        if self._has_sender_role_col:
            cols = f"{cols}, sender_role"
        return cols

    def _prune_recall_tombstones(self, now: float | None = None) -> None:
        if not self._recall_tombstones:
            return
        cur = time.monotonic() if now is None else now
        expired = [k for k, exp in self._recall_tombstones.items() if exp <= cur]
        for k in expired:
            self._recall_tombstones.pop(k, None)
        while len(self._recall_tombstones) > _RECALL_TOMBSTONE_MAX_SIZE:
            self._recall_tombstones.pop(next(iter(self._recall_tombstones)), None)

    def _record_recall_tombstone(
        self,
        platform_message_id: str,
        *,
        group_id: str | None = None,
    ) -> None:
        now = time.monotonic()
        self._prune_recall_tombstones(now)
        gid_key = str(group_id).strip() if group_id is not None else ""
        key = (gid_key, platform_message_id)
        self._recall_tombstones.pop(key, None)
        self._recall_tombstones[key] = now + _RECALL_TOMBSTONE_TTL_SEC
        while len(self._recall_tombstones) > _RECALL_TOMBSTONE_MAX_SIZE:
            self._recall_tombstones.pop(next(iter(self._recall_tombstones)), None)

    def _consume_recall_tombstone(
        self,
        platform_ids: Sequence[str],
        *,
        group_id: str | None = None,
    ) -> bool:
        if not platform_ids or not self._recall_tombstones:
            return False
        now = time.monotonic()
        self._prune_recall_tombstones(now)
        gid_key = str(group_id).strip() if group_id is not None else ""
        matched = False
        for pid in platform_ids:
            exp = self._recall_tombstones.pop((gid_key, pid), None)
            if exp is not None and exp > now:
                matched = True
            if gid_key:
                wild_exp = self._recall_tombstones.pop(("", pid), None)
                if wild_exp is not None and wild_exp > now:
                    matched = True
        return matched

    async def init(self) -> None:
        """Apply schema migrations for ``messages`` and backfill ``msg_uuid``."""
        if self._db.read_only:
            await self._detect_optional_columns()
            return
        await self._db.migrate("messages", _MIGRATIONS)
        self._has_msg_uuid_col = True
        self._has_sender_role_col = True
        self._has_media_json_col = True
        async with self._db.transaction() as tx:
            missing_rows = await tx.fetchall(
                "SELECT id FROM messages WHERE msg_uuid IS NULL OR trim(msg_uuid) = ''"
            )
            if missing_rows:
                used: set[str] = set()
                for row in missing_rows:
                    row_id = int(row["id"])
                    for _attempt in range(8):
                        candidate = generate_message_uuid()
                        if candidate in used:
                            continue
                        try:
                            await tx.execute(
                                "UPDATE messages SET msg_uuid = ? WHERE id = ?",
                                (candidate, row_id),
                            )
                            used.add(candidate)
                            break
                        except sqlite3.IntegrityError:
                            continue
                    else:
                        raise RuntimeError(
                            f"Failed to allocate unique msg_uuid for id={row_id}"
                        )

    async def _append_message_internal(
        self,
        *,
        group_id: str | None,
        user_id: str,
        sender_name: str,
        role: MessageRole,
        content: str,
        created_at: int | None = None,
        platform_message_id: str | None = None,
        reply_to_message_id: str | None = None,
        extra_platform_ids: Sequence[str] = (),
        media: Sequence[Mapping[str, Any]] | None = None,
        is_dry_run: bool = False,
        msg_uuid: str | None = None,
        sender_role: str = "",
    ) -> MessageRecord:
        if role not in ("user", "assistant"):
            raise ValueError(f"Invalid message role: {role!r}")
        if isinstance(extra_platform_ids, (str, bytes, bytearray)):
            raise TypeError(
                "extra_platform_ids must be a sequence of IDs, not a single str."
            )
        if role == "assistant":
            content = clean_assistant_text(content)

        ts = int(time.time()) if created_at is None else int(created_at)
        norm_platform_id = _normalize_optional_id(platform_message_id)
        norm_reply_to = _normalize_optional_id(reply_to_message_id)
        norm_msg_uuid = _normalize_optional_id(msg_uuid) or generate_message_uuid()
        norm_sender_role = (
            _normalize_sender_role(sender_role)
            if group_id is not None and role == "user"
            else None
        )

        platform_ids: list[str] = []
        seen_ids: set[str] = set()
        if norm_platform_id is not None:
            platform_ids.append(norm_platform_id)
            seen_ids.add(norm_platform_id)
        for raw_pid in extra_platform_ids:
            pid = _normalize_optional_id(raw_pid)
            if pid is not None and pid not in seen_ids:
                platform_ids.append(pid)
                seen_ids.add(pid)

        primary_platform_id = platform_ids[0] if platform_ids else None
        media_items = (
            [dict(item) for item in media if isinstance(item, Mapping)] if media else []
        )
        media_json = _serialize_media_json(media_items)
        dry_run_flag = 1 if is_dry_run else 0

        if group_id is not None or platform_ids:
            async with self._db.transaction() as tx:
                group_seq: int | None = None
                gid: str | None = str(group_id) if group_id is not None else None
                recalled_on_insert = self._consume_recall_tombstone(
                    platform_ids,
                    group_id=gid,
                )
                insert_content = "[已撤回]" if recalled_on_insert else content
                insert_media_json = "[]" if recalled_on_insert else media_json
                insert_media = [] if recalled_on_insert else media_items
                recalled_flag = 1 if recalled_on_insert else 0

                if gid is not None:
                    ctr = await tx.fetchone(
                        "SELECT last_seq FROM group_seq_counters WHERE group_id = ?",
                        (gid,),
                    )
                    if ctr is not None:
                        group_seq = int(ctr["last_seq"]) + 1
                        await tx.execute(
                            "UPDATE group_seq_counters SET last_seq = ? "
                            "WHERE group_id = ?",
                            (group_seq, gid),
                        )
                    else:
                        max_row = await tx.fetchone(
                            "SELECT COALESCE(MAX(group_seq), 0) AS max_seq "
                            "FROM messages WHERE group_id = ?",
                            (gid,),
                        )
                        base = int(max_row["max_seq"]) if max_row is not None else 0
                        group_seq = base + 1
                        await tx.execute(
                            "INSERT INTO group_seq_counters (group_id, last_seq) "
                            "VALUES (?, ?)",
                            (gid, group_seq),
                        )
                result = await tx.execute(
                    "INSERT INTO messages (group_id, user_id, sender_name, role, "
                    "content, created_at, platform_message_id, reply_to_message_id, "
                    "media_json, group_seq, is_dry_run, recalled, msg_uuid, "
                    "sender_role) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        gid,
                        str(user_id),
                        sender_name,
                        role,
                        insert_content,
                        ts,
                        primary_platform_id,
                        norm_reply_to,
                        insert_media_json,
                        group_seq,
                        dry_run_flag,
                        recalled_flag,
                        norm_msg_uuid,
                        norm_sender_role,
                    ),
                )
                msg_id = result.lastrowid
                for pid in platform_ids:
                    await tx.execute(
                        "INSERT OR IGNORE INTO message_platform_ids "
                        "(message_id, platform_message_id) VALUES (?, ?)",
                        (msg_id, pid),
                    )
            return MessageRecord(
                id=int(msg_id),
                group_id=gid,
                user_id=str(user_id),
                sender_name=sender_name,
                role=role,
                content=insert_content,
                created_at=ts,
                platform_message_id=primary_platform_id,
                reply_to_message_id=norm_reply_to,
                media=insert_media,
                group_seq=group_seq,
                topic_id=None,
                is_dry_run=bool(is_dry_run),
                recalled=recalled_on_insert,
                msg_uuid=norm_msg_uuid,
                sender_role=norm_sender_role or "",
            )

        result = await self._db.execute(
            "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
            "created_at, platform_message_id, reply_to_message_id, media_json, "
            "is_dry_run, recalled, msg_uuid, sender_role) "
            "VALUES (NULL, ?, ?, ?, ?, ?, NULL, ?, ?, ?, 0, ?, NULL)",
            (
                str(user_id),
                sender_name,
                role,
                content,
                ts,
                norm_reply_to,
                media_json,
                dry_run_flag,
                norm_msg_uuid,
            ),
        )
        return MessageRecord(
            id=int(result.lastrowid),
            group_id=None,
            user_id=str(user_id),
            sender_name=sender_name,
            role=role,
            content=content,
            created_at=ts,
            platform_message_id=None,
            reply_to_message_id=norm_reply_to,
            media=media_items,
            group_seq=None,
            topic_id=None,
            is_dry_run=bool(is_dry_run),
            recalled=False,
            msg_uuid=norm_msg_uuid,
            sender_role="",
        )

    async def append_message_record(
        self,
        *,
        group_id: str | None,
        user_id: str,
        sender_name: str,
        role: MessageRole,
        content: str,
        created_at: int | None = None,
        platform_message_id: str | None = None,
        reply_to_message_id: str | None = None,
        extra_platform_ids: Sequence[str] = (),
        media: Sequence[Mapping[str, Any]] | None = None,
        is_dry_run: bool = False,
        msg_uuid: str | None = None,
        sender_role: str = "",
    ) -> MessageRecord:
        """Insert a chat message row and return the persisted :class:`MessageRecord`.

        If a matching recall tombstone was recorded before this insert arrived,
        the row is stored directly as ``recalled=True, content='[已撤回]', media=[]``.
        """
        return await self._append_message_internal(
            group_id=group_id,
            user_id=user_id,
            sender_name=sender_name,
            role=role,
            content=content,
            created_at=created_at,
            platform_message_id=platform_message_id,
            reply_to_message_id=reply_to_message_id,
            extra_platform_ids=extra_platform_ids,
            media=media,
            is_dry_run=is_dry_run,
            msg_uuid=msg_uuid,
            sender_role=sender_role,
        )

    async def append_message_with_seq(
        self,
        *,
        group_id: str | None,
        user_id: str,
        sender_name: str,
        role: MessageRole,
        content: str,
        created_at: int | None = None,
        platform_message_id: str | None = None,
        reply_to_message_id: str | None = None,
        extra_platform_ids: Sequence[str] = (),
        media: Sequence[Mapping[str, Any]] | None = None,
        is_dry_run: bool = False,
        msg_uuid: str | None = None,
        sender_role: str = "",
    ) -> tuple[int, int | None]:
        """Insert a chat message row and return ``(id, group_seq)``.

        For group messages (``group_id is not None``), atomically allocates a
        monotonically increasing per-group ``group_seq`` within the same
        SQLite transaction. For private messages (``group_id is None``),
        ``group_seq`` remains ``None``.
        """
        rec = await self._append_message_internal(
            group_id=group_id,
            user_id=user_id,
            sender_name=sender_name,
            role=role,
            content=content,
            created_at=created_at,
            platform_message_id=platform_message_id,
            reply_to_message_id=reply_to_message_id,
            extra_platform_ids=extra_platform_ids,
            media=media,
            is_dry_run=is_dry_run,
            msg_uuid=msg_uuid,
            sender_role=sender_role,
        )
        return rec.id, rec.group_seq

    async def append_message(self, **kwargs: Any) -> int:
        """Insert a single chat message row and return its generated ID."""
        msg_id, _ = await self.append_message_with_seq(**kwargs)
        return msg_id

    async def get_message(self, msg_id: int) -> MessageRecord | None:
        """Fetch a single message row by primary key ``id``."""
        cols = await self._select_columns()
        row = await self._db.fetchone(
            f"SELECT {cols} FROM messages WHERE id = ?",
            (int(msg_id),),
        )
        return _row_to_record(row) if row is not None else None

    async def get_message_by_uuid(self, msg_uuid: str) -> MessageRecord | None:
        """Fetch a single message row by exact ``msg_uuid`` (trimming whitespace)."""
        cleaned = str(msg_uuid or "").strip()
        if not cleaned:
            return None
        if not await self._has_msg_uuid_column():
            return None
        cols = await self._select_columns()
        row = await self._db.fetchone(
            f"SELECT {cols} FROM messages WHERE msg_uuid = ?",
            (cleaned,),
        )
        return _row_to_record(row) if row is not None else None

    async def get_messages_by_ids(
        self, msg_ids: Sequence[int]
    ) -> dict[int, MessageRecord]:
        """Fetch multiple message rows by primary key IDs in a single query."""
        unique_ids = list(dict.fromkeys(int(mid) for mid in msg_ids if int(mid) > 0))
        if not unique_ids:
            return {}
        cols = await self._select_columns()
        placeholders = ", ".join("?" for _ in unique_ids)
        rows = await self._db.fetchall(
            f"SELECT {cols} FROM messages WHERE id IN ({placeholders})",
            tuple(unique_ids),
        )
        return {int(row["id"]): _row_to_record(row) for row in rows}

    async def update_message_content(
        self,
        msg_id: int,
        *,
        content: str,
        media: Sequence[Mapping[str, Any]] | None = None,
    ) -> bool:
        """Atomically backfill ``content`` (and optional ``media_json``) for a row.

        Refuses to overwrite rows already marked ``recalled = 1`` so deferred
        vision completion can never resurrect recalled content.
        """
        if media is None:
            result = await self._db.execute(
                "UPDATE messages SET content = ? WHERE id = ? AND recalled = 0",
                (str(content), int(msg_id)),
            )
        else:
            media_json = _serialize_media_json(media)
            result = await self._db.execute(
                "UPDATE messages SET content = ?, media_json = ? "
                "WHERE id = ? AND recalled = 0",
                (str(content), media_json, int(msg_id)),
            )
        return result.rowcount > 0

    async def mark_message_recalled(
        self,
        platform_message_id: str,
        *,
        group_id: str | None = None,
    ) -> MessageRecord | None:
        """Soft-delete a recalled message by platform ID, scrubbing content & media.

        Resolves via ``message_platform_ids`` and ``messages.platform_message_id``
        (scoped to ``group_id`` when provided to prevent cross-group collisions),
        atomically sets ``recalled = 1, content = '[已撤回]', media_json = '[]'``,
        and returns the updated :class:`MessageRecord`, or ``None`` if not found.
        """
        norm_pid = _normalize_optional_id(platform_message_id)
        if norm_pid is None:
            return None

        async with self._db.transaction() as tx:
            if group_id is not None:
                gid = str(group_id).strip()
                if not gid:
                    return None
                hit = await tx.fetchone(
                    """
                    SELECT MAX(id) AS msg_id
                    FROM (
                        SELECT id
                        FROM messages
                        WHERE group_id = ? AND platform_message_id = ?
                        UNION ALL
                        SELECT m.id
                        FROM message_platform_ids mpi
                        JOIN messages m ON m.id = mpi.message_id
                        WHERE m.group_id = ? AND mpi.platform_message_id = ?
                    )
                    """,
                    (gid, norm_pid, gid, norm_pid),
                )
            else:
                hit = await tx.fetchone(
                    """
                    SELECT MAX(id) AS msg_id
                    FROM (
                        SELECT id
                        FROM messages
                        WHERE platform_message_id = ?
                        UNION ALL
                        SELECT m.id
                        FROM message_platform_ids mpi
                        JOIN messages m ON m.id = mpi.message_id
                        WHERE mpi.platform_message_id = ?
                    )
                    """,
                    (norm_pid, norm_pid),
                )
            if hit is None or hit["msg_id"] is None:
                self._record_recall_tombstone(
                    norm_pid,
                    group_id=str(group_id).strip() if group_id is not None else None,
                )
                return None
            msg_id = int(hit["msg_id"])
            await tx.execute(
                "UPDATE messages SET recalled = 1, content = '[已撤回]', "
                "media_json = '[]' WHERE id = ?",
                (msg_id,),
            )
            cols = await self._select_columns()
            updated = await tx.fetchone(
                f"SELECT {cols} FROM messages WHERE id = ?",
                (msg_id,),
            )
        return _row_to_record(updated) if updated is not None else None

    async def resolve_platform_message_id(
        self,
        *,
        platform_message_id: str,
        group_id: str | None,
        user_id: str,
    ) -> int | None:
        """Resolve a platform message ID to the latest ``messages.id`` in the same chat.

        Checks both ``messages.platform_message_id`` and
        ``message_platform_ids.platform_message_id`` strictly scoped to the same
        group or private peer chat.

        Args:
            platform_message_id: Platform message ID to look up.
            group_id: Group QQ ID for group chat, or ``None`` for private chat.
            user_id: Peer user QQ ID (used when ``group_id is None``).

        Returns:
            Latest matching ``messages.id``, or ``None`` if blank or not found.
        """
        norm_pid = _normalize_optional_id(platform_message_id)
        if norm_pid is None:
            return None

        if group_id is not None:
            gid = str(group_id)
            row = await self._db.fetchone(
                """
                SELECT MAX(id) AS msg_id
                FROM (
                    SELECT id
                    FROM messages
                    WHERE group_id = ? AND platform_message_id = ?
                    UNION ALL
                    SELECT m.id
                    FROM message_platform_ids mpi
                    JOIN messages m ON m.id = mpi.message_id
                    WHERE m.group_id = ? AND mpi.platform_message_id = ?
                )
                """,
                (gid, norm_pid, gid, norm_pid),
            )
        else:
            uid = str(user_id)
            row = await self._db.fetchone(
                """
                SELECT MAX(id) AS msg_id
                FROM (
                    SELECT id
                    FROM messages
                    WHERE group_id IS NULL AND user_id = ? AND platform_message_id = ?
                    UNION ALL
                    SELECT m.id
                    FROM message_platform_ids mpi
                    JOIN messages m ON m.id = mpi.message_id
                    WHERE m.group_id IS NULL
                      AND m.user_id = ?
                      AND mpi.platform_message_id = ?
                )
                """,
                (uid, norm_pid, uid, norm_pid),
            )

        if row is None or row["msg_id"] is None:
            return None
        return int(row["msg_id"])

    async def get_messages_in_range(
        self,
        *,
        group_id: str | None,
        user_id: str,
        start_id: int,
        end_id: int,
        include_dry_run: bool = False,
        include_recalled: bool = False,
    ) -> list[MessageRecord]:
        """Fetch messages within inclusive ``[start_id, end_id]`` ordered by ``id ASC``.

        Args:
            group_id: Group QQ ID for group chat, or ``None`` for private chat.
            user_id: Peer user QQ ID (used when ``group_id is None``).
            start_id: Inclusive lower bound on ``messages.id``.
            end_id: Inclusive upper bound on ``messages.id``.
            include_dry_run: Whether to include ``is_dry_run = 1`` rows.
            include_recalled: Whether to include ``recalled = 1`` rows.

        Returns:
            List of :class:`MessageRecord` objects ordered by ``id ASC``
            (empty when ``end_id < start_id``).
        """
        start = int(start_id)
        end = int(end_id)
        if end < start:
            return []

        dry_clause = "" if include_dry_run else " AND is_dry_run = 0"
        recalled_clause = "" if include_recalled else " AND recalled = 0"
        cols = await self._select_columns()
        if group_id is not None:
            rows = await self._db.fetchall(
                f"""
                SELECT {cols}
                FROM messages
                WHERE group_id = ? AND id >= ? AND id <= ?{dry_clause}{recalled_clause}
                ORDER BY id ASC
                """,
                (str(group_id), start, end),
            )
        else:
            rows = await self._db.fetchall(
                f"""
                SELECT {cols}
                FROM messages
                WHERE group_id IS NULL
                  AND user_id = ?
                  AND id >= ?
                  AND id <= ?{dry_clause}{recalled_clause}
                ORDER BY id ASC
                """,
                (str(user_id), start, end),
            )
        return [_row_to_record(row) for row in rows]

    async def count_assistant_turns_since_last_sticker(
        self,
        *,
        group_id: str | None,
        user_id: str = "",
        include_dry_run: bool = False,
        limit: int = 20,
    ) -> int | None:
        """Count non-recalled assistant turns since the last sent sticker.

        Scans up to ``limit`` most recent non-recalled ``role = 'assistant'``
        messages in descending ``id`` order and inspects ``media_json`` for any
        entry with ``kind == "sticker"``.

        Returns:
            ``0`` if the most recent assistant message sent a sticker, ``N`` if
            ``N`` text-only assistant turns have elapsed since the last sticker,
            or ``None`` if no sticker was sent within the last ``limit`` turns.
        """
        max_rows = int(limit)
        if max_rows <= 0:
            return None

        dry_clause = "" if include_dry_run else " AND is_dry_run = 0"
        if group_id is not None:
            gid = str(group_id).strip()
            if not gid:
                return None
            rows = await self._db.fetchall(
                f"""
                SELECT media_json
                FROM messages
                WHERE group_id = ?
                  AND role = 'assistant'
                  AND recalled = 0{dry_clause}
                ORDER BY id DESC
                LIMIT ?
                """,
                (gid, max_rows),
            )
        else:
            uid = str(user_id).strip()
            if not uid:
                return None
            rows = await self._db.fetchall(
                f"""
                SELECT media_json
                FROM messages
                WHERE group_id IS NULL
                  AND user_id = ?
                  AND role = 'assistant'
                  AND recalled = 0{dry_clause}
                ORDER BY id DESC
                LIMIT ?
                """,
                (uid, max_rows),
            )

        for idx, row in enumerate(rows):
            media_items = _parse_media_json(row["media_json"])
            if any(
                str(item.get("kind") or "").strip().lower() == "sticker"
                for item in media_items
            ):
                return idx
        return None

    async def get_group_messages(
        self,
        group_id: str,
        *,
        limit: int = 50,
        after_id: int | None = None,
        before_id: int | None = None,
        include_dry_run: bool = False,
        include_recalled: bool = False,
    ) -> list[MessageRecord]:
        """Fetch messages for a group in ascending ``id`` order.

        Args:
            group_id: Group QQ ID.
            limit: Maximum number of rows to return.
            after_id: When provided, returns the first ``limit`` rows with
                ``id > after_id`` (and ``id < before_id`` if set) chronologically.
            before_id: When ``after_id`` is ``None``, returns the latest ``limit``
                rows with ``id < before_id`` in chronological order.
            include_dry_run: Whether to include ``is_dry_run = 1`` rows.
            include_recalled: Whether to include ``recalled = 1`` rows.

        Returns:
            List of :class:`MessageRecord` objects ordered by ``id ASC``.

        Raises:
            ValueError: If ``limit`` is negative.
        """
        if limit < 0:
            raise ValueError("limit must be non-negative.")
        if limit == 0:
            return []

        dry_clause = "" if include_dry_run else " AND is_dry_run = 0"
        recalled_clause = "" if include_recalled else " AND recalled = 0"
        filter_clause = f"{dry_clause}{recalled_clause}"
        cols = await self._select_columns()
        if after_id is None and before_id is None:
            rows = await self._db.fetchall(
                f"""
                SELECT {cols}
                FROM messages
                WHERE group_id = ?{filter_clause}
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(group_id), limit),
            )
            rows.reverse()
        elif after_id is None:
            rows = await self._db.fetchall(
                f"""
                SELECT {cols}
                FROM messages
                WHERE group_id = ? AND id < ?{filter_clause}
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(group_id), int(before_id), limit),
            )
            rows.reverse()
        elif before_id is None:
            rows = await self._db.fetchall(
                f"""
                SELECT {cols}
                FROM messages
                WHERE group_id = ? AND id > ?{filter_clause}
                ORDER BY id ASC
                LIMIT ?
                """,
                (str(group_id), int(after_id), limit),
            )
        else:
            rows = await self._db.fetchall(
                f"""
                SELECT {cols}
                FROM messages
                WHERE group_id = ? AND id > ? AND id < ?{filter_clause}
                ORDER BY id ASC
                LIMIT ?
                """,
                (str(group_id), int(after_id), int(before_id), limit),
            )
        return [_row_to_record(row) for row in rows]

    async def get_group_message_by_seq(
        self,
        group_id: str,
        group_seq: int,
        *,
        include_dry_run: bool = False,
        include_recalled: bool = False,
    ) -> MessageRecord | None:
        """Read-only lookup of a single group message by ``(group_id, group_seq)``."""
        if int(group_seq) <= 0:
            return None
        dry_clause = "" if include_dry_run else " AND is_dry_run = 0"
        recalled_clause = "" if include_recalled else " AND recalled = 0"
        cols = await self._select_columns()
        row = await self._db.fetchone(
            f"""
            SELECT {cols}
            FROM messages
            WHERE group_id = ? AND group_seq = ?{dry_clause}{recalled_clause}
            ORDER BY id DESC
            LIMIT 1
            """,
            (str(group_id), int(group_seq)),
        )
        return _row_to_record(row) if row is not None else None

    async def get_group_assistant_messages_after(
        self,
        group_id: str,
        *,
        after_id: int,
        limit: int = 10,
        include_dry_run: bool = False,
        include_recalled: bool = False,
    ) -> list[MessageRecord]:
        """Fetch persisted group ``assistant`` replies with ``id > after_id``.

        Used to surface just-sent bot replies whose auto-increment ``id`` is
        higher than the current inbound batch's ``id`` (PK inversion).
        """
        if limit < 0:
            raise ValueError("limit must be non-negative.")
        if limit == 0:
            return []
        dry_clause = "" if include_dry_run else " AND is_dry_run = 0"
        recalled_clause = "" if include_recalled else " AND recalled = 0"
        filter_clause = f"{dry_clause}{recalled_clause}"
        cols = await self._select_columns()
        rows = await self._db.fetchall(
            f"""
            SELECT {cols}
            FROM messages
            WHERE group_id = ? AND id > ? AND role = 'assistant'{filter_clause}
            ORDER BY id DESC
            LIMIT ?
            """,
            (str(group_id), int(after_id), limit),
        )
        rows.reverse()
        return [_row_to_record(row) for row in rows]

    async def get_private_messages(
        self,
        user_id: str,
        *,
        limit: int = 50,
        after_id: int | None = None,
        include_dry_run: bool = False,
        include_recalled: bool = False,
    ) -> list[MessageRecord]:
        """Fetch private chat messages for a peer user in ascending ``id`` order.

        Args:
            user_id: Peer user's QQ ID.
            limit: Maximum number of rows to return.
            after_id: When ``None``, returns the latest ``limit`` rows in
                chronological order. When provided, returns the first ``limit``
                rows with ``id > after_id`` in chronological order.
            include_dry_run: Whether to include ``is_dry_run = 1`` rows.
            include_recalled: Whether to include ``recalled = 1`` rows.

        Returns:
            List of :class:`MessageRecord` objects ordered by ``id ASC``.

        Raises:
            ValueError: If ``limit`` is negative.
        """
        if limit < 0:
            raise ValueError("limit must be non-negative.")
        if limit == 0:
            return []

        dry_clause = "" if include_dry_run else " AND is_dry_run = 0"
        recalled_clause = "" if include_recalled else " AND recalled = 0"
        filter_clause = f"{dry_clause}{recalled_clause}"
        cols = await self._select_columns()
        if after_id is None:
            rows = await self._db.fetchall(
                f"""
                SELECT {cols}
                FROM messages
                WHERE group_id IS NULL AND user_id = ?{filter_clause}
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(user_id), limit),
            )
            rows.reverse()
        else:
            rows = await self._db.fetchall(
                f"""
                SELECT {cols}
                FROM messages
                WHERE group_id IS NULL AND user_id = ? AND id > ?{filter_clause}
                ORDER BY id ASC
                LIMIT ?
                """,
                (str(user_id), after_id, limit),
            )
        return [_row_to_record(row) for row in rows]

    async def _count_effective_after(
        self, sql: str, params: tuple[object, ...], after: int, min_chars: int
    ) -> tuple[int, int]:
        rows = await self._db.fetchall(sql, params)
        eff = sum(
            is_effective_profile_message(str(r["content"]), min_chars=min_chars)
            for r in rows
        )
        return eff, max((int(r["id"]) for r in rows), default=after)

    async def count_effective_group_messages_after(
        self, group_id: str, after_msg_id: int, *, min_chars: int = 5
    ) -> tuple[int, int]:
        after = max(0, int(after_msg_id))
        sql = (
            "SELECT id,content FROM messages "
            "WHERE group_id=? AND id>? AND role='user' AND recalled=0"
        )
        return await self._count_effective_after(
            sql, (str(group_id), after), after, min_chars
        )

    async def count_effective_private_messages_after(
        self, user_id: str, after_msg_id: int, *, min_chars: int = 5
    ) -> tuple[int, int]:
        after = max(0, int(after_msg_id))
        sql = (
            "SELECT id,content FROM messages "
            "WHERE group_id IS NULL AND user_id=? AND id>? "
            "AND role='user' AND recalled=0"
        )
        return await self._count_effective_after(
            sql, (str(user_id), after), after, min_chars
        )

    async def list_top_active_group_users(
        self, group_id: str, *, since_ts: int, limit: int = 10, min_chars: int = 5
    ) -> list[str]:
        if int(limit) <= 0:
            return []
        rows = await self._db.fetchall(
            "SELECT user_id, content, created_at FROM messages "
            "WHERE group_id = ? AND role = 'user' AND created_at >= ? "
            "AND recalled = 0 ORDER BY id ASC",
            (str(group_id), int(since_ts)),
        )
        counts: dict[str, int] = {}
        last_seen: dict[str, int] = {}
        for row in rows:
            uid = str(row["user_id"]).strip()
            if uid and is_effective_profile_message(
                str(row["content"]), min_chars=min_chars
            ):
                counts[uid] = counts.get(uid, 0) + 1
                last_seen[uid] = max(last_seen.get(uid, 0), int(row["created_at"]))
        return sorted(counts, key=lambda u: (-counts[u], -last_seen[u], u))[
            : int(limit)
        ]

    async def list_recently_active_groups(
        self, *, since_ts: int, include_dry_run: bool = False
    ) -> list[str]:
        """Return group IDs with both user and assistant messages since ``since_ts``."""
        dry_clause = "" if include_dry_run else " AND is_dry_run = 0"
        rows = await self._db.fetchall(
            f"""
            SELECT group_id
            FROM messages
            WHERE group_id IS NOT NULL AND created_at >= ?
              AND recalled = 0{dry_clause}
            GROUP BY group_id
            HAVING
                SUM(CASE WHEN role = 'user' THEN 1 ELSE 0 END) > 0
                AND SUM(CASE WHEN role = 'assistant' THEN 1 ELSE 0 END) > 0
            ORDER BY MAX(created_at) DESC
            """,
            (int(since_ts),),
        )
        return [str(row["group_id"]) for row in rows if row["group_id"] is not None]

    async def has_dual_recent_group_activity(
        self, group_id: str, *, since_ts: int, include_dry_run: bool = False
    ) -> bool:
        """Return whether ``group_id`` has user & assistant rows since ``since_ts``."""
        dry_clause = "" if include_dry_run else " AND is_dry_run = 0"
        row = await self._db.fetchone(
            f"""
            SELECT
                MAX(CASE WHEN role = 'user' THEN created_at END) AS last_user_at,
                MAX(CASE WHEN role = 'assistant' THEN created_at END) AS last_bot_at
            FROM messages
            WHERE group_id = ? AND created_at >= ? AND recalled = 0{dry_clause}
            """,
            (str(group_id), int(since_ts)),
        )
        return (
            row is not None
            and row["last_user_at"] is not None
            and row["last_bot_at"] is not None
        )

    async def list_chat_sessions(
        self,
        *,
        chat_type: str = "all",
        q: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Aggregate distinct group and private chat sessions by latest message."""
        cap = max(0, int(limit))
        if cap == 0:
            return []
        ct = chat_type.strip().lower()
        where_clause = ""
        if ct == "group":
            where_clause = "WHERE group_id IS NOT NULL"
        elif ct == "private":
            where_clause = "WHERE group_id IS NULL"

        media_expr = (
            "m.media_json AS last_media_json"
            if await self._has_media_json_column()
            else "'[]' AS last_media_json"
        )
        rows = await self._db.fetchall(
            f"""
            WITH grouped AS (
                SELECT
                    CASE WHEN group_id IS NOT NULL
                        THEN 'group:' || group_id ELSE 'private:' || user_id
                    END AS session_key,
                    CASE WHEN group_id IS NOT NULL
                        THEN 'group' ELSE 'private' END AS chat_type,
                    group_id,
                    CASE WHEN group_id IS NULL THEN user_id END AS peer_user_id,
                    MAX(id) AS last_message_id, COUNT(*) AS message_count
                FROM messages {where_clause} GROUP BY session_key
            )
            SELECT g.session_key, g.chat_type, g.group_id, g.peer_user_id,
                   g.last_message_id, g.message_count,
                   m.sender_name AS last_sender_name, m.content AS last_content,
                   {media_expr},
                   m.created_at AS last_created_at
            FROM grouped g JOIN messages m ON m.id = g.last_message_id
            ORDER BY g.last_message_id DESC
            """
        )
        needle = q.strip().lower()
        sessions: list[dict[str, Any]] = []
        for row in rows:
            last_content = str(row["last_content"] or "")
            if not last_content.strip():
                last_media = _parse_media_json(row["last_media_json"])
                if last_media:
                    if any(_is_sticker_media_item(m) for m in last_media):
                        last_content = "[表情包]"
                    else:
                        last_content = "[图片]"
            item: dict[str, Any] = {
                "session_key": str(row["session_key"]),
                "chat_type": str(row["chat_type"]),
                "group_id": str(row["group_id"])
                if row["group_id"] is not None
                else None,
                "user_id": str(row["peer_user_id"])
                if row["peer_user_id"] is not None
                else None,
                "last_message_id": int(row["last_message_id"]),
                "last_sender_name": str(row["last_sender_name"]),
                "last_content": last_content,
                "last_created_at": int(row["last_created_at"]),
                "message_count": int(row["message_count"]),
            }
            if (
                needle
                and needle
                not in " ".join(
                    str(item.get(k) or "")
                    for k in (
                        "session_key",
                        "group_id",
                        "user_id",
                        "last_sender_name",
                        "last_content",
                    )
                ).lower()
            ):
                continue
            sessions.append(item)
            if len(sessions) >= cap:
                break
        return sessions

    async def get_chat_messages_page(
        self,
        *,
        group_id: str | None,
        user_id: str | None,
        before_id: int | None = None,
        limit: int = 50,
        q: str = "",
    ) -> dict[str, Any]:
        """Return a reverse-paginated page of messages in ascending ``id`` order."""
        cap = max(1, min(100, int(limit)))
        clauses: list[str] = []
        params: list[Any] = []
        if group_id is not None:
            clauses.append("group_id = ?")
            params.append(str(group_id))
        else:
            clauses.append("group_id IS NULL AND user_id = ?")
            params.append(str(user_id or ""))
        if before_id is not None:
            clauses.append("id < ?")
            params.append(int(before_id))
        has_uuid = await self._has_msg_uuid_column()
        cols = await self._select_columns()
        needle = q.strip()
        if needle:
            escaped = (
                needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            like = f"%{escaped}%"
            if has_uuid:
                clauses.append(
                    "(content LIKE ? ESCAPE '\\' OR sender_name LIKE ? ESCAPE '\\' "
                    "OR msg_uuid LIKE ? ESCAPE '\\')"
                )
                params.extend([like, like, like])
            else:
                clauses.append(
                    "(content LIKE ? ESCAPE '\\' OR sender_name LIKE ? ESCAPE '\\')"
                )
                params.extend([like, like])

        where_sql = " AND ".join(clauses)
        rows = await self._db.fetchall(
            f"""
            SELECT {cols}
            FROM messages
            WHERE {where_sql}
            ORDER BY id DESC
            LIMIT ?
            """,
            (*params, cap + 1),
        )
        has_more = len(rows) > cap
        page_rows = rows[:cap]
        page_rows.reverse()
        messages = [
            {
                "id": int(r["id"]),
                "msg_uuid": str(r["msg_uuid"] or "") if has_uuid else "",
                "group_id": str(r["group_id"]) if r["group_id"] is not None else None,
                "user_id": str(r["user_id"]),
                "sender_name": str(r["sender_name"]),
                "role": str(r["role"]),
                "content": str(r["content"]),
                "created_at": int(r["created_at"]),
                "platform_message_id": r["platform_message_id"],
                "reply_to_message_id": r["reply_to_message_id"],
                "media": _parse_media_json(r["media_json"]),
                "group_seq": (
                    int(r["group_seq"]) if r["group_seq"] is not None else None
                ),
                "topic_id": (int(r["topic_id"]) if r["topic_id"] is not None else None),
                "is_dry_run": bool(r["is_dry_run"]),
                "recalled": bool(r["recalled"]),
            }
            for r in page_rows
        ]
        return {
            "messages": messages,
            "has_more": has_more,
            "oldest_id": messages[0]["id"] if messages else None,
            "newest_id": messages[-1]["id"] if messages else None,
        }

    async def get_chat_messages_after(
        self,
        session_key: str,
        after_id: int,
        *,
        limit: int = 100,
        q: str = "",
    ) -> list[MessageRecord]:
        """Return messages after ``after_id`` for ``session_key`` in ``id ASC``."""
        sk = session_key.strip()
        if sk.startswith("group:"):
            target_id = sk[len("group:") :].strip()
            if not target_id:
                return []
            clauses = ["group_id = ?", "id > ?"]
            params: list[Any] = [target_id, int(after_id)]
        elif sk.startswith("private:"):
            target_id = sk[len("private:") :].strip()
            if not target_id:
                return []
            clauses = ["group_id IS NULL", "user_id = ?", "id > ?"]
            params = [target_id, int(after_id)]
        else:
            return []

        cap = max(1, min(100, int(limit)))
        has_uuid = await self._has_msg_uuid_column()
        cols = await self._select_columns()
        needle = q.strip()
        if needle:
            escaped = (
                needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            like = f"%{escaped}%"
            if has_uuid:
                clauses.append(
                    "(content LIKE ? ESCAPE '\\' OR sender_name LIKE ? ESCAPE '\\' "
                    "OR msg_uuid LIKE ? ESCAPE '\\')"
                )
                params.extend([like, like, like])
            else:
                clauses.append(
                    "(content LIKE ? ESCAPE '\\' OR sender_name LIKE ? ESCAPE '\\')"
                )
                params.extend([like, like])

        where_sql = " AND ".join(clauses)
        rows = await self._db.fetchall(
            f"""
            SELECT {cols}
            FROM messages
            WHERE {where_sql}
            ORDER BY id ASC
            LIMIT ?
            """,
            (*params, cap),
        )
        return [_row_to_record(r) for r in rows]

    async def get_recent_assistant_timestamps_by_group(
        self,
        since_ts: int,
        *,
        include_dry_run: bool = False,
    ) -> dict[str, list[float]]:
        """Return recent group assistant reply timestamps grouped by ``group_id``."""
        dry_clause = "" if include_dry_run else " AND is_dry_run = 0"
        rows = await self._db.fetchall(
            f"""
            SELECT group_id, created_at
            FROM messages
            WHERE group_id IS NOT NULL
              AND role = 'assistant'
              AND created_at >= ?
              AND recalled = 0{dry_clause}
            ORDER BY created_at ASC
            """,
            (int(since_ts),),
        )
        grouped: dict[str, list[float]] = {}
        for row in rows:
            gid = str(row["group_id"])
            grouped.setdefault(gid, []).append(float(row["created_at"]))
        return grouped

    async def get_recent_proactive_timestamps_by_group(
        self,
        since_ts: int,
        *,
        include_dry_run: bool = False,
    ) -> dict[str, list[float]]:
        """Return recent proactive group initiation timestamps grouped by ``group_id``.

        Joins ``trace_payloads`` (when present) to exclude non-proactive replies
        (``director_mentioned``, ``bedtime_goodnight``, ``poke*``, ``mentioned`` /
        ``continuation`` ``reply_kind``, and ``POKE_OUTBOUND_ACTION_TEXT``).
        Safely degrades on read-only/legacy databases without ``trace_payloads``
        or when a message has no matching trace row.
        """
        dry_clause = "" if include_dry_run else " AND m.is_dry_run = 0"
        from spectra.poke import POKE_OUTBOUND_ACTION_TEXT

        has_trace_table = (
            await self._db.fetchone(
                "SELECT 1 FROM sqlite_master "
                "WHERE type = 'table' AND name = 'trace_payloads'"
            )
            is not None
        )
        if not has_trace_table:
            rows = await self._db.fetchall(
                f"""
                SELECT m.id, m.group_id, m.created_at, m.content
                FROM messages m
                WHERE m.group_id IS NOT NULL
                  AND m.role = 'assistant'
                  AND m.created_at >= ?
                  AND m.recalled = 0{dry_clause}
                ORDER BY m.created_at ASC, m.id ASC
                """,
                (int(since_ts),),
            )
            grouped: dict[str, list[float]] = {}
            for row in rows:
                if str(row["content"] or "").strip() == POKE_OUTBOUND_ACTION_TEXT:
                    continue
                gid = str(row["group_id"])
                grouped.setdefault(gid, []).append(float(row["created_at"]))
            return grouped

        rows = await self._db.fetchall(
            f"""
            SELECT m.id, m.group_id, m.created_at, m.content,
                   tp.reason AS trace_reason,
                   tp.summary_json AS trace_summary_json,
                   tp.payload_zlib AS trace_payload_zlib
            FROM messages m
            LEFT JOIN trace_payloads tp ON tp.reply_db_id = m.id
            WHERE m.group_id IS NOT NULL
              AND m.role = 'assistant'
              AND m.created_at >= ?
              AND m.recalled = 0{dry_clause}
            ORDER BY m.created_at ASC, m.id ASC
            """,
            (int(since_ts),),
        )
        grouped = {}
        seen_msg_ids: set[int] = set()
        for row in rows:
            mid = int(row["id"])
            if mid in seen_msg_ids:
                continue
            seen_msg_ids.add(mid)
            if str(row["content"] or "").strip() == POKE_OUTBOUND_ACTION_TEXT:
                continue
            raw_reason = row["trace_reason"]
            if raw_reason is not None:
                reason = str(raw_reason).strip()
                if reason in ("director_mentioned", "bedtime_goodnight") or (
                    reason.startswith("poke")
                ):
                    continue
                summary_raw = row["trace_summary_json"]
                if isinstance(summary_raw, str) and summary_raw:
                    try:
                        summary = json.loads(summary_raw)
                    except Exception:
                        summary = None
                    if (
                        isinstance(summary, Mapping)
                        and summary.get("batch_mentioned") is True
                    ):
                        continue
                payload_blob = row["trace_payload_zlib"]
                if isinstance(payload_blob, (bytes, bytearray)) and payload_blob:
                    try:
                        payload = json.loads(zlib.decompress(payload_blob).decode())
                    except Exception:
                        payload = None
                    if isinstance(payload, Mapping):
                        gate_part = payload.get("gate")
                        dir_part = payload.get("director")
                        rk = (
                            gate_part.get("reply_kind")
                            if isinstance(gate_part, Mapping)
                            else None
                        ) or (
                            dir_part.get("reply_kind")
                            if isinstance(dir_part, Mapping)
                            else None
                        )
                        if rk in ("mentioned", "continuation"):
                            continue
            gid = str(row["group_id"])
            grouped.setdefault(gid, []).append(float(row["created_at"]))
        return grouped

    async def get_group_user_behavior_stats(
        self,
        group_id: str,
        user_ids: Sequence[str],
        *,
        lookback_days: int = 7,
        now: int | None = None,
        tz: ZoneInfo | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Compute objective L1 behavior features for group speakers in one SQL scan."""
        gid = str(group_id or "").strip()
        if not gid:
            return {}
        target_ids: list[str] = []
        target_set: set[str] = set()
        for raw in user_ids:
            uid = str(raw or "").strip()
            if uid and uid not in target_set:
                target_set.add(uid)
                target_ids.append(uid)
        if not target_ids:
            return {}

        now_ts = int(time.time()) if now is None else int(now)
        since_ts = now_ts - max(1, int(lookback_days)) * 86400
        rows = await self._db.fetchall(
            """
            SELECT id, user_id, role, content, created_at
            FROM messages
            WHERE group_id = ?
              AND is_dry_run = 0
              AND recalled = 0
              AND created_at >= ?
            ORDER BY created_at ASC, id ASC
            """,
            (gid, since_ts),
        )
        if not rows:
            return {}

        msg_counts: dict[str, int] = dict.fromkeys(target_ids, 0)
        at_triggers: dict[str, int] = dict.fromkeys(target_ids, 0)
        fast_at_replies: dict[str, int] = dict.fromkeys(target_ids, 0)
        pending_at_ts: dict[str, list[int]] = {u: [] for u in target_ids}
        tail_counters: dict[str, Counter[str]] = {u: Counter() for u in target_ids}
        valid_tail_counts: dict[str, int] = dict.fromkeys(target_ids, 0)
        active_hours: dict[str, set[int]] = {u: set() for u in target_ids}
        late_night_counts: dict[str, int] = dict.fromkeys(target_ids, 0)
        slash_cmd_replies: dict[str, int] = dict.fromkeys(target_ids, 0)

        last_cmd_ts: int | None = None
        last_cmd_uid: str = ""
        cmd_replied_users: set[str] = set()

        for row in rows:
            role = str(row["role"])
            uid = str(row["user_id"] or "").strip()
            content = str(row["content"] or "")
            body_no_reply = _strip_leading_reply_prefix(content)
            ts = int(row["created_at"])

            if role == "user" and uid in target_set:
                msg_counts[uid] += 1
                dt = (
                    datetime.fromtimestamp(ts, tz=tz)
                    if tz is not None
                    else datetime.fromtimestamp(ts)
                )
                active_hours[uid].add(dt.hour)
                if 1 <= dt.hour <= 5:
                    late_night_counts[uid] += 1

                # Match pending @-mentions targeting this user within <= 15s.
                pend = pending_at_ts[uid]
                if pend:
                    matched = sum(
                        1
                        for trig_ts in pend
                        if 0 <= (ts - trig_ts) <= _FAST_REPLY_WINDOW_SEC
                    )
                    if matched:
                        fast_at_replies[uid] += matched
                    pend.clear()

                # Match fast reply after a / or # command by someone else.
                if (
                    last_cmd_ts is not None
                    and uid != last_cmd_uid
                    and uid not in cmd_replied_users
                    and 0 <= (ts - last_cmd_ts) <= _FAST_REPLY_WINDOW_SEC
                ):
                    slash_cmd_replies[uid] += 1
                    cmd_replied_users.add(uid)

                # Extract last substantive character after stripping reply/tags/punct.
                stripped_tags = _BRACKET_TAG_RE.sub("", body_no_reply)
                cleaned_tail = stripped_tags.strip(_TAIL_PUNCT_STRIP_CHARS)
                if cleaned_tail:
                    valid_tail_counts[uid] += 1
                    tail_counters[uid][cleaned_tail[-1]] += 1

            # Record @-mentions targeting any monitored user from another speaker.
            if body_no_reply:
                mentioned_in_msg: set[str] = set()
                for m in _AT_MENTION_QQ_RE.finditer(body_no_reply):
                    mentioned_uid = m.group(2) or m.group(3)
                    if (
                        mentioned_uid
                        and mentioned_uid in target_set
                        and mentioned_uid != uid
                    ):
                        mentioned_in_msg.add(mentioned_uid)
                for mentioned_uid in mentioned_in_msg:
                    at_triggers[mentioned_uid] += 1
                    pending_at_ts[mentioned_uid].append(ts)

                # Track latest / or # command trigger message.
                if role == "user":
                    cmd_body = _BRACKET_TAG_RE.sub("", body_no_reply).strip()
                    if cmd_body.startswith(("/", "#")) and len(cmd_body) >= 2:
                        last_cmd_ts = ts
                        last_cmd_uid = uid
                        cmd_replied_users.clear()

        result: dict[str, dict[str, Any]] = {}
        for uid in target_ids:
            count = msg_counts[uid]
            if count < 3:
                continue
            trig = at_triggers[uid]
            fast_rate = round(fast_at_replies[uid] / trig, 3) if trig > 0 else 0.0
            stat: dict[str, Any] = {
                "msg_count": count,
                "at_trigger_count": trig,
                "fast_at_reply_rate": fast_rate,
                "active_hours_span": len(active_hours[uid]),
                "late_night_msgs": late_night_counts[uid],
                "slash_cmd_reply_count": slash_cmd_replies[uid],
            }
            valid_n = valid_tail_counts[uid]
            if valid_n >= 5 and tail_counters[uid]:
                top_char, top_cnt = tail_counters[uid].most_common(1)[0]
                ratio = round(top_cnt / valid_n, 3)
                if ratio >= 0.4:
                    stat["top_tail_char"] = top_char
                    stat["top_tail_ratio"] = ratio
            result[uid] = stat
        return result

    async def cleanup_expired_messages(
        self,
        before_created_at: int,
        *,
        max_deletable_id: int | None = None,
    ) -> int:
        """Delete expired messages older than ``before_created_at``.

        Args:
            before_created_at: Exclusive Unix timestamp cutoff in seconds.
            max_deletable_id: Optional exclusive upper bound on ``id`` to
                protect messages not yet compacted or extracted.

        Returns:
            Number of deleted rows.
        """
        if max_deletable_id is None:
            result = await self._db.execute(
                "DELETE FROM messages WHERE created_at < ?",
                (int(before_created_at),),
            )
        else:
            result = await self._db.execute(
                "DELETE FROM messages WHERE created_at < ? AND id < ?",
                (int(before_created_at), int(max_deletable_id)),
            )
        return result.rowcount
