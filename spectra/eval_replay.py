"""Offline dataset exporter and deterministic DES replay engine for Spectra-bot.

Provides:
- Safe eval identifier and directory resolution helpers (reused by WebUI).
- ``export_dataset``: read-only snapshot of historical group messages, quoted
  anchors, member metadata, and strictly pre-window baselines into an immutable
  ``datasets/<dataset_id>/dataset.db`` + ``manifest.json`` bundle.
- ``run_replay``: deterministic Discrete-Event Simulation (DES) offline replay
  engine faithfully reproducing Spectra-bot's 3-layer group batching, virtual
  time progression, zero future peeking, shadow unanswered backoff, virtual
  nightly resets/synthesis/diaries, and automated KPI scorecards (``meta.json``).
- ``list_datasets`` / ``list_runs`` / ``inspect_run`` helpers and CLI entry
  point (``python -m spectra.eval_replay <subcommand>``).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import statistics
import sys
import time
import uuid
import zlib
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from spectra.bot import (
    _AT_BOT_TOKEN_RE,
    _AT_USER_MENTION_RE,
    SpectraBot,
    _strip_leading_reply_prefix,
)
from spectra.config import AppConfig, load_config, parse_hhmm
from spectra.db import Database
from spectra.director_batch import DirectorLane, advance_director_deadline
from spectra.messages import MessageStore
from spectra.napcat import (
    InboundMessage,
    OutboundSticker,
    SendResult,
    sanitize_outbound_reply_text,
)
from spectra.vision import find_cached_media_file, resolve_media_cache_dir

logger = logging.getLogger(__name__)

EVAL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_STICKER_TAG_RE = re.compile(
    r"\[(?:表情包|动画表情|图片|梗图|表情)(?:\s*[:：][^\]]*)?\]"
)

_DEFAULT_EVAL_DIR = Path("data/eval")
_DIRECTOR_WAIT_TIMEOUT_SEC = 15.0
_DATASET_SCHEMA_VERSION = 1

_DATASET_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS dataset_events (
    orig_msg_id INTEGER PRIMARY KEY,
    group_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    sender_name TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    platform_message_id TEXT,
    reply_to_message_id TEXT,
    media_json TEXT NOT NULL DEFAULT '[]',
    is_mentioned_bot INTEGER NOT NULL DEFAULT 0,
    starts_with_at_other INTEGER NOT NULL DEFAULT 0,
    is_pure_sticker INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_dataset_events_order
    ON dataset_events (created_at ASC, orig_msg_id ASC);
CREATE INDEX IF NOT EXISTS idx_dataset_events_group_order
    ON dataset_events (group_id, created_at ASC, orig_msg_id ASC);

CREATE TABLE IF NOT EXISTS dataset_quoted_anchors (
    orig_msg_id INTEGER PRIMARY KEY,
    group_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    sender_name TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    platform_message_id TEXT,
    reply_to_message_id TEXT,
    media_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_dataset_quoted_anchors_platform
    ON dataset_quoted_anchors (platform_message_id);

CREATE TABLE IF NOT EXISTS dataset_groups (
    group_id TEXT PRIMARY KEY,
    group_name TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS dataset_members (
    group_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    sender_name TEXT NOT NULL,
    is_robot INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (group_id, user_id)
);
"""

# Baseline tables exported strictly before start_ts.
# Each entry: (source_table, baseline_table, time_column, group_column_or_none)
_BASELINE_TABLE_SPECS: tuple[tuple[str, str, str | None, str | None], ...] = (
    ("user_profiles", "baseline_user_profiles", "updated_at", None),
    ("group_profiles", "baseline_group_profiles", "updated_at", "group_id"),
    ("memory_items", "baseline_memory_items", "created_at", "source_group_id"),
    ("kb_entity", "baseline_kb_entity", "updated_at", None),
    ("kb_alias", "baseline_kb_alias", None, None),
    ("kb_evidence", "baseline_kb_evidence", "created_at", "group_id"),
    ("daily_diaries", "baseline_daily_diaries", "created_at", None),
    ("image_cache", "baseline_image_cache", "updated_at", None),
    ("stickers", "baseline_stickers", "created_at", None),
)


# ---------------------------------------------------------------------------
# Path & ID security helpers (shared with WebUI)
# ---------------------------------------------------------------------------


def validate_eval_id(raw: str) -> str:
    """Validate an eval dataset/run identifier against ``^[A-Za-z0-9_-]{1,64}$``."""
    if not isinstance(raw, str) or not EVAL_ID_RE.fullmatch(raw):
        raise ValueError(
            f"Invalid eval ID {raw!r}: must match ^[A-Za-z0-9_-]{{1,64}}$."
        )
    return raw


def resolve_eval_subdir(
    base_dir: Path,
    kind: Literal["datasets", "runs"],
    item_id: str,
) -> Path:
    """Safely resolve ``<base_dir>/<kind>/<item_id>`` preventing path traversal."""
    if kind not in ("datasets", "runs"):
        raise ValueError(f"Invalid eval subdir kind: {kind!r}")
    safe_id = validate_eval_id(item_id)
    root = (Path(base_dir).resolve() / kind).resolve()
    target = (root / safe_id).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError(f"Path traversal detected for eval {kind}/{item_id!r}.")
    return target


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON to ``path`` via temporary sibling + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def parse_timestamp_arg(
    raw: str | int | float,
    *,
    tz: ZoneInfo | None = None,
) -> int:
    """Parse an epoch timestamp or ISO-8601 datetime string into Unix seconds."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return int(raw)
    text = str(raw).strip()
    if not text:
        raise ValueError("Empty timestamp value.")
    try:
        return int(float(text))
    except ValueError:
        pass
    iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz or UTC)
    return int(dt.timestamp())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Virtual clock
# ---------------------------------------------------------------------------


class VirtualClock:
    """Monotonic virtual clock with optional per-task ``ContextVar`` scoping."""

    def __init__(self, initial_ts: float = 0.0) -> None:
        self._now = float(initial_ts)
        self._ctx_ts: ContextVar[float | None] = ContextVar(
            f"spectra_eval_vclock_{id(self)}", default=None
        )

    def wall_now(self) -> float:
        """Return current virtual Unix epoch timestamp in seconds."""
        scoped = self._ctx_ts.get()
        return self._now if scoped is None else scoped

    def mono_now(self) -> float:
        """Return current virtual monotonic timestamp in seconds."""
        return self.wall_now()

    def advance_to(self, ts: float) -> float:
        """Monotonically advance the global virtual clock to at least ``ts``."""
        target = float(ts)
        if target > self._now:
            self._now = target
        return self._now

    def set_time(self, ts: float) -> float:
        """Explicitly set the base virtual clock (used during initialization)."""
        self._now = float(ts)
        return self._now

    @contextlib.contextmanager
    def scoped(self, ts: float) -> Iterator[None]:
        """Temporarily bind ``wall_now()`` / ``mono_now()`` for the current task."""
        tok = self._ctx_ts.set(float(ts))
        try:
            yield
        finally:
            self._ctx_ts.reset(tok)


# ---------------------------------------------------------------------------
# Dataset models & exporter
# ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class DatasetEvent:
    """Single immutable user group message from ``dataset_events``."""

    orig_msg_id: int
    group_id: str
    user_id: str
    sender_name: str
    content: str
    created_at: int
    platform_message_id: str | None
    reply_to_message_id: str | None
    media_json: str
    is_mentioned_bot: bool
    starts_with_at_other: bool
    is_pure_sticker: bool


def _derive_event_flags(
    *,
    content: str,
    reply_to_message_id: str | None,
    media_json: str,
    bot_user_ids: frozenset[str],
    assistant_platform_ids: frozenset[str],
    bot_names: frozenset[str] = frozenset(),
) -> tuple[bool, bool, bool]:
    """Derive ``(is_mentioned_bot, starts_with_at_other, is_pure_sticker)``."""
    body = _strip_leading_reply_prefix(content)

    # 1. is_mentioned_bot (@Bot, @{bot_name}, @name(bot_qq), or reply to assistant)
    is_mentioned_bot = False
    if reply_to_message_id and reply_to_message_id in assistant_platform_ids:
        is_mentioned_bot = True
    if not is_mentioned_bot and _AT_BOT_TOKEN_RE.search(body):
        is_mentioned_bot = True
    if not is_mentioned_bot and bot_names:
        # Strip non-bot @name(qq) mentions first so a peer sharing bot_name
        # (e.g. @Spectra(22222)) or a CJK prefix (@小雪球(33333)) never matches.
        body_without_at_other = _AT_USER_MENTION_RE.sub(
            lambda m: m.group(0) if m.group(2).strip() in bot_user_ids else " ",
            body,
        )
        for bname in bot_names:
            cleaned_name = str(bname or "").strip()
            if not cleaned_name:
                continue
            escaped = re.escape(cleaned_name)
            if re.search(
                rf"(?<![A-Za-z0-9_])@{escaped}(?=$|[\s,，.。!！?？:：;；、\)\]】])",
                body_without_at_other,
                re.IGNORECASE,
            ):
                is_mentioned_bot = True
                break
    if not is_mentioned_bot and bot_user_ids:
        for match in _AT_USER_MENTION_RE.finditer(body):
            if match.group(2) in bot_user_ids:
                is_mentioned_bot = True
                break

    # 2. starts_with_at_other (supports spaces/parens in nickname via bot regex)
    starts_with_at_other = False
    lead_match = _AT_USER_MENTION_RE.match(body)
    if lead_match is not None:
        lead_qq = lead_match.group(2).strip()
        if lead_qq not in bot_user_ids and lead_qq.lower() != "all":
            starts_with_at_other = True

    # 3. is_pure_sticker
    is_pure_sticker = False
    try:
        media_items = json.loads(media_json) if media_json else []
    except ValueError:
        media_items = []
    if isinstance(media_items, list) and media_items:
        all_stickers = all(
            isinstance(item, Mapping)
            and (
                str(item.get("kind") or "").lower() == "sticker"
                or str(item.get("category") or "").lower() == "sticker"
            )
            for item in media_items
        )
        if all_stickers:
            stripped = _STICKER_TAG_RE.sub("", body).strip()
            if not stripped:
                is_pure_sticker = True

    return is_mentioned_bot, starts_with_at_other, is_pure_sticker


def _sqlite_table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _sqlite_table_columns(conn: sqlite3.Connection, table_name: str) -> list[str]:
    rows = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    return [str(r[1]) for r in rows]


def _copy_baseline_table(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    *,
    src_table: str,
    dst_table: str,
    time_col: str | None,
    group_col: str | None,
    start_ts: int,
    group_filter: tuple[str, ...],
) -> int:
    """Copy a baseline table from ``src`` to ``dst`` strictly before ``start_ts``."""
    if not _sqlite_table_exists(src, src_table):
        return 0
    cols = _sqlite_table_columns(src, src_table)
    if not cols:
        return 0

    col_defs = ", ".join(f'"{c}"' for c in cols)
    dst.execute(f'CREATE TABLE IF NOT EXISTS "{dst_table}" ({col_defs})')

    clauses: list[str] = []
    params: list[Any] = []
    if time_col and time_col in cols:
        clauses.append(f'"{time_col}" < ?')
        params.append(int(start_ts))
    if src_table == "memory_items" and "updated_at" in cols:
        clauses.append('"updated_at" < ?')
        params.append(int(start_ts))
    if group_col and group_col in cols and group_filter:
        ph = ",".join("?" for _ in group_filter)
        clauses.append(f'("{group_col}" IS NULL OR "{group_col}" IN ({ph}))')
        params.extend(group_filter)

    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = src.execute(
        f'SELECT {col_defs} FROM "{src_table}"{where_sql}',
        params,
    ).fetchall()

    if not rows:
        return 0

    # Special case: kb_alias must only reference exported baseline_kb_entity rows.
    if src_table == "kb_alias" and "entity_id" in cols:
        if not _sqlite_table_exists(dst, "baseline_kb_entity"):
            return 0
        valid_ids = {
            int(r[0])
            for r in dst.execute('SELECT "id" FROM "baseline_kb_entity"').fetchall()
        }
        eid_idx = cols.index("entity_id")
        rows = [r for r in rows if int(r[eid_idx]) in valid_ids]
        if not rows:
            return 0

    # Prevent future sticker usage leakage in baseline_stickers.
    if src_table == "stickers" and "last_used_at" in cols:
        lu_idx = cols.index("last_used_at")
        uc_idx = cols.index("use_count") if "use_count" in cols else -1
        sanitized: list[tuple[Any, ...]] = []
        for r in rows:
            vals = list(r)
            if vals[lu_idx] is not None and int(vals[lu_idx]) >= start_ts:
                vals[lu_idx] = 0
                if uc_idx >= 0:
                    vals[uc_idx] = 0
            sanitized.append(tuple(vals))
        rows = sanitized

    placeholders = ",".join("?" for _ in cols)
    dst.executemany(
        f'INSERT INTO "{dst_table}" ({col_defs}) VALUES ({placeholders})',
        rows,
    )
    return len(rows)


def export_dataset(
    *,
    source_db: Path,
    dataset_id: str,
    eval_dir: Path = _DEFAULT_EVAL_DIR,
    start_ts: int | None = None,
    end_ts: int | None = None,
    groups: Sequence[str] | None = None,
    media_cache_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export an immutable evaluation dataset bundle from ``source_db`` (read-only).

    Creates ``<eval_dir>/datasets/<dataset_id>/dataset.db`` and atomically writes
    ``manifest.json`` with SHA-256 digest and event statistics.
    """
    safe_id = validate_eval_id(dataset_id)
    src_path = Path(source_db).resolve()
    if not src_path.exists() or not src_path.is_file():
        raise FileNotFoundError(f"Source database not found: {src_path}")

    dataset_dir = resolve_eval_subdir(eval_dir, "datasets", safe_id)
    dataset_db_path = dataset_dir / "dataset.db"
    manifest_path = dataset_dir / "manifest.json"
    if dataset_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Dataset {safe_id!r} already exists at {dataset_dir}; "
            "pass overwrite=True or use a new --dataset-id."
        )

    group_filter = tuple(
        dict.fromkeys(str(g).strip() for g in (groups or ()) if str(g).strip())
    )

    # Strictly open source DB in read-only mode.
    src_uri = f"file:{src_path}?mode=ro"
    src_conn = sqlite3.connect(src_uri, uri=True)
    src_conn.row_factory = sqlite3.Row
    try:
        if end_ts is None:
            row = src_conn.execute(
                "SELECT MAX(created_at) AS max_ts FROM messages "
                "WHERE group_id IS NOT NULL AND recalled = 0 AND is_dry_run = 0"
            ).fetchone()
            resolved_end = (
                int(row["max_ts"])
                if row is not None and row["max_ts"] is not None
                else int(time.time())
            )
        else:
            resolved_end = int(end_ts)

        resolved_start = (
            int(start_ts) if start_ts is not None else resolved_end - 7 * 86400
        )
        if resolved_start > resolved_end:
            raise ValueError(
                f"start_ts ({resolved_start}) must be <= end_ts ({resolved_end})."
            )

        # Collect bot user IDs, names, and assistant platform message IDs.
        bot_uid_rows = src_conn.execute(
            "SELECT DISTINCT user_id, sender_name FROM messages "
            "WHERE role = 'assistant' AND group_id IS NOT NULL"
        ).fetchall()
        bot_user_ids = frozenset(
            str(r["user_id"]).strip() for r in bot_uid_rows if r["user_id"]
        )
        bot_names = frozenset(
            str(r["sender_name"]).strip()
            for r in bot_uid_rows
            if r["sender_name"] and str(r["sender_name"]).strip()
        )

        asst_pid_rows = src_conn.execute(
            "SELECT DISTINCT platform_message_id FROM messages "
            "WHERE role = 'assistant' AND platform_message_id IS NOT NULL"
        ).fetchall()
        assistant_pids = {
            str(r["platform_message_id"]).strip()
            for r in asst_pid_rows
            if r["platform_message_id"]
        }
        if _sqlite_table_exists(src_conn, "message_platform_ids"):
            extra_pids = src_conn.execute(
                """
                SELECT DISTINCT mp.platform_message_id
                FROM message_platform_ids mp
                JOIN messages m ON m.id = mp.message_id
                WHERE m.role = 'assistant'
                """
            ).fetchall()
            for r in extra_pids:
                if r["platform_message_id"]:
                    assistant_pids.add(str(r["platform_message_id"]).strip())
        assistant_pid_set = frozenset(assistant_pids)

        # Fetch window events strictly ordered by (created_at, id).
        ev_clauses = [
            "group_id IS NOT NULL",
            "role = 'user'",
            "recalled = 0",
            "is_dry_run = 0",
            "created_at >= ?",
            "created_at <= ?",
        ]
        ev_params: list[Any] = [resolved_start, resolved_end]
        if group_filter:
            ph = ",".join("?" for _ in group_filter)
            ev_clauses.append(f"group_id IN ({ph})")
            ev_params.extend(group_filter)

        msg_cols = set(_sqlite_table_columns(src_conn, "messages"))
        media_expr = "media_json" if "media_json" in msg_cols else "'[]' AS media_json"
        event_rows = src_conn.execute(
            f"""
            SELECT id, group_id, user_id, sender_name, content, created_at,
                   platform_message_id, reply_to_message_id, {media_expr}
            FROM messages
            WHERE {" AND ".join(ev_clauses)}
            ORDER BY created_at ASC, id ASC
            """,
            ev_params,
        ).fetchall()

        # Prepare destination directory and database.
        if dataset_dir.exists() and overwrite:
            shutil.rmtree(dataset_dir)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        dst_conn = sqlite3.connect(str(dataset_db_path))
        try:
            dst_conn.executescript(_DATASET_SCHEMA_SQL)

            group_counts: Counter[str] = Counter()
            member_names: dict[tuple[str, str], str] = {}
            reply_targets: set[str] = set()
            referenced_shas: set[str] = set()
            media_events = 0
            reply_events = 0

            insert_events: list[tuple[Any, ...]] = []
            for row in event_rows:
                gid = str(row["group_id"])
                uid = str(row["user_id"])
                sname = str(row["sender_name"] or uid)
                content = str(row["content"] or "")
                media_json = str(row["media_json"] or "[]")
                reply_to = (
                    str(row["reply_to_message_id"]).strip()
                    if row["reply_to_message_id"]
                    else None
                )
                pid = (
                    str(row["platform_message_id"]).strip()
                    if row["platform_message_id"]
                    else None
                )

                is_m, starts_at_other, pure_stk = _derive_event_flags(
                    content=content,
                    reply_to_message_id=reply_to,
                    media_json=media_json,
                    bot_user_ids=bot_user_ids,
                    assistant_platform_ids=assistant_pid_set,
                    bot_names=bot_names,
                )

                insert_events.append(
                    (
                        int(row["id"]),
                        gid,
                        uid,
                        sname,
                        content,
                        int(row["created_at"]),
                        pid,
                        reply_to,
                        media_json,
                        int(is_m),
                        int(starts_at_other),
                        int(pure_stk),
                    )
                )
                group_counts[gid] += 1
                member_names[(gid, uid)] = sname
                if reply_to:
                    reply_targets.add(reply_to)
                    reply_events += 1
                try:
                    parsed_media = json.loads(media_json)
                except ValueError:
                    parsed_media = []
                if isinstance(parsed_media, list) and parsed_media:
                    media_events += 1
                    for item in parsed_media:
                        if isinstance(item, Mapping):
                            sha = str(item.get("sha256") or "").strip().lower()
                            if sha:
                                referenced_shas.add(sha)

            if insert_events:
                dst_conn.executemany(
                    """
                    INSERT INTO dataset_events (
                        orig_msg_id, group_id, user_id, sender_name, content,
                        created_at, platform_message_id, reply_to_message_id,
                        media_json, is_mentioned_bot, starts_with_at_other,
                        is_pure_sticker
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    insert_events,
                )

            # Export pre-window quoted anchors for reply_to_message_id references.
            quoted_anchor_count = 0
            if reply_targets:
                anchor_rows_by_id: dict[int, sqlite3.Row] = {}
                target_list = sorted(reply_targets)
                anchor_group_sql = ""
                anchor_group_params: list[Any] = []
                if group_filter:
                    g_ph = ",".join("?" for _ in group_filter)
                    anchor_group_sql = f" AND group_id IN ({g_ph})"
                    anchor_group_params = list(group_filter)
                anchor_m_group_sql = (
                    anchor_group_sql.replace("group_id", "m.group_id")
                    if anchor_group_sql
                    else ""
                )
                for idx in range(0, len(target_list), 400):
                    chunk = target_list[idx : idx + 400]
                    ph = ",".join("?" for _ in chunk)
                    rows_a = src_conn.execute(
                        f"""
                        SELECT id, group_id, user_id, sender_name, role, content,
                               created_at, platform_message_id, reply_to_message_id,
                               {media_expr}
                        FROM messages
                        WHERE group_id IS NOT NULL
                          AND recalled = 0
                          AND is_dry_run = 0
                          AND created_at < ?
                          AND platform_message_id IN ({ph}){anchor_group_sql}
                        """,
                        [resolved_start, *chunk, *anchor_group_params],
                    ).fetchall()
                    for r in rows_a:
                        anchor_rows_by_id[int(r["id"])] = r
                    if _sqlite_table_exists(src_conn, "message_platform_ids"):
                        rows_b = src_conn.execute(
                            f"""
                            SELECT m.id, m.group_id, m.user_id, m.sender_name, m.role,
                                   m.content, m.created_at, mp.platform_message_id,
                                   m.reply_to_message_id, {media_expr}
                            FROM message_platform_ids mp
                            JOIN messages m ON m.id = mp.message_id
                            WHERE m.group_id IS NOT NULL
                              AND m.recalled = 0
                              AND m.is_dry_run = 0
                              AND m.created_at < ?
                              AND mp.platform_message_id IN ({ph}){anchor_m_group_sql}
                            """,
                            [resolved_start, *chunk, *anchor_group_params],
                        ).fetchall()
                        for r in rows_b:
                            anchor_rows_by_id.setdefault(int(r["id"]), r)

                if anchor_rows_by_id:
                    dst_conn.executemany(
                        """
                        INSERT OR IGNORE INTO dataset_quoted_anchors (
                            orig_msg_id, group_id, user_id, sender_name, role,
                            content, created_at, platform_message_id,
                            reply_to_message_id, media_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                int(r["id"]),
                                str(r["group_id"]),
                                str(r["user_id"]),
                                str(r["sender_name"] or ""),
                                str(r["role"]),
                                str(r["content"] or ""),
                                int(r["created_at"]),
                                r["platform_message_id"],
                                r["reply_to_message_id"],
                                str(r["media_json"] or "[]"),
                            )
                            for r in sorted(
                                anchor_rows_by_id.values(),
                                key=lambda x: (int(x["created_at"]), int(x["id"])),
                            )
                        ],
                    )
                    quoted_anchor_count = len(anchor_rows_by_id)

            # Export dataset_groups.
            all_groups = sorted(group_counts.keys())
            if all_groups:
                dst_conn.executemany(
                    "INSERT INTO dataset_groups (group_id, group_name) VALUES (?, ?)",
                    [(gid, "") for gid in all_groups],
                )

            # Export dataset_members (only official protocol is_robot flags).
            official_robots: set[str] = set()
            if _sqlite_table_exists(src_conn, "user_profiles"):
                up_cols = set(_sqlite_table_columns(src_conn, "user_profiles"))
                if {"user_id", "is_bot", "is_bot_reason"}.issubset(up_cols):
                    bot_rows = src_conn.execute(
                        "SELECT user_id, is_bot_reason FROM user_profiles "
                        "WHERE is_bot = 1"
                    ).fetchall()
                    for br in bot_rows:
                        reason = str(br["is_bot_reason"] or "").lower()
                        if (
                            "is_robot" in reason
                            or "napcat" in reason
                            or "protocol" in reason
                            or "official" in reason
                        ):
                            official_robots.add(str(br["user_id"]).strip())

            if member_names:
                dst_conn.executemany(
                    """
                    INSERT INTO dataset_members (
                        group_id, user_id, sender_name, is_robot
                    ) VALUES (?, ?, ?, ?)
                    """,
                    [
                        (gid, uid, sname, 1 if uid in official_robots else 0)
                        for (gid, uid), sname in sorted(member_names.items())
                    ],
                )

            # Export strictly pre-window baselines (< resolved_start).
            baseline_counts: dict[str, int] = {}
            for src_tbl, dst_tbl, t_col, g_col in _BASELINE_TABLE_SPECS:
                baseline_counts[dst_tbl] = _copy_baseline_table(
                    src_conn,
                    dst_conn,
                    src_table=src_tbl,
                    dst_table=dst_tbl,
                    time_col=t_col,
                    group_col=g_col,
                    start_ts=resolved_start,
                    group_filter=group_filter,
                )

            dst_conn.commit()
        finally:
            dst_conn.close()
    finally:
        src_conn.close()

    # Copy referenced thumbnails from media_cache if available.
    effective_media_dir = (
        Path(media_cache_dir).resolve()
        if media_cache_dir is not None
        else resolve_media_cache_dir(src_path)
    )
    copied_media_files = 0
    if (
        effective_media_dir is not None
        and effective_media_dir.exists()
        and referenced_shas
    ):
        media_root = effective_media_dir.resolve()
        dst_media_dir = dataset_dir / "media_cache"
        dst_media_dir.mkdir(parents=True, exist_ok=True)
        for sha in sorted(referenced_shas):
            found = find_cached_media_file(media_root, sha)
            if found is None:
                continue
            media_path, _mime = found
            resolved_media = media_path.resolve()
            if not resolved_media.is_relative_to(media_root):
                continue
            if resolved_media.is_file():
                target_file = dst_media_dir / resolved_media.name
                if not target_file.exists():
                    shutil.copy2(resolved_media, target_file)
                    copied_media_files += 1

    manifest: dict[str, Any] = {
        "dataset_id": safe_id,
        "schema_version": _DATASET_SCHEMA_VERSION,
        "source_db_name": src_path.name,
        "sha256": _sha256_file(dataset_db_path),
        "start_ts": resolved_start,
        "end_ts": resolved_end,
        "total_events": len(insert_events),
        "media_events": media_events,
        "reply_events": reply_events,
        "quoted_anchors": quoted_anchor_count,
        "copied_media_files": copied_media_files,
        "groups": [
            {"group_id": gid, "group_name": "", "event_count": int(group_counts[gid])}
            for gid in all_groups
        ],
        "baseline_counts": baseline_counts,
        "created_at": int(time.time()),
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


# ---------------------------------------------------------------------------
# ReplayNapCatAdapter (offline replacement for NapCatAdapter)
# ---------------------------------------------------------------------------


class ReplayNapCatAdapter:
    """Offline NapCat adapter double backed by ``replay.db`` + dataset snapshots.

    Performs zero external network calls while faithfully persisting formal
    assistant replies (``is_dry_run=0``) with virtual timestamps.
    """

    def __init__(
        self,
        config: AppConfig,
        message_store: MessageStore,
        clock: VirtualClock,
        *,
        quoted_anchors: Mapping[str, Mapping[str, Any]] | None = None,
        members: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
        self_id: str = "replay_bot",
    ) -> None:
        self._config = config
        self._message_store = message_store
        self._clock = clock
        self._quoted_anchors: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (quoted_anchors or {}).items()
        }
        self._members: dict[tuple[str, str], dict[str, Any]] = {
            (str(k[0]), str(k[1])): dict(v) for k, v in (members or {}).items()
        }
        self._self_id = str(self_id or "replay_bot")
        self._next_platform_seq = 0

        # Attributes expected by SpectraBot wiring.
        self._on_message: Any = None
        self._on_poke: Any = None
        self._on_group_recall: Any = None
        self._on_self_connected: Any = None

        # Captured offline actions for diagnostics/tests.
        self.sent_replies: list[dict[str, Any]] = []
        self.sent_pokes: list[dict[str, Any]] = []
        self.signatures: list[dict[str, Any]] = []

    def is_dry_run(
        self,
        group_id: str | None = None,
        *,
        user_id: str | None = None,
        session_key: str | None = None,
    ) -> bool:
        """Always False during formal offline replay so replies & cooldowns persist."""
        del group_id, user_id, session_key
        return False

    def is_group_muted(self, group_id: str) -> bool:
        del group_id
        return False

    def get_cached_member_is_robot(
        self, group_id: str, user_id: str
    ) -> tuple[bool, bool | None]:
        """Return ``(cache_hit, is_robot)`` matching ``NapCatAdapter`` contract."""
        info = self._members.get((str(group_id), str(user_id)))
        if info is None:
            return False, None
        return True, bool(info.get("is_robot", False))

    async def probe_member_is_robot(
        self,
        group_id: str,
        user_id: str,
        *,
        self_id: str | None = None,
    ) -> bool | None:
        del self_id
        hit, val = self.get_cached_member_is_robot(group_id, user_id)
        return val if hit else None

    async def get_group_member_info(
        self,
        group_id: str,
        user_id: str,
    ) -> dict[str, Any] | None:
        info = self._members.get((str(group_id), str(user_id)))
        if info is None:
            return None
        return {
            "group_id": str(group_id),
            "user_id": str(user_id),
            "nickname": str(info.get("sender_name") or user_id),
            "card": str(info.get("sender_name") or ""),
            "is_robot": bool(info.get("is_robot", False)),
        }

    async def get_msg(
        self,
        message_id: str,
        *,
        group_id: str | None = None,
        user_id: str = "",
    ) -> dict[str, Any] | None:
        mid = str(message_id or "").strip()
        if not mid:
            return None
        rec_id: int | None = None
        if group_id is not None:
            rec_id = await self._message_store.resolve_platform_message_id(
                platform_message_id=mid,
                group_id=group_id,
                user_id=user_id,
            )
        else:
            row = await self._message_store._db.fetchone(
                "SELECT id FROM messages WHERE platform_message_id = ? "
                "ORDER BY id DESC LIMIT 1",
                (mid,),
            )
            if row is not None:
                rec_id = int(row["id"])
            else:
                row2 = await self._message_store._db.fetchone(
                    "SELECT message_id FROM message_platform_ids "
                    "WHERE platform_message_id = ? ORDER BY message_id DESC LIMIT 1",
                    (mid,),
                )
                if row2 is not None:
                    rec_id = int(row2["message_id"])
        rec = (
            await self._message_store.get_message(rec_id)
            if rec_id is not None
            else None
        )
        if rec is not None:
            return {
                "message_id": mid,
                "user_id": rec.user_id,
                "sender": {"nickname": rec.sender_name, "user_id": rec.user_id},
                "raw_message": rec.content,
                "time": rec.created_at,
            }
        anchor = self._quoted_anchors.get(mid)
        if anchor is not None:
            return {
                "message_id": mid,
                "user_id": str(anchor.get("user_id") or ""),
                "sender": {
                    "nickname": str(anchor.get("sender_name") or ""),
                    "user_id": str(anchor.get("user_id") or ""),
                },
                "raw_message": str(anchor.get("content") or ""),
                "time": int(anchor.get("created_at") or 0),
            }
        return None

    async def send_reply(
        self,
        text: str,
        *,
        group_id: str | None,
        user_id: str,
        reply_to_msg_id: str | None = None,
        self_id: str | None = None,
        segmented: bool | None = None,
        stickers: Sequence[OutboundSticker] = (),
        persist: bool = True,
        platform_ids_out: list[str] | None = None,
        return_result: bool = False,
    ) -> int | None | SendResult:
        del segmented
        sticker_list = list(stickers)
        cleaned = sanitize_outbound_reply_text(text, has_stickers=bool(sticker_list))
        if not cleaned and not sticker_list:
            return SendResult() if return_result else None

        self._next_platform_seq += 1
        synthetic_pid = f"replay_msg_{self._next_platform_seq}"
        if platform_ids_out is not None:
            platform_ids_out.append(synthetic_pid)

        now_ts = int(self._clock.wall_now())
        resolved_self = str(self_id or self._self_id or "replay_bot")
        db_id: int | None = None

        if persist:
            persisted_content = (
                cleaned
                if cleaned
                else " ".join(
                    f"[动画表情: {s.description}]" if s.description else "[动画表情]"
                    for s in sticker_list
                )
            )
            persisted_uid = resolved_self if group_id is not None else str(user_id)
            outbound_media: list[dict[str, Any]] = []
            for s in sticker_list:
                entry: dict[str, Any] = {
                    "kind": "sticker",
                    "caption": (s.description or s.summary or "").strip(),
                    "category": "sticker",
                }
                if s.sticker_id is not None:
                    entry["sticker_id"] = int(s.sticker_id)
                outbound_media.append(entry)
            db_id = await self._message_store.append_message(
                group_id=group_id,
                user_id=persisted_uid,
                sender_name=self._config.napcat.bot_name,
                role="assistant",
                content=persisted_content,
                created_at=now_ts,
                platform_message_id=synthetic_pid,
                reply_to_message_id=reply_to_msg_id,
                extra_platform_ids=[synthetic_pid],
                media=outbound_media or None,
                is_dry_run=False,
            )

        self.sent_replies.append(
            {
                "group_id": group_id,
                "user_id": user_id,
                "content": cleaned,
                "stickers": [s.sticker_id for s in sticker_list],
                "reply_to_msg_id": reply_to_msg_id,
                "created_at": now_ts,
                "db_id": db_id,
                "platform_message_id": synthetic_pid,
            }
        )
        if return_result:
            return SendResult(
                message_db_id=db_id,
                sent_text=bool(cleaned),
                sent_sticker_ids=tuple(
                    int(s.sticker_id) for s in sticker_list if s.sticker_id is not None
                ),
                failed_sticker_ids=(),
                sent_sticker_indices=tuple(range(len(sticker_list))),
                failed_sticker_indices=(),
                dry_run=False,
                platform_message_ids=(synthetic_pid,),
            )
        return db_id

    async def send_poke(
        self,
        *,
        group_id: str | None = None,
        user_id: str = "",
        self_id: str | None = None,
    ) -> bool:
        self.sent_pokes.append(
            {
                "group_id": group_id,
                "user_id": str(user_id),
                "self_id": self_id or self._self_id,
                "created_at": int(self._clock.wall_now()),
            }
        )
        return True

    async def set_self_longnick(
        self,
        longnick: str,
        *,
        self_id: str | None = None,
    ) -> bool:
        self.signatures.append(
            {
                "text": str(longnick),
                "self_id": self_id or self._self_id,
                "created_at": int(self._clock.wall_now()),
            }
        )
        return True

    set_signature = set_self_longnick

    async def wait_group_vision(
        self,
        group_id: str,
        *,
        up_to_msg_id: int,
        timeout_sec: float = 0.0,
    ) -> None:
        del group_id, up_to_msg_id, timeout_sec

    def pop_vision_call_ids(self, db_id: int) -> tuple[int, ...]:
        del db_id
        return ()

    def pop_pure_sticker_override(self, db_id: int) -> bool | None:
        del db_id
        return None

    async def shutdown(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Deterministic DES batch scheduler
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BatchExecutionResult:
    """Outcome of running one DES batch through the Director/Speaker pipeline."""

    should_hold: bool = False
    ran_director: bool = False
    ran_speaker: bool = False
    had_media: bool = False
    wall_latency_sec: float = 0.0


@dataclass(slots=True)
class GroupDESState:
    """Per-group deterministic event simulation state."""

    group_id: str
    events: list[DatasetEvent]
    cursor: int = 0
    worker_free_at: float = 0.0
    pending: list[InboundMessage] = field(default_factory=list)
    first_arrival: float | None = None
    deadline: float | None = None
    max_deadline: float | None = None
    lane: DirectorLane = "slow"
    pending_fast_cont_ids: set[int] = field(default_factory=set)
    held_wait_batch: tuple[InboundMessage, ...] = ()
    wait_timeout_at: float | None = None

    def peek_next_event(self) -> DatasetEvent | None:
        if self.cursor < len(self.events):
            return self.events[self.cursor]
        return None

    def is_done(self) -> bool:
        return (
            self.cursor >= len(self.events)
            and not self.pending
            and not self.held_wait_batch
        )

    def next_action(
        self,
    ) -> tuple[float, Literal["ingest", "dispatch", "timeout"]] | None:
        """Return ``(virtual_ts, action_kind)`` for this group's next DES step."""
        next_ev = self.peek_next_event()
        if self.pending:
            assert self.deadline is not None
            ready_at = max(self.worker_free_at, self.deadline)
            if next_ev is not None and float(next_ev.created_at) <= ready_at:
                return float(next_ev.created_at), "ingest"
            return ready_at, "dispatch"
        if self.held_wait_batch and self.wait_timeout_at is not None:
            if next_ev is not None and float(next_ev.created_at) < self.wait_timeout_at:
                return float(next_ev.created_at), "ingest"
            return self.wait_timeout_at, "timeout"
        if next_ev is not None:
            return float(next_ev.created_at), "ingest"
        return None


def _merge_inbound_batches(
    held: Sequence[InboundMessage],
    incoming: Sequence[InboundMessage],
) -> tuple[InboundMessage, ...]:
    merged: list[InboundMessage] = []
    seen_ids: set[int] = set()
    for item in (*held, *incoming):
        if item.db_id not in seen_ids:
            seen_ids.add(item.db_id)
            merged.append(item)
    return tuple(merged)


@dataclass(slots=True, frozen=True)
class LatencyModel:
    """Deterministic modeled virtual latencies per pipeline stage (seconds)."""

    vision_sec: float = 0.0
    director_sec: float = 2.5
    speaker_sec: float = 4.0

    def compute(self, res: BatchExecutionResult) -> float:
        total = 0.0
        if res.had_media and self.vision_sec > 0.0:
            total += self.vision_sec
        if res.ran_director and self.director_sec > 0.0:
            total += self.director_sec
        if res.ran_speaker and self.speaker_sec > 0.0:
            total += self.speaker_sec
        return total


async def run_group_des_simulation(
    state: GroupDESState,
    *,
    debounce_sec: float,
    max_wait_sec: float,
    wait_timeout_sec: float = _DIRECTOR_WAIT_TIMEOUT_SEC,
    latency_model: LatencyModel,
    ingest_fn: Callable[[DatasetEvent], Awaitable[InboundMessage]],
    execute_batch_fn: Callable[
        [str, tuple[InboundMessage, ...], str | None, float],
        Awaitable[BatchExecutionResult],
    ],
    slow_debounce_sec: float | None = None,
    slow_max_wait_sec: float | None = None,
    cold_debounce_sec: float | None = None,
    cold_max_wait_sec: float | None = None,
    max_batch_messages: int = 0,
    classify_lane_fn: (
        Callable[[InboundMessage, float], tuple[DirectorLane, float | None]] | None
    ) = None,
    on_inbound_fn: Callable[[str], None] | None = None,
) -> int:
    """Run deterministic single-group DES loop to completion; return batch count."""
    batches_executed = 0
    cfg_fast = (float(debounce_sec), float(max_wait_sec))
    cfg_slow = (
        float(slow_debounce_sec) if slow_debounce_sec is not None else cfg_fast[0],
        float(slow_max_wait_sec) if slow_max_wait_sec is not None else cfg_fast[1],
    )
    cfg_cold = (
        float(cold_debounce_sec) if cold_debounce_sec is not None else cfg_slow[0],
        float(cold_max_wait_sec) if cold_max_wait_sec is not None else cfg_slow[1],
    )
    use_debounce = any(
        d > 0.0 and mw > 0.0 for (d, mw) in (cfg_fast, cfg_slow, cfg_cold)
    )

    while not state.is_done():
        nxt = state.next_action()
        if nxt is None:
            break
        action_ts, action_kind = nxt

        if action_kind == "ingest":
            ev = state.events[state.cursor]
            state.cursor += 1
            inbound = await ingest_fn(ev)
            arr_ts = float(ev.created_at)
            if classify_lane_fn is not None:
                incoming_lane, cold_block_end = classify_lane_fn(inbound, arr_ts)
            else:
                incoming_lane, cold_block_end = ("fast", None)
            if on_inbound_fn is not None:
                on_inbound_fn(state.group_id)
            was_empty = not state.pending
            state.pending.append(inbound)
            (
                state.lane,
                state.first_arrival,
                state.deadline,
                state.max_deadline,
            ) = advance_director_deadline(
                arr_ts=arr_ts,
                incoming_lane=incoming_lane,
                cold_block_end=cold_block_end,
                pending_count_after_append=len(state.pending),
                cur_lane=None if was_empty else state.lane,
                cur_first_arrival=None if was_empty else state.first_arrival,
                cur_deadline=None if was_empty else state.deadline,
                cur_max_deadline=None if was_empty else state.max_deadline,
                cfg_fast=cfg_fast,
                cfg_slow=cfg_slow,
                cfg_cold=cfg_cold,
                max_batch_messages=max_batch_messages,
                debounce_enabled=use_debounce,
            )
            # Arriving message cancels pending wait-timeout (keeps held_wait_batch).
            state.wait_timeout_at = None
            continue

        if action_kind == "dispatch":
            incoming = tuple(state.pending)
            state.pending.clear()
            state.pending_fast_cont_ids.clear()
            state.first_arrival = None
            state.deadline = None
            state.max_deadline = None
            state.lane = "slow"
            if state.held_wait_batch:
                batch = _merge_inbound_batches(state.held_wait_batch, incoming)
                state.held_wait_batch = ()
                state.wait_timeout_at = None
                wait_context: str | None = "resumed"
            else:
                batch = incoming
                wait_context = None
        else:
            # action_kind == "timeout"
            batch = state.held_wait_batch
            state.held_wait_batch = ()
            state.wait_timeout_at = None
            wait_context = "timeout"

        res = await execute_batch_fn(state.group_id, batch, wait_context, action_ts)
        batches_executed += 1
        modeled = latency_model.compute(res)
        state.worker_free_at = action_ts + modeled

        if res.should_hold and wait_context is None:
            state.held_wait_batch = batch
            state.wait_timeout_at = state.worker_free_at + max(0.0, wait_timeout_sec)

    return batches_executed


# ---------------------------------------------------------------------------
# Nightly virtual boundary helper
# ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class NightlyBoundary:
    """Scheduled virtual wall-clock nightly event."""

    timestamp: float
    kind: Literal["nightly_reset", "nightly_synthesis_and_diary"]
    date_str: str


def build_nightly_boundaries(
    *,
    start_ts: int,
    end_ts: int,
    tz_name: str,
    reset_hhmm: str = "03:45",
    diary_hour: int = 4,
    diary_minute: int = 0,
) -> list[NightlyBoundary]:
    """Compute sorted virtual nightly boundaries in ``(start_ts, end_ts]``."""
    if end_ts <= start_ts:
        return []
    tz = ZoneInfo(tz_name)
    reset_h, reset_m = parse_hhmm(reset_hhmm)
    start_dt = datetime.fromtimestamp(start_ts, tz=tz)
    end_dt = datetime.fromtimestamp(end_ts, tz=tz)

    boundaries: list[NightlyBoundary] = []
    cur_date = start_dt.date() - timedelta(days=1)
    last_date = end_dt.date() + timedelta(days=1)

    while cur_date <= last_date:
        reset_dt = datetime(
            cur_date.year, cur_date.month, cur_date.day, reset_h, reset_m, tzinfo=tz
        )
        reset_ts = reset_dt.timestamp()
        if start_ts < reset_ts <= end_ts:
            boundaries.append(
                NightlyBoundary(
                    timestamp=reset_ts,
                    kind="nightly_reset",
                    date_str=cur_date.isoformat(),
                )
            )
        diary_dt = datetime(
            cur_date.year,
            cur_date.month,
            cur_date.day,
            diary_hour,
            diary_minute,
            tzinfo=tz,
        )
        diary_ts = diary_dt.timestamp()
        if start_ts < diary_ts <= end_ts:
            boundaries.append(
                NightlyBoundary(
                    timestamp=diary_ts,
                    kind="nightly_synthesis_and_diary",
                    date_str=cur_date.isoformat(),
                )
            )
        cur_date += timedelta(days=1)

    boundaries.sort(key=lambda b: (b.timestamp, 0 if b.kind == "nightly_reset" else 1))
    return boundaries


# ---------------------------------------------------------------------------
# Baseline hydration into replay.db
# ---------------------------------------------------------------------------


def _load_dataset_snapshot(
    dataset_db_path: Path,
    *,
    slice_start_ts: int | None,
    slice_end_ts: int | None,
    groups: Sequence[str] | None,
) -> tuple[
    list[DatasetEvent],
    dict[str, dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
    dict[str, str],
]:
    """Read events, quoted anchors, members, and group names from ``dataset.db``."""
    conn = sqlite3.connect(f"file:{dataset_db_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        clauses: list[str] = []
        params: list[Any] = []
        if slice_start_ts is not None:
            clauses.append("created_at >= ?")
            params.append(int(slice_start_ts))
        if slice_end_ts is not None:
            clauses.append("created_at <= ?")
            params.append(int(slice_end_ts))
        group_filter = tuple(
            dict.fromkeys(str(g).strip() for g in (groups or ()) if str(g).strip())
        )
        if group_filter:
            ph = ",".join("?" for _ in group_filter)
            clauses.append(f"group_id IN ({ph})")
            params.extend(group_filter)

        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        ev_rows = conn.execute(
            f"""
            SELECT orig_msg_id, group_id, user_id, sender_name, content,
                   created_at, platform_message_id, reply_to_message_id,
                   media_json, is_mentioned_bot, starts_with_at_other,
                   is_pure_sticker
            FROM dataset_events
            {where_sql}
            ORDER BY created_at ASC, orig_msg_id ASC
            """,
            params,
        ).fetchall()

        events = [
            DatasetEvent(
                orig_msg_id=int(r["orig_msg_id"]),
                group_id=str(r["group_id"]),
                user_id=str(r["user_id"]),
                sender_name=str(r["sender_name"]),
                content=str(r["content"]),
                created_at=int(r["created_at"]),
                platform_message_id=(
                    str(r["platform_message_id"])
                    if r["platform_message_id"] is not None
                    else None
                ),
                reply_to_message_id=(
                    str(r["reply_to_message_id"])
                    if r["reply_to_message_id"] is not None
                    else None
                ),
                media_json=str(r["media_json"] or "[]"),
                is_mentioned_bot=bool(r["is_mentioned_bot"]),
                starts_with_at_other=bool(r["starts_with_at_other"]),
                is_pure_sticker=bool(r["is_pure_sticker"]),
            )
            for r in ev_rows
        ]

        quoted_anchors: dict[str, dict[str, Any]] = {}
        if _sqlite_table_exists(conn, "dataset_quoted_anchors"):
            for r in conn.execute("SELECT * FROM dataset_quoted_anchors").fetchall():
                pid = str(r["platform_message_id"] or "").strip()
                if pid:
                    quoted_anchors[pid] = dict(r)

        members: dict[tuple[str, str], dict[str, Any]] = {}
        if _sqlite_table_exists(conn, "dataset_members"):
            for r in conn.execute("SELECT * FROM dataset_members").fetchall():
                members[(str(r["group_id"]), str(r["user_id"]))] = dict(r)

        group_names: dict[str, str] = {}
        if _sqlite_table_exists(conn, "dataset_groups"):
            for r in conn.execute(
                "SELECT group_id, group_name FROM dataset_groups"
            ).fetchall():
                group_names[str(r["group_id"])] = str(r["group_name"] or "")

        return events, quoted_anchors, members, group_names
    finally:
        conn.close()


def _hydrate_baseline_into_replay_db(
    *,
    dataset_db_path: Path,
    replay_db_path: Path,
    mode: Literal["cold", "warm"],
    slice_start_ts: int,
) -> dict[str, int]:
    """Copy allowed baseline tables from ``dataset.db`` into initialized ``replay.db``.

    - ``cold``: only ``baseline_image_cache`` and ``baseline_stickers`` (with
      ``use_count=0, last_used_at=0``); zero historical memories/profiles/bots.
    - ``warm``: all baseline tables strictly ``< slice_start_ts``.
    """
    if mode == "cold":
        allowed = {
            "baseline_image_cache": ("image_cache", "updated_at"),
            "baseline_stickers": ("stickers", "created_at"),
        }
    else:
        allowed = {
            "baseline_user_profiles": ("user_profiles", "updated_at"),
            "baseline_group_profiles": ("group_profiles", "updated_at"),
            "baseline_memory_items": ("memory_items", "created_at"),
            "baseline_kb_entity": ("kb_entity", "updated_at"),
            "baseline_kb_alias": ("kb_alias", None),
            "baseline_kb_evidence": ("kb_evidence", "created_at"),
            "baseline_daily_diaries": ("daily_diaries", "created_at"),
            "baseline_image_cache": ("image_cache", "updated_at"),
            "baseline_stickers": ("stickers", "created_at"),
        }

    src = sqlite3.connect(f"file:{dataset_db_path.resolve()}?mode=ro", uri=True)
    dst = sqlite3.connect(str(replay_db_path))
    loaded: dict[str, int] = {}
    try:
        for b_table, (target_table, t_col) in allowed.items():
            if not _sqlite_table_exists(src, b_table):
                continue
            if not _sqlite_table_exists(dst, target_table):
                continue
            src_cols = _sqlite_table_columns(src, b_table)
            dst_cols = set(_sqlite_table_columns(dst, target_table))
            common = [c for c in src_cols if c in dst_cols]
            if not common:
                continue
            col_sql = ", ".join(f'"{c}"' for c in common)
            clauses: list[str] = []
            params: list[Any] = []
            if t_col and t_col in common:
                clauses.append(f'"{t_col}" < ?')
                params.append(int(slice_start_ts))
            if target_table == "memory_items" and "updated_at" in common:
                clauses.append('"updated_at" < ?')
                params.append(int(slice_start_ts))
            where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = src.execute(
                f'SELECT {col_sql} FROM "{b_table}"{where_sql}',
                params,
            ).fetchall()
            if target_table == "kb_alias" and "entity_id" in common and rows:
                valid_eids = {
                    int(r[0])
                    for r in dst.execute('SELECT "id" FROM "kb_entity"').fetchall()
                }
                eid_idx = common.index("entity_id")
                rows = [r for r in rows if int(r[eid_idx]) in valid_eids]
            if not rows:
                loaded[target_table] = 0
                continue
            if target_table == "stickers" and mode == "cold":
                lu_idx = (
                    common.index("last_used_at") if "last_used_at" in common else -1
                )
                uc_idx = common.index("use_count") if "use_count" in common else -1
                reset_rows: list[tuple[Any, ...]] = []
                for r in rows:
                    vals = list(r)
                    if lu_idx >= 0:
                        vals[lu_idx] = 0
                    if uc_idx >= 0:
                        vals[uc_idx] = 0
                    reset_rows.append(tuple(vals))
                rows = reset_rows
            ph = ",".join("?" for _ in common)
            dst.executemany(
                f'INSERT OR IGNORE INTO "{target_table}" ({col_sql}) VALUES ({ph})',
                rows,
            )
            loaded[target_table] = len(rows)
        dst.commit()
    finally:
        src.close()
        dst.close()
    return loaded


# ---------------------------------------------------------------------------
# RPM rate limiter
# ---------------------------------------------------------------------------


class _RpmRateLimiter:
    """Simple async sliding-window RPM limiter for real-API replay protection."""

    def __init__(self, rpm_limit: int) -> None:
        self._limit = max(0, int(rpm_limit))
        self._timestamps: list[float] = []
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if self._limit <= 0:
            return
        while True:
            async with self._lock:
                now = time.monotonic()
                cutoff = now - 60.0
                self._timestamps = [t for t in self._timestamps if t > cutoff]
                if len(self._timestamps) < self._limit:
                    self._timestamps.append(now)
                    return
                wait_sec = max(0.05, 60.0 - (now - self._timestamps[0]))
            await asyncio.sleep(wait_sec)


# ---------------------------------------------------------------------------
# KPI scorecard computation
# ---------------------------------------------------------------------------


def compute_run_kpis(
    replay_db_path: Path,
    *,
    total_batches: int,
    slice_start_ts: int,
) -> dict[str, Any]:
    """Compute standardized KPI scorecard from ``replay.db``."""
    conn = sqlite3.connect(f"file:{replay_db_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        # 1. Message counts & reply lengths
        user_row = conn.execute(
            "SELECT COUNT(*) AS c FROM messages "
            "WHERE role = 'user' AND recalled = 0 AND is_dry_run = 0"
        ).fetchone()
        total_user_messages = int(user_row["c"]) if user_row else 0

        reply_rows = conn.execute(
            "SELECT id, content, media_json FROM messages "
            "WHERE role = 'assistant' AND recalled = 0 AND is_dry_run = 0 "
            "ORDER BY id ASC"
        ).fetchall()
        total_replies = len(reply_rows)
        reply_rate_pct = (
            round(total_replies / total_user_messages * 100.0, 2)
            if total_user_messages > 0
            else 0.0
        )

        reply_lengths = [len(str(r["content"] or "")) for r in reply_rows]
        if reply_lengths:
            reply_len_median = round(float(statistics.median(reply_lengths)), 2)
            reply_len_mean = round(float(statistics.mean(reply_lengths)), 2)
            reply_le_10_pct = round(
                sum(1 for n in reply_lengths if n <= 10) / total_replies * 100.0, 2
            )
            reply_le_12_pct = round(
                sum(1 for n in reply_lengths if n <= 12) / total_replies * 100.0, 2
            )
        else:
            reply_len_median = 0.0
            reply_len_mean = 0.0
            reply_le_10_pct = 0.0
            reply_le_12_pct = 0.0

        # 2. External bots detected
        detected_external_bots: list[dict[str, Any]] = []
        detected_bot_ids: set[str] = set()
        if _sqlite_table_exists(conn, "user_profiles"):
            up_cols = set(_sqlite_table_columns(conn, "user_profiles"))
            if "is_bot" in up_cols:
                bot_rows = conn.execute(
                    "SELECT user_id, is_bot_reason, bot_evidence_count "
                    "FROM user_profiles WHERE is_bot = 1 ORDER BY user_id ASC"
                ).fetchall()
                for br in bot_rows:
                    uid = str(br["user_id"])
                    detected_bot_ids.add(uid)
                    detected_external_bots.append(
                        {
                            "user_id": uid,
                            "reason": str(br["is_bot_reason"] or ""),
                            "evidence_count": int(br["bot_evidence_count"] or 0),
                        }
                    )

        # 3. Trace payloads: stickers, skip_reasons, replies_to_external_bot, errors
        sticker_nudge_count = 0
        sticker_query_count = 0
        sticker_sent_count = 0
        replies_to_external_bot = 0
        skip_reasons: Counter[str] = Counter()
        trace_errors = 0
        db_locked_count = 0

        if _sqlite_table_exists(conn, "trace_payloads"):
            tp_rows = conn.execute(
                "SELECT reason, summary_json, payload_zlib FROM trace_payloads"
            ).fetchall()
            for tr in tp_rows:
                try:
                    summary = json.loads(str(tr["summary_json"] or "{}"))
                except ValueError:
                    summary = {}
                try:
                    payload = json.loads(
                        zlib.decompress(bytes(tr["payload_zlib"])).decode("utf-8")
                    )
                except Exception:
                    payload = {}

                reply_sent = bool(summary.get("reply_sent"))
                reason = str(
                    summary.get("skip_reason")
                    or summary.get("reason")
                    or tr["reason"]
                    or ""
                ).strip()
                err_text = str(summary.get("error") or "").strip()

                delivery = (
                    payload.get("delivery")
                    if isinstance(payload.get("delivery"), Mapping)
                    else {}
                )
                director = (
                    payload.get("director")
                    if isinstance(payload.get("director"), Mapping)
                    else {}
                )
                if not err_text and isinstance(delivery, Mapping):
                    err_text = str(delivery.get("error") or "").strip()

                if err_text:
                    trace_errors += 1
                    if "database is locked" in err_text.lower():
                        db_locked_count += 1

                if not reply_sent and reason:
                    skip_reasons[reason] += 1

                if isinstance(delivery, Mapping):
                    if delivery.get("sticker_nudge"):
                        sticker_nudge_count += 1
                    s_queries = delivery.get("sticker_queries")
                    if isinstance(s_queries, list) and s_queries:
                        sticker_query_count += len(s_queries)
                    s_sent = delivery.get("stickers_sent")
                    if isinstance(s_sent, list) and s_sent:
                        sticker_sent_count += len(s_sent)

                if reply_sent:
                    target_uid = str(summary.get("user_id") or "").strip()
                    if bool(director.get("target_is_bot")) or (
                        target_uid and target_uid in detected_bot_ids
                    ):
                        replies_to_external_bot += 1

        # Fallback sticker count from messages.media_json if trace_payloads had none.
        if sticker_sent_count == 0 and reply_rows:
            for r in reply_rows:
                try:
                    m_items = json.loads(str(r["media_json"] or "[]"))
                except ValueError:
                    m_items = []
                if isinstance(m_items, list):
                    sticker_sent_count += sum(
                        1
                        for it in m_items
                        if isinstance(it, Mapping)
                        and str(it.get("kind") or "").lower() == "sticker"
                    )

        sticker_rate_pct = (
            round(sticker_sent_count / total_replies * 100.0, 2)
            if total_replies > 0
            else 0.0
        )
        reply_to_bot_rate_pct = (
            round(replies_to_external_bot / total_replies * 100.0, 2)
            if total_replies > 0
            else 0.0
        )

        # 4. Model calls aggregation
        model_calls_total = 0
        model_calls_ok = 0
        total_input_tokens = 0
        total_cached_tokens = 0
        total_output_tokens = 0
        total_reasoning_tokens = 0
        model_call_errors = 0

        if _sqlite_table_exists(conn, "model_calls"):
            mc_row = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_cnt,
                       SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) AS err_cnt,
                       COALESCE(SUM(input_tokens), 0) AS in_tok,
                       COALESCE(SUM(cached_tokens), 0) AS cached_tok,
                       COALESCE(SUM(output_tokens), 0) AS out_tok,
                       COALESCE(SUM(reasoning_tokens), 0) AS reas_tok
                FROM model_calls
                """
            ).fetchone()
            if mc_row is not None:
                model_calls_total = int(mc_row["total"] or 0)
                model_calls_ok = int(mc_row["ok_cnt"] or 0)
                model_call_errors = int(mc_row["err_cnt"] or 0)
                total_input_tokens = int(mc_row["in_tok"] or 0)
                total_cached_tokens = int(mc_row["cached_tok"] or 0)
                total_output_tokens = int(mc_row["out_tok"] or 0)
                total_reasoning_tokens = int(mc_row["reas_tok"] or 0)

        # 5. Profiles, diaries, memories, KB entities created during run
        profiles_synthesized = 0
        if _sqlite_table_exists(conn, "group_profiles"):
            r = conn.execute(
                "SELECT COUNT(*) AS c FROM group_profiles "
                "WHERE updated_at >= ? AND length(trim(summary)) > 0",
                (int(slice_start_ts),),
            ).fetchone()
            profiles_synthesized += int(r["c"]) if r else 0
        if _sqlite_table_exists(conn, "user_profiles"):
            r = conn.execute(
                "SELECT COUNT(*) AS c FROM user_profiles "
                "WHERE updated_at >= ? "
                "AND (length(trim(brief_profile)) > 0 "
                "OR length(trim(detailed_profile)) > 0)",
                (int(slice_start_ts),),
            ).fetchone()
            profiles_synthesized += int(r["c"]) if r else 0

        diaries_generated = 0
        if _sqlite_table_exists(conn, "daily_diaries"):
            r = conn.execute(
                "SELECT COUNT(*) AS c FROM daily_diaries WHERE created_at >= ?",
                (int(slice_start_ts),),
            ).fetchone()
            diaries_generated = int(r["c"]) if r else 0

        memories_created = 0
        if _sqlite_table_exists(conn, "memory_items"):
            r = conn.execute(
                "SELECT COUNT(*) AS c FROM memory_items WHERE created_at >= ?",
                (int(slice_start_ts),),
            ).fetchone()
            memories_created = int(r["c"]) if r else 0

        kb_entities_created = 0
        if _sqlite_table_exists(conn, "kb_entity"):
            r = conn.execute(
                "SELECT COUNT(*) AS c FROM kb_entity WHERE updated_at >= ?",
                (int(slice_start_ts),),
            ).fetchone()
            kb_entities_created = int(r["c"]) if r else 0

        return {
            "total_user_messages": total_user_messages,
            "total_batches": int(total_batches),
            "total_replies": total_replies,
            "reply_rate_pct": reply_rate_pct,
            "reply_len_median": reply_len_median,
            "reply_len_mean": reply_len_mean,
            "reply_le_10_pct": reply_le_10_pct,
            "reply_le_12_pct": reply_le_12_pct,
            "sticker_nudge_count": sticker_nudge_count,
            "sticker_query_count": sticker_query_count,
            "sticker_sent_count": sticker_sent_count,
            "sticker_rate_pct": sticker_rate_pct,
            "detected_external_bots": detected_external_bots,
            "replies_to_external_bot": replies_to_external_bot,
            "reply_to_bot_rate_pct": reply_to_bot_rate_pct,
            "skip_reasons": dict(sorted(skip_reasons.items())),
            "model_calls_total": model_calls_total,
            "model_calls_ok": model_calls_ok,
            "total_input_tokens": total_input_tokens,
            "total_cached_tokens": total_cached_tokens,
            "total_output_tokens": total_output_tokens,
            "total_reasoning_tokens": total_reasoning_tokens,
            "error_count": trace_errors + model_call_errors,
            "db_locked_count": db_locked_count,
            "profiles_synthesized": profiles_synthesized,
            "diaries_generated": diaries_generated,
            "memories_created": memories_created,
            "kb_entities_created": kb_entities_created,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Main offline replay runner
# ---------------------------------------------------------------------------


def _prepare_replay_config(
    base_config: AppConfig,
    *,
    run_dir: Path,
    persona_file: Path | None = None,
) -> AppConfig:
    """Clone ``base_config`` into an isolated replay config pointing to ``run_dir``."""
    data = base_config.model_dump(mode="python")
    data["db"]["path"] = run_dir / "replay.db"
    data["trace"]["enabled"] = True
    data["trace"]["path"] = run_dir / "traces.jsonl"
    data["trace"]["capture_payloads"] = True
    data["trace"]["payload_max_entries"] = 0
    # Formal replay mode (not dry-run); ReplayNapCatAdapter intercepts all I/O.
    data["napcat"]["dry_run"] = False
    data["napcat"]["dry_run_groups"] = []
    data["napcat"]["dry_run_overrides"] = {}
    if persona_file is not None:
        p = Path(persona_file).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Persona file not found: {p}")
    return AppConfig.model_validate(data)


async def run_replay(
    *,
    dataset_id: str,
    run_id: str,
    config: AppConfig,
    eval_dir: Path = _DEFAULT_EVAL_DIR,
    start_ts: int | None = None,
    end_ts: int | None = None,
    mode: Literal["cold", "warm"] = "cold",
    persona_file: Path | None = None,
    groups: Sequence[str] | None = None,
    latency_vision: float = 0.0,
    latency_director: float = 2.5,
    latency_speaker: float = 4.0,
    include_nightly: bool = True,
    group_parallelism: int = 2,
    rpm_limit: int = 0,
    overwrite: bool = False,
    # Optional dependency overrides for deterministic unit/e2e tests:
    director_client: Any = None,
    llm_client: Any = None,
    jev_client: Any = None,
    embedding_client: Any = None,
    captioner: Any = None,
    web_search: Any = None,
    bot_self_id: str = "replay_bot",
) -> dict[str, Any]:
    """Execute a full deterministic DES offline replay run and write ``meta.json``."""
    safe_dataset_id = validate_eval_id(dataset_id)
    safe_run_id = validate_eval_id(run_id)
    if mode not in ("cold", "warm"):
        raise ValueError(f"Invalid replay mode: {mode!r} (expected 'cold' or 'warm').")

    dataset_dir = resolve_eval_subdir(eval_dir, "datasets", safe_dataset_id)
    dataset_db_path = dataset_dir / "dataset.db"
    if not dataset_db_path.exists():
        raise FileNotFoundError(f"Dataset DB not found: {dataset_db_path}")

    run_dir = resolve_eval_subdir(eval_dir, "runs", safe_run_id)
    if run_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Run {safe_run_id!r} already exists at {run_dir}; "
            "pass overwrite=True or choose a new --run-id."
        )
    if run_dir.exists() and overwrite:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Link dataset media_cache into run_dir/media_cache if present so thumbnails work.
    ds_media_dir = dataset_dir / "media_cache"
    run_media_dir = run_dir / "media_cache"
    if ds_media_dir.exists() and not run_media_dir.exists():
        with contextlib.suppress(OSError):
            os.symlink(ds_media_dir.resolve(), run_media_dir)

    events, quoted_anchors, members, group_names = _load_dataset_snapshot(
        dataset_db_path,
        slice_start_ts=start_ts,
        slice_end_ts=end_ts,
        groups=groups,
    )

    resolved_start = (
        int(start_ts)
        if start_ts is not None
        else (events[0].created_at if events else int(time.time()))
    )
    resolved_end = (
        int(end_ts)
        if end_ts is not None
        else (events[-1].created_at if events else resolved_start)
    )
    selected_groups = sorted({e.group_id for e in events})

    meta_path = run_dir / "meta.json"
    wall_started = time.monotonic()
    started_epoch = int(time.time())
    meta: dict[str, Any] = {
        "run_id": safe_run_id,
        "dataset_id": safe_dataset_id,
        "status": "running",
        "mode": mode,
        "started_at": started_epoch,
        "finished_at": None,
        "slice_start_ts": resolved_start,
        "slice_end_ts": resolved_end,
        "groups": [
            {"group_id": gid, "group_name": group_names.get(gid, "")}
            for gid in selected_groups
        ],
        "processed_events": 0,
        "total_events": len(events),
        "total_batches": 0,
        "wall_elapsed_sec": 0.0,
        "latency_model": {
            "vision_sec": float(latency_vision),
            "director_sec": float(latency_director),
            "speaker_sec": float(latency_speaker),
        },
        "include_nightly": bool(include_nightly),
        "error": None,
        "kpis": None,
    }
    _atomic_write_json(meta_path, meta)

    replay_cfg = _prepare_replay_config(
        config, run_dir=run_dir, persona_file=persona_file
    )
    replay_db_path = run_dir / "replay.db"
    clock = VirtualClock(float(resolved_start))
    latency_model = LatencyModel(
        vision_sec=float(latency_vision),
        director_sec=float(latency_director),
        speaker_sec=float(latency_speaker),
    )
    rate_limiter = _RpmRateLimiter(rpm_limit)

    db = Database(replay_db_path)
    bot: SpectraBot | None = None
    processed_events = 0
    total_batches = 0

    try:
        await db.connect()
        # Initialize MessageStore early so ReplayNapCatAdapter can bind to it.
        msg_store = MessageStore(db)
        await msg_store.init()
        adapter = ReplayNapCatAdapter(
            replay_cfg,
            msg_store,
            clock,
            quoted_anchors=quoted_anchors,
            members=members,
            self_id=bot_self_id,
        )

        bot = SpectraBot(
            replay_cfg,
            db=db,
            adapter=adapter,
            director_client=director_client,
            llm_client=llm_client,
            jev_client=jev_client,
            embedding_client=embedding_client,
            captioner=captioner,
            web_search=web_search,
            clock_fn=clock.mono_now,
            wall_clock_fn=clock.wall_now,
            gate_shadow_backoff_only=True,
            model_call_max_rows=0,
            disable_background_schedulers=True,
        )
        await bot.start()

        # Override persona content if --persona-file was provided.
        if persona_file is not None and bot._persona_store is not None:
            persona_text = await asyncio.to_thread(
                Path(persona_file).read_text, encoding="utf-8"
            )
            default_pid = replay_cfg.session.default_persona_id
            existing_p = await bot._persona_store.get_persona(default_pid)
            if existing_p is not None:
                await bot._persona_store.update_persona(
                    default_pid,
                    system_prompt=persona_text,
                    begin_dialogs=existing_p.begin_dialogs,
                    custom_error_message=existing_p.custom_error_message,
                    now=int(clock.wall_now()),
                )
            else:
                await bot._persona_store.create_persona(
                    persona_id=default_pid,
                    system_prompt=persona_text,
                    now=int(clock.wall_now()),
                )

        # Hydrate allowed baseline strictly < resolved_start (zero future events).
        _hydrate_baseline_into_replay_db(
            dataset_db_path=dataset_db_path,
            replay_db_path=replay_db_path,
            mode=mode,
            slice_start_ts=resolved_start,
        )

        # Group events per group_id while keeping global chronological order.
        events_by_group: dict[str, list[DatasetEvent]] = {
            gid: [] for gid in selected_groups
        }
        for ev in events:
            events_by_group[ev.group_id].append(ev)

        group_states: dict[str, GroupDESState] = {
            gid: GroupDESState(group_id=gid, events=ev_list)
            for gid, ev_list in events_by_group.items()
        }

        (
            debounce_enabled,
            cfg_fast,
            cfg_slow,
            cfg_cold,
            max_batch_messages,
        ) = bot._resolve_director_lane_windows()

        boundaries = (
            build_nightly_boundaries(
                start_ts=resolved_start,
                end_ts=resolved_end,
                tz_name=replay_cfg.session.timezone,
                reset_hhmm=replay_cfg.sleep.nightly_context_reset_time,
                diary_hour=replay_cfg.diary.settle_hour,
                diary_minute=replay_cfg.diary.settle_minute,
            )
            if include_nightly
            else []
        )
        boundary_idx = 0

        media_db_ids: set[int] = set()

        async def _ingest_event(ev: DatasetEvent) -> InboundMessage:
            nonlocal processed_events
            assert bot is not None and bot._message_store is not None
            try:
                parsed_media = json.loads(ev.media_json) if ev.media_json else None
            except ValueError:
                parsed_media = None
            has_media = isinstance(parsed_media, list) and len(parsed_media) > 0
            db_id = await bot._message_store.append_message(
                group_id=ev.group_id,
                user_id=ev.user_id,
                sender_name=ev.sender_name,
                role="user",
                content=ev.content,
                created_at=ev.created_at,
                platform_message_id=ev.platform_message_id,
                reply_to_message_id=ev.reply_to_message_id,
                media=parsed_media if has_media else None,
                is_dry_run=False,
            )
            if has_media:
                media_db_ids.add(db_id)
            processed_events += 1
            with clock.scoped(float(ev.created_at)):
                # Synchronously persist L0 protocol is_robot flag (deterministic).
                uid = str(ev.user_id or "").strip()
                hit, cached_is_robot = adapter.get_cached_member_is_robot(
                    ev.group_id, uid
                )
                if (
                    hit
                    and cached_is_robot is True
                    and uid
                    and uid != bot_self_id
                    and not replay_cfg.access.is_owner(uid)
                    and bot._memory_store is not None
                    and uid not in bot._robot_probe_persisted
                ):
                    await bot._memory_store.set_user_bot_status(
                        uid,
                        is_bot=True,
                        reason="QQ官方机器人(协议is_robot=true)",
                        respect_lock=True,
                        now=ev.created_at,
                    )
                    bot._robot_probe_persisted.add(uid)
                # Clear unanswered backoff when a non-bot user addresses Bot.
                if bot._gate is not None and ev.is_mentioned_bot:
                    sender_is_bot = False
                    if uid and bot._memory_store is not None:
                        sender_is_bot = (
                            await bot._memory_store.get_user_bot_flags([uid])
                        ).get(uid, False)
                    if not sender_is_bot:
                        bot._gate.record_group_engagement(ev.group_id)
            return InboundMessage(
                db_id=db_id,
                message_id=ev.platform_message_id or str(db_id),
                self_id=bot_self_id,
                group_id=ev.group_id,
                user_id=ev.user_id,
                sender_name=ev.sender_name,
                content=ev.content,
                is_mentioned_bot=ev.is_mentioned_bot,
                starts_with_at_other=ev.starts_with_at_other,
                timestamp=ev.created_at,
                reply_to_message_id=ev.reply_to_message_id,
                is_pure_sticker=ev.is_pure_sticker,
            )

        async def _run_nightly_boundary(boundary: NightlyBoundary) -> None:
            assert bot is not None
            clock.advance_to(boundary.timestamp)
            with clock.scoped(boundary.timestamp):
                if boundary.kind == "nightly_reset":
                    for st in group_states.values():
                        st.held_wait_batch = ()
                        st.wait_timeout_at = None
                    await bot.run_nightly_context_reset_once(
                        now_ts=int(boundary.timestamp),
                        force=False,
                    )
                    await bot.drain_consolidator()
                else:
                    await bot.drain_consolidator()
                    if bot.profile_synthesizer is not None:
                        await bot.profile_synthesizer.run_once(force=False)
                    if bot.diary_manager is not None:
                        await bot.diary_manager.run_once(now_ts=int(boundary.timestamp))

        async def _execute_batch(
            gid: str,
            batch: tuple[InboundMessage, ...],
            wait_context: str | None,
            exec_ts: float,
            enqueued_fast_cont: bool | None = None,
        ) -> BatchExecutionResult:
            nonlocal total_batches
            assert bot is not None
            await rate_limiter.acquire()
            stage_flags: dict[str, bool] = {}
            t0 = time.monotonic()
            with clock.scoped(exec_ts):
                should_hold = await bot.process_director_batch(
                    gid,
                    batch,
                    wait_context=wait_context,
                    stage_flags_out=stage_flags,
                    enqueued_fast_cont=enqueued_fast_cont,
                )
                await bot.drain_consolidator()
            wall_lat = max(0.0, time.monotonic() - t0)
            total_batches += 1
            if total_batches % 10 == 0:
                meta["processed_events"] = processed_events
                meta["total_batches"] = total_batches
                meta["wall_elapsed_sec"] = round(time.monotonic() - wall_started, 3)
                _atomic_write_json(meta_path, meta)
            return BatchExecutionResult(
                should_hold=bool(should_hold),
                ran_director=bool(stage_flags.get("director", False)),
                ran_speaker=bool(stage_flags.get("speaker", False)),
                had_media=any(m.db_id in media_db_ids for m in batch),
                wall_latency_sec=wall_lat,
            )

        # Global chronological DES coordinator across all selected groups.
        # Within each group, execution is strictly serial; across groups, up to
        # ``group_parallelism`` ready dispatches at the same horizon can run
        # concurrently, synchronized at every nightly virtual boundary.
        max_par = max(1, int(group_parallelism))

        while True:
            # Find the earliest next action across all active groups.
            candidates: list[
                tuple[float, str, Literal["ingest", "dispatch", "timeout"]]
            ] = []
            for gid in selected_groups:
                st = group_states[gid]
                nxt = st.next_action()
                if nxt is not None:
                    candidates.append((nxt[0], gid, nxt[1]))

            if not candidates:
                # Fire any remaining nightly boundaries up to resolved_end.
                while boundary_idx < len(boundaries):
                    await _run_nightly_boundary(boundaries[boundary_idx])
                    boundary_idx += 1
                break

            candidates.sort(key=lambda item: (item[0], item[1]))
            earliest_ts = candidates[0][0]

            # Fire all nightly boundaries due at or before earliest_ts.
            while (
                boundary_idx < len(boundaries)
                and boundaries[boundary_idx].timestamp <= earliest_ts
            ):
                await _run_nightly_boundary(boundaries[boundary_idx])
                boundary_idx += 1

            # Process all immediate ingests at or before earliest_ts first.
            ingested_any = False
            for act_ts, gid, kind in candidates:
                if act_ts > earliest_ts:
                    break
                if kind == "ingest":
                    st = group_states[gid]
                    ev = st.events[st.cursor]
                    st.cursor += 1
                    inbound = await _ingest_event(ev)
                    arr_ts = float(ev.created_at)
                    with clock.scoped(arr_ts):
                        if bot._gate is not None and bot._gate.is_fast_continuation(
                            gid,
                            inbound.user_id,
                            now=arr_ts,
                            post_reply_fast_messages=(
                                replay_cfg.director.post_reply_fast_messages
                            ),
                        ):
                            st.pending_fast_cont_ids.add(int(inbound.db_id))
                        incoming_lane, cold_block_end = bot._classify_director_lane(
                            inbound, now=arr_ts
                        )
                        if bot._gate is not None:
                            bot._gate.note_group_inbound(gid)
                    was_empty = not st.pending
                    st.pending.append(inbound)
                    (
                        st.lane,
                        st.first_arrival,
                        st.deadline,
                        st.max_deadline,
                    ) = advance_director_deadline(
                        arr_ts=arr_ts,
                        incoming_lane=incoming_lane,
                        cold_block_end=cold_block_end,
                        pending_count_after_append=len(st.pending),
                        cur_lane=None if was_empty else st.lane,
                        cur_first_arrival=None if was_empty else st.first_arrival,
                        cur_deadline=None if was_empty else st.deadline,
                        cur_max_deadline=None if was_empty else st.max_deadline,
                        cfg_fast=cfg_fast,
                        cfg_slow=cfg_slow,
                        cfg_cold=cfg_cold,
                        max_batch_messages=max_batch_messages,
                        debounce_enabled=debounce_enabled,
                    )
                    st.wait_timeout_at = None
                    ingested_any = True

            if ingested_any:
                continue

            # Collect up to max_par ready dispatch/timeout actions before next boundary.
            next_boundary_ts = (
                boundaries[boundary_idx].timestamp
                if boundary_idx < len(boundaries)
                else float("inf")
            )
            ready_to_run: list[
                tuple[
                    str,
                    tuple[InboundMessage, ...],
                    str | None,
                    float,
                    bool | None,
                ]
            ] = []
            for act_ts, gid, kind in candidates:
                if len(ready_to_run) >= max_par:
                    break
                if kind == "ingest":
                    continue
                if len(ready_to_run) > 0 and act_ts > earliest_ts:
                    # Only parallelize groups ready at the exact same virtual timestamp
                    # so global chronological order remains strictly deterministic.
                    break
                if act_ts > next_boundary_ts:
                    break
                st = group_states[gid]
                if kind == "dispatch":
                    incoming = tuple(st.pending)
                    st.pending.clear()
                    enq_fast_ids = set(st.pending_fast_cont_ids)
                    st.pending_fast_cont_ids.clear()
                    st.first_arrival = None
                    st.deadline = None
                    st.max_deadline = None
                    st.lane = "slow"
                    if st.held_wait_batch:
                        batch = _merge_inbound_batches(st.held_wait_batch, incoming)
                        st.held_wait_batch = ()
                        st.wait_timeout_at = None
                        wctx: str | None = "resumed"
                    else:
                        batch = incoming
                        wctx = None
                    enq_fast_cont: bool | None = any(
                        int(m.db_id) in enq_fast_ids for m in batch
                    )
                else:
                    batch = st.held_wait_batch
                    st.held_wait_batch = ()
                    st.wait_timeout_at = None
                    wctx = "timeout"
                    enq_fast_cont = None
                ready_to_run.append((gid, batch, wctx, act_ts, enq_fast_cont))

            if not ready_to_run:
                continue

            clock.advance_to(max(item[3] for item in ready_to_run))
            results = await asyncio.gather(
                *(
                    _execute_batch(gid, batch, wctx, act_ts, enq_fast_cont)
                    for gid, batch, wctx, act_ts, enq_fast_cont in ready_to_run
                )
            )
            for (gid, batch, wctx, act_ts, _enq_fc), res in zip(
                ready_to_run, results, strict=True
            ):
                st = group_states[gid]
                st.worker_free_at = act_ts + latency_model.compute(res)
                if res.should_hold and wctx is None:
                    st.held_wait_batch = batch
                    st.wait_timeout_at = st.worker_free_at + _DIRECTOR_WAIT_TIMEOUT_SEC

        # Final drain and flush before computing KPIs.
        await bot.drain_consolidator()
        if bot._model_call_store is not None:
            bot._model_call_store.flush()
        await bot.close()
        bot = None
        await db.close()

        kpis = compute_run_kpis(
            replay_db_path,
            total_batches=total_batches,
            slice_start_ts=resolved_start,
        )
        meta["status"] = "completed"
        meta["finished_at"] = int(time.time())
        meta["processed_events"] = processed_events
        meta["total_batches"] = total_batches
        meta["wall_elapsed_sec"] = round(time.monotonic() - wall_started, 3)
        meta["kpis"] = kpis
        _atomic_write_json(meta_path, meta)
        return meta
    except asyncio.CancelledError:
        meta["status"] = "cancelled"
        meta["finished_at"] = int(time.time())
        meta["processed_events"] = processed_events
        meta["total_batches"] = total_batches
        meta["wall_elapsed_sec"] = round(time.monotonic() - wall_started, 3)
        _atomic_write_json(meta_path, meta)
        raise
    except Exception as exc:
        meta["status"] = "failed"
        meta["finished_at"] = int(time.time())
        meta["processed_events"] = processed_events
        meta["total_batches"] = total_batches
        meta["wall_elapsed_sec"] = round(time.monotonic() - wall_started, 3)
        meta["error"] = f"{type(exc).__name__}: {exc}"
        _atomic_write_json(meta_path, meta)
        raise
    finally:
        if bot is not None:
            with contextlib.suppress(Exception):
                await bot.close()
        with contextlib.suppress(Exception):
            await db.close()


# ---------------------------------------------------------------------------
# Discovery / inspection helpers (reusable by WebUI)
# ---------------------------------------------------------------------------


def list_datasets(eval_dir: Path = _DEFAULT_EVAL_DIR) -> list[dict[str, Any]]:
    """Return all exported dataset manifests under ``<eval_dir>/datasets``."""
    root = Path(eval_dir) / "datasets"
    if not root.exists() or not root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if not EVAL_ID_RE.fullmatch(child.name):
            continue
        manifest_path = child / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            data.setdefault("dataset_id", child.name)
            items.append(data)
    items.sort(key=lambda d: int(d.get("created_at") or 0), reverse=True)
    return items


def list_runs(eval_dir: Path = _DEFAULT_EVAL_DIR) -> list[dict[str, Any]]:
    """Return all replay run metadata records under ``<eval_dir>/runs``."""
    root = Path(eval_dir) / "runs"
    if not root.exists() or not root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if not EVAL_ID_RE.fullmatch(child.name):
            continue
        meta_path = child / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            data.setdefault("run_id", child.name)
            items.append(data)
    items.sort(key=lambda d: int(d.get("started_at") or 0), reverse=True)
    return items


def inspect_run(
    run_id: str,
    *,
    eval_dir: Path = _DEFAULT_EVAL_DIR,
) -> dict[str, Any]:
    """Read and return ``meta.json`` for ``run_id``."""
    run_dir = resolve_eval_subdir(eval_dir, "runs", run_id)
    meta_path = run_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Run metadata not found: {meta_path}")
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Corrupt run metadata in {meta_path}")
    return data


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_groups_arg(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items or None


def build_cli_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``python -m spectra.eval_replay``."""
    parser = argparse.ArgumentParser(
        prog="python -m spectra.eval_replay",
        description=(
            "Spectra-bot offline evaluation dataset exporter and DES replay engine."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # export-dataset
    p_exp = sub.add_parser("export-dataset", help="Export an immutable dataset bundle.")
    p_exp.add_argument("--source-db", type=Path, required=True)
    p_exp.add_argument("--dataset-id", required=True)
    p_exp.add_argument("--eval-dir", type=Path, default=_DEFAULT_EVAL_DIR)
    p_exp.add_argument("--start", default=None, help="Start ISO datetime or epoch sec.")
    p_exp.add_argument("--end", default=None, help="End ISO datetime or epoch sec.")
    p_exp.add_argument("--groups", default=None, help="Comma-separated group IDs.")
    p_exp.add_argument("--media-cache-dir", type=Path, default=None)
    p_exp.add_argument("--overwrite", action="store_true")

    # run
    p_run = sub.add_parser("run", help="Run deterministic offline DES replay.")
    p_run.add_argument("--dataset-id", required=True)
    p_run.add_argument("--run-id", required=True)
    p_run.add_argument("--config", type=Path, required=True)
    p_run.add_argument("--eval-dir", type=Path, default=_DEFAULT_EVAL_DIR)
    p_run.add_argument("--start", default=None)
    p_run.add_argument("--end", default=None)
    p_run.add_argument("--mode", choices=("cold", "warm"), default="cold")
    p_run.add_argument("--persona-file", type=Path, default=None)
    p_run.add_argument("--groups", default=None)
    p_run.add_argument("--latency-vision", type=float, default=0.0)
    p_run.add_argument("--latency-director", type=float, default=2.5)
    p_run.add_argument("--latency-speaker", type=float, default=4.0)
    p_run.add_argument(
        "--include-nightly",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p_run.add_argument(
        "--group-parallelism",
        type=int,
        default=2,
        help=(
            "Max concurrent groups dispatched at the same virtual timestamp "
            "(strict global chronological order is preserved across timestamps)."
        ),
    )
    p_run.add_argument("--rpm-limit", type=int, default=0)
    p_run.add_argument("--overwrite", action="store_true")

    # list-datasets
    p_ld = sub.add_parser("list-datasets", help="List exported datasets.")
    p_ld.add_argument("--eval-dir", type=Path, default=_DEFAULT_EVAL_DIR)

    # list-runs
    p_lr = sub.add_parser("list-runs", help="List replay runs.")
    p_lr.add_argument("--eval-dir", type=Path, default=_DEFAULT_EVAL_DIR)

    # inspect-run
    p_ir = sub.add_parser("inspect-run", help="Inspect one replay run scorecard.")
    p_ir.add_argument("--run-id", required=True)
    p_ir.add_argument("--eval-dir", type=Path, default=_DEFAULT_EVAL_DIR)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "export-dataset":
        manifest = export_dataset(
            source_db=args.source_db,
            dataset_id=args.dataset_id,
            eval_dir=args.eval_dir,
            start_ts=parse_timestamp_arg(args.start) if args.start else None,
            end_ts=parse_timestamp_arg(args.end) if args.end else None,
            groups=_parse_groups_arg(args.groups),
            media_cache_dir=args.media_cache_dir,
            overwrite=bool(args.overwrite),
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    if args.command == "run":
        cfg = load_config(args.config)
        tz = ZoneInfo(cfg.session.timezone)
        meta = asyncio.run(
            run_replay(
                dataset_id=args.dataset_id,
                run_id=args.run_id,
                config=cfg,
                eval_dir=args.eval_dir,
                start_ts=parse_timestamp_arg(args.start, tz=tz) if args.start else None,
                end_ts=parse_timestamp_arg(args.end, tz=tz) if args.end else None,
                mode=args.mode,
                persona_file=args.persona_file,
                groups=_parse_groups_arg(args.groups),
                latency_vision=args.latency_vision,
                latency_director=args.latency_director,
                latency_speaker=args.latency_speaker,
                include_nightly=bool(args.include_nightly),
                group_parallelism=args.group_parallelism,
                rpm_limit=args.rpm_limit,
                overwrite=bool(args.overwrite),
            )
        )
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0

    if args.command == "list-datasets":
        print(json.dumps(list_datasets(args.eval_dir), ensure_ascii=False, indent=2))
        return 0

    if args.command == "list-runs":
        print(json.dumps(list_runs(args.eval_dir), ensure_ascii=False, indent=2))
        return 0

    if args.command == "inspect-run":
        print(
            json.dumps(
                inspect_run(args.run_id, eval_dir=args.eval_dir),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
