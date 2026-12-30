"""Multi-session weighted supervisor diary kernel, store, and recall tool."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

import aiosqlite

from spectra.config import (
    DEFAULT_DIARY_JEV_WORTH_FALSE,
    DEFAULT_DIARY_JEV_WORTH_INSTRUCTIONS,
    DEFAULT_DIARY_JEV_WORTH_TRUE,
    DEFAULT_DIARY_SUBAGENT_SESSION_PROMPT,
    DEFAULT_DIARY_SUPERVISOR_SUMMARY_PROMPT,
    AppConfig,
    render_bot_identity_placeholders,
)
from spectra.db import Database
from spectra.jev import JevClient
from spectra.llm import LLMClient, ToolSpec
from spectra.memory import MemoryStore
from spectra.messages import (
    MessageRecord,
    MessageStore,
    _row_to_record,
    render_assistant_history,
)
from spectra.model_transport import model_call_scope
from spectra.napcat import NapCatAdapter
from spectra.owner_channel import OwnerChannel
from spectra.owner_identity import (
    OwnerIdentity,
    OwnerIdentityCache,
    format_owner_identity_anchor,
)
from spectra.personas import PersonaStore

logger = logging.getLogger(__name__)

DiaryTier = Literal["normal", "important", "heart"]
_VALID_TIERS: frozenset[str] = frozenset({"normal", "important", "heart"})
_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS diary_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS session_diaries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        diary_date TEXT NOT NULL,
        session_key TEXT NOT NULL,
        group_id TEXT,
        user_id TEXT NOT NULL,
        user_msg_count INTEGER NOT NULL,
        bot_msg_count INTEGER NOT NULL,
        worth_score REAL NOT NULL,
        weight REAL NOT NULL,
        mood TEXT NOT NULL,
        summary TEXT NOT NULL,
        highlights_json TEXT NOT NULL,
        unspoken_thought TEXT NOT NULL,
        owner_watch_item TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        UNIQUE(diary_date, session_key)
    );
    CREATE INDEX IF NOT EXISTS idx_session_diaries_date_weight
        ON session_diaries (diary_date, weight DESC);
    CREATE TABLE IF NOT EXISTS daily_diaries (
        diary_date TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        mood TEXT NOT NULL,
        tier TEXT NOT NULL CHECK (tier IN ('normal', 'important', 'heart')),
        public_diary TEXT NOT NULL,
        private_diary TEXT NOT NULL,
        owner_brief TEXT NOT NULL,
        session_count INTEGER NOT NULL DEFAULT 0,
        brief_pushed_at INTEGER NOT NULL DEFAULT 0,
        signature_text TEXT NOT NULL DEFAULT '',
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
    );
    """,
)

_SESSION_COLUMNS = (
    "id, diary_date, session_key, group_id, user_id, user_msg_count, "
    "bot_msg_count, worth_score, weight, mood, summary, highlights_json, "
    "unspoken_thought, owner_watch_item, created_at"
)
_DAILY_COLUMNS = (
    "diary_date, title, mood, tier, public_diary, private_diary, owner_brief, "
    "session_count, brief_pushed_at, signature_text, created_at, updated_at"
)


@dataclass(slots=True, frozen=True)
class SessionDiaryRecord:
    """Immutable row from the ``session_diaries`` table."""

    id: int
    diary_date: str
    session_key: str
    group_id: str | None
    user_id: str
    user_msg_count: int
    bot_msg_count: int
    worth_score: float
    weight: float
    mood: str
    summary: str
    highlights: tuple[str, ...]
    unspoken_thought: str
    owner_watch_item: str
    created_at: int


@dataclass(slots=True, frozen=True)
class DailyDiaryRecord:
    """Immutable row from the ``daily_diaries`` table."""

    diary_date: str
    title: str
    mood: str
    tier: DiaryTier
    public_diary: str
    private_diary: str
    owner_brief: str
    session_count: int
    brief_pushed_at: int
    signature_text: str
    created_at: int
    updated_at: int


def diary_date_for_dt(dt: datetime, settle_hour: int, settle_minute: int) -> str:
    """Return the ``YYYY-MM-DD`` diary day owning ``dt`` under the settle cutoff."""
    if (dt.hour, dt.minute) < (settle_hour, settle_minute):
        return (dt.date() - timedelta(days=1)).isoformat()
    return dt.date().isoformat()


def diary_window_bounds(
    diary_date: str,
    *,
    tz: ZoneInfo,
    settle_hour: int,
    settle_minute: int,
) -> tuple[int, int]:
    """Return half-open Unix timestamps ``[start_ts, end_ts)`` for ``diary_date``."""
    d0 = date.fromisoformat(diary_date)
    d1 = d0 + timedelta(days=1)
    t0 = datetime(d0.year, d0.month, d0.day, settle_hour, settle_minute, tzinfo=tz)
    t1 = datetime(d1.year, d1.month, d1.day, settle_hour, settle_minute, tzinfo=tz)
    return int(t0.timestamp()), int(t1.timestamp())


def _sample_uniform(items: Sequence[MessageRecord], limit: int) -> list[MessageRecord]:
    n = len(items)
    if n <= limit:
        return list(items)
    if limit <= 1:
        return [items[0]]
    return [items[round(i * (n - 1) / (limit - 1))] for i in range(limit)]


def build_hourly_digest(
    records: Sequence[MessageRecord],
    *,
    bot_name: str,
    tz: ZoneInfo,
    samples_per_hour: int,
    max_chars: int,
    owner_qq: str = "",
) -> str:
    """Build an hourly bucketed, uniformly sampled digest truncated to ``max_chars``."""
    if not records or max_chars <= 0:
        return ""
    norm_owner_qq = str(owner_qq or "").strip()
    buckets: dict[tuple[date, int], list[MessageRecord]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: (r.created_at, r.id)):
        dt = datetime.fromtimestamp(rec.created_at, tz=tz)
        buckets[(dt.date(), dt.hour)].append(rec)

    selected: list[MessageRecord] = []
    for key in sorted(buckets):
        b = buckets[key]
        bots = [r for r in b if r.role == "assistant"]
        users = _sample_uniform(
            [r for r in b if r.role == "user"], max(1, samples_per_hour)
        )
        selected.extend(sorted([*bots, *users], key=lambda r: (r.created_at, r.id)))

    lines: list[str] = []
    for rec in selected:
        raw_text = (
            render_assistant_history(rec.content, rec.media)
            if rec.role == "assistant"
            else rec.content
        )
        text = " ".join(raw_text.splitlines()).strip()
        if not text:
            continue
        dt = datetime.fromtimestamp(rec.created_at, tz=tz)
        if rec.role == "assistant":
            self_label = bot_name.strip() or rec.sender_name.strip() or "Spectra"
            who = f"{self_label}(你)"
        else:
            who = rec.sender_name.strip() or rec.user_id
            if norm_owner_qq and str(rec.user_id).strip() == norm_owner_qq:
                who = f"[主人] {who}"
        lines.append(f"[{dt.strftime('%H:%M')} {who}]: {text}")

    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined
    return (
        joined[:max_chars] if max_chars <= 1 else joined[: max_chars - 1].rstrip() + "…"
    )


_SUBAGENT_JSON_KEYS = (
    "mood",
    "summary",
    "highlights",
    "unspoken_thought",
    "owner_watch_item",
)


def _strip_json_fence(raw: str) -> str:
    text = raw.strip()
    m = _JSON_FENCE_RE.match(text)
    return m.group(1).strip() if m is not None else text


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    text = _strip_json_fence(raw)
    if not text:
        return None
    for chunk in (text, text[text.find("{") : text.rfind("}") + 1]):
        if not chunk.startswith("{"):
            continue
        try:
            parsed = json.loads(chunk)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _extract_loose_subagent_json(raw: str) -> dict[str, Any] | None:
    """Best-effort extraction when unescaped quotes break strict ``json.loads``."""
    text = _strip_json_fence(raw)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    body = text[start : end + 1]
    key_alt = "|".join(_SUBAGENT_JSON_KEYS)
    result: dict[str, Any] = {}
    for key in ("mood", "summary", "unspoken_thought", "owner_watch_item"):
        pat = re.compile(
            rf'"{key}"\s*:\s*"(.*?)"\s*(?=,\s*"(?:{key_alt})"\s*:|\s*\}})',
            re.DOTALL,
        )
        m = pat.search(body)
        if m is not None:
            result[key] = m.group(1).replace('\\"', '"').replace("\\n", "\n").strip()
    hl_pat = re.compile(
        rf'"highlights"\s*:\s*\[(.*?)\]\s*(?=,\s*"(?:{key_alt})"\s*:|\s*\}})',
        re.DOTALL,
    )
    hl_m = hl_pat.search(body)
    if hl_m is not None:
        raw_arr = hl_m.group(1).strip()
        if raw_arr:
            try:
                parsed_arr = json.loads(f"[{raw_arr}]")
                if isinstance(parsed_arr, list):
                    result["highlights"] = parsed_arr
            except json.JSONDecodeError:
                parts = re.split(r'"\s*,\s*"', raw_arr.strip().strip('"'))
                result["highlights"] = [
                    p.replace('\\"', '"').strip() for p in parts if p.strip()
                ]
    return result if result.get("summary") else None


def _looks_like_broken_json(raw: str) -> bool:
    text = _strip_json_fence(raw)
    if "{" not in text:
        return False
    return text.startswith("{") or any(f'"{k}"' in text for k in _SUBAGENT_JSON_KEYS)


def _clean_str(value: Any, default: str = "") -> str:
    return default if value is None else (str(value).strip() or default)


def _clean_highlights(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        return ()
    return tuple(str(x).strip() for x in value if str(x).strip())[:8]


def _row_to_session(row: aiosqlite.Row) -> SessionDiaryRecord:
    try:
        raw_hl = json.loads(str(row["highlights_json"]))
    except Exception:
        raw_hl = []
    return SessionDiaryRecord(
        id=int(row["id"]),
        diary_date=str(row["diary_date"]),
        session_key=str(row["session_key"]),
        group_id=row["group_id"],
        user_id=str(row["user_id"]),
        user_msg_count=int(row["user_msg_count"]),
        bot_msg_count=int(row["bot_msg_count"]),
        worth_score=float(row["worth_score"]),
        weight=float(row["weight"]),
        mood=str(row["mood"]),
        summary=str(row["summary"]),
        highlights=_clean_highlights(raw_hl),
        unspoken_thought=str(row["unspoken_thought"]),
        owner_watch_item=str(row["owner_watch_item"]),
        created_at=int(row["created_at"]),
    )


def _row_to_daily(row: aiosqlite.Row) -> DailyDiaryRecord:
    raw_tier = str(row["tier"])
    tier: DiaryTier = raw_tier if raw_tier in _VALID_TIERS else "normal"  # type: ignore[assignment]
    return DailyDiaryRecord(
        diary_date=str(row["diary_date"]),
        title=str(row["title"]),
        mood=str(row["mood"]),
        tier=tier,
        public_diary=str(row["public_diary"]),
        private_diary=str(row["private_diary"]),
        owner_brief=str(row["owner_brief"]),
        session_count=int(row["session_count"]),
        brief_pushed_at=int(row["brief_pushed_at"]),
        signature_text=str(row["signature_text"]),
        created_at=int(row["created_at"]),
        updated_at=int(row["updated_at"]),
    )


class DiaryStore:
    """SQLite store for session notes, daily diaries, and fuzzy recall blocks."""

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        *,
        wall_clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self._db = db
        self._config = config
        self._wall_clock_fn = wall_clock_fn

    def _tz(self) -> ZoneInfo:
        return ZoneInfo(self._config.session.timezone)

    async def init(self) -> None:
        """Apply diary migrations and record ``started_date`` on first startup."""
        await self._db.migrate("diary", _MIGRATIONS)
        now_dt = datetime.fromtimestamp(self._wall_clock_fn(), tz=self._tz())
        started = diary_date_for_dt(
            now_dt, self._config.diary.settle_hour, self._config.diary.settle_minute
        )
        await self._db.execute(
            "INSERT OR IGNORE INTO diary_meta (key, value) VALUES ('started_date', ?)",
            (started,),
        )

    async def get_meta(self, key: str) -> str | None:
        row = await self._db.fetchone(
            "SELECT value FROM diary_meta WHERE key = ?", (key,)
        )
        return str(row["value"]) if row is not None else None

    async def set_meta(self, key: str, value: str) -> None:
        await self._db.execute(
            "INSERT INTO diary_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    async def get_started_date(self) -> str | None:
        return await self.get_meta("started_date")

    async def get_empty_dates(self) -> set[str]:
        raw = await self.get_meta("empty_dates_json")
        if not raw:
            return set()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return set()
        return (
            {str(d) for d in parsed if isinstance(d, str)}
            if isinstance(parsed, list)
            else set()
        )

    async def mark_empty_date(self, diary_date: str) -> None:
        dates = await self.get_empty_dates()
        if diary_date not in dates:
            dates.add(diary_date)
            await self.set_meta(
                "empty_dates_json", json.dumps(sorted(dates)[-90:], ensure_ascii=False)
            )

    async def upsert_session_diary(self, **kw: Any) -> SessionDiaryRecord:
        ts = (
            int(self._wall_clock_fn())
            if kw.get("created_at") is None
            else int(kw["created_at"])
        )
        hl_json = json.dumps(list(kw["highlights"]), ensure_ascii=False)
        params = (
            kw["diary_date"],
            kw["session_key"],
            kw["group_id"],
            str(kw["user_id"]),
            int(kw["user_msg_count"]),
            int(kw["bot_msg_count"]),
            float(kw["worth_score"]),
            float(kw["weight"]),
            kw["mood"],
            kw["summary"],
            hl_json,
            kw["unspoken_thought"],
            kw["owner_watch_item"],
            ts,
        )
        await self._db.execute(
            "INSERT INTO session_diaries (diary_date, session_key, group_id, user_id, "
            "user_msg_count, bot_msg_count, worth_score, weight, mood, summary, "
            "highlights_json, unspoken_thought, owner_watch_item, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(diary_date, session_key) DO UPDATE SET "
            "group_id=excluded.group_id, user_id=excluded.user_id, "
            "user_msg_count=excluded.user_msg_count, "
            "bot_msg_count=excluded.bot_msg_count, worth_score=excluded.worth_score, "
            "weight=excluded.weight, mood=excluded.mood, summary=excluded.summary, "
            "highlights_json=excluded.highlights_json, "
            "unspoken_thought=excluded.unspoken_thought, "
            "owner_watch_item=excluded.owner_watch_item, "
            "created_at=excluded.created_at",
            params,
        )
        row = await self._db.fetchone(
            f"SELECT {_SESSION_COLUMNS} FROM session_diaries "
            "WHERE diary_date = ? AND session_key = ?",
            (kw["diary_date"], kw["session_key"]),
        )
        assert row is not None
        return _row_to_session(row)

    async def get_session_diaries(self, diary_date: str) -> list[SessionDiaryRecord]:
        rows = await self._db.fetchall(
            f"SELECT {_SESSION_COLUMNS} FROM session_diaries "
            "WHERE diary_date = ? ORDER BY weight DESC, id ASC",
            (diary_date,),
        )
        return [_row_to_session(row) for row in rows]

    async def upsert_daily_diary(
        self,
        *,
        diary_date: str,
        title: str,
        mood: str,
        tier: DiaryTier,
        public_diary: str,
        private_diary: str,
        owner_brief: str,
        session_count: int,
        now_ts: int | None = None,
    ) -> DailyDiaryRecord:
        ts = int(self._wall_clock_fn()) if now_ts is None else int(now_ts)
        safe_tier: DiaryTier = tier if tier in _VALID_TIERS else "normal"
        await self._db.execute(
            "INSERT INTO daily_diaries (diary_date, title, mood, tier, public_diary, "
            "private_diary, owner_brief, session_count, brief_pushed_at, "
            "signature_text, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, '', ?, ?) "
            "ON CONFLICT(diary_date) DO UPDATE SET title=excluded.title, "
            "mood=excluded.mood, tier=excluded.tier, "
            "public_diary=excluded.public_diary, private_diary=excluded.private_diary, "
            "owner_brief=excluded.owner_brief, session_count=excluded.session_count, "
            "updated_at=excluded.updated_at",
            (
                diary_date,
                title,
                mood,
                safe_tier,
                public_diary,
                private_diary,
                owner_brief,
                int(session_count),
                ts,
                ts,
            ),
        )
        rec = await self.get_daily_diary(diary_date)
        assert rec is not None
        return rec

    async def get_daily_diary(self, diary_date: str) -> DailyDiaryRecord | None:
        row = await self._db.fetchone(
            f"SELECT {_DAILY_COLUMNS} FROM daily_diaries WHERE diary_date = ?",
            (diary_date,),
        )
        return _row_to_daily(row) if row is not None else None

    async def list_recent_daily_diaries(
        self, *, limit: int = 14, before_date: str | None = None
    ) -> list[DailyDiaryRecord]:
        if before_date is not None:
            rows = await self._db.fetchall(
                f"SELECT {_DAILY_COLUMNS} FROM daily_diaries "
                "WHERE diary_date < ? ORDER BY diary_date DESC LIMIT ?",
                (before_date, int(limit)),
            )
        else:
            rows = await self._db.fetchall(
                f"SELECT {_DAILY_COLUMNS} FROM daily_diaries "
                "ORDER BY diary_date DESC LIMIT ?",
                (int(limit),),
            )
        return [_row_to_daily(row) for row in rows]

    async def mark_brief_pushed(self, diary_date: str, pushed_at: int) -> None:
        await self._db.execute(
            "UPDATE daily_diaries SET brief_pushed_at = ?, updated_at = ? "
            "WHERE diary_date = ?",
            (int(pushed_at), int(pushed_at), diary_date),
        )

    async def set_signature_text(
        self, diary_date: str, signature_text: str, *, now_ts: int | None = None
    ) -> None:
        ts = int(self._wall_clock_fn()) if now_ts is None else int(now_ts)
        await self._db.execute(
            "UPDATE daily_diaries SET signature_text = ?, updated_at = ? "
            "WHERE diary_date = ?",
            (signature_text.strip(), ts, diary_date),
        )

    async def render_fuzzy_impression(
        self, *, group_id: str | None, is_owner: bool, today_date: str
    ) -> str:
        """Render a forgetting-curve diary impression respecting privacy rules."""
        today = date.fromisoformat(today_date)
        recall_days = self._config.diary.fuzzy_recall_days
        earliest = (today - timedelta(days=recall_days)).isoformat()
        rows = await self._db.fetchall(
            f"SELECT {_DAILY_COLUMNS} FROM daily_diaries "
            "WHERE diary_date >= ? AND diary_date <= ? ORDER BY diary_date DESC",
            (earliest, today_date),
        )
        if not rows:
            return ""

        allow_private = group_id is None and is_owner
        lines: list[str] = []
        for row in rows:
            rec = _row_to_daily(row)
            days_ago = (today - date.fromisoformat(rec.diary_date)).days
            if days_ago < 0 or days_ago > recall_days:
                continue
            pub_text = rec.public_diary.strip()
            priv_text = rec.private_diary.strip() if allow_private else ""
            if not pub_text and not priv_text:
                continue
            hdr = f"{rec.diary_date}（心情：{rec.mood}）《{rec.title}》"
            if days_ago <= 2:
                if pub_text:
                    entry = f"- {hdr}：{pub_text[:120]}"
                    if priv_text:
                        entry += f"｜私密心事：{priv_text[:100]}"
                else:
                    entry = f"- {hdr}｜私密心事：{priv_text[:100]}"
                lines.append(entry)
            elif days_ago <= 7:
                if rec.tier in ("important", "heart"):
                    entry = f"- {hdr}：{pub_text[:70]}" if pub_text else f"- {hdr}"
                    lines.append(entry)
                else:
                    lines.append(f"- {hdr}")
            elif rec.tier in ("important", "heart"):
                lines.append(f"- {hdr}")

        if not lines:
            return ""
        return (
            "【我这几天的日记印象】\n"
            + "\n".join(lines)
            + "\n（以上是我近几天的大致印象，想细看某天调用 read_diary。）"
        )


def build_read_diary_tool(
    store: DiaryStore, *, group_id: str | None, is_owner: bool
) -> ToolSpec:
    """Build a privacy-isolated ``read_diary`` :class:`ToolSpec`."""
    allow_private = group_id is None and is_owner

    async def _read_diary(date: Any = "", **_ignored: Any) -> str:
        target = str(date or "").strip()
        if not target:
            diaries = await store.list_recent_daily_diaries(limit=14)
            items = [
                {
                    "diary_date": d.diary_date,
                    "title": d.title,
                    "mood": d.mood,
                    "tier": d.tier,
                }
                for d in diaries
            ]
            return json.dumps({"recent_diaries": items}, ensure_ascii=False)

        rec = await store.get_daily_diary(target)
        if rec is None:
            return json.dumps(
                {"found": False, "diary_date": target}, ensure_ascii=False
            )
        res: dict[str, Any] = {
            "found": True,
            "diary_date": rec.diary_date,
            "title": rec.title,
            "mood": rec.mood,
            "tier": rec.tier,
            "public_diary": rec.public_diary,
        }
        if allow_private:
            res["private_diary"] = rec.private_diary
        return json.dumps(res, ensure_ascii=False)

    return ToolSpec(
        name="read_diary",
        description=(
            "翻看自己写过的每日日记。date 留空返回近期目录，传入 YYYY-MM-DD 返回正文。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "要查阅的日记日期（YYYY-MM-DD），留空列出近期目录。",
                }
            },
            "additionalProperties": False,
        },
        handler=_read_diary,
    )


class DiaryManager:
    """Orchestrates two-stage weighted diary generation, catch-up, and owner brief."""

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        *,
        diary_store: DiaryStore,
        message_store: MessageStore,
        persona_store: PersonaStore,
        llm_client: LLMClient,
        memory_store: MemoryStore | None = None,
        jev_client: JevClient | None = None,
        adapter: NapCatAdapter | None = None,
        owner_channel: OwnerChannel | None = None,
        on_daily_diary_created: Callable[[DailyDiaryRecord], Awaitable[None]]
        | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        wall_clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self._db = db
        self._config = config
        self._store = diary_store
        self._message_store = message_store
        self._persona_store = persona_store
        self._llm_client = llm_client
        self._memory_store = memory_store
        self._jev_client = jev_client
        self._adapter = adapter
        self._owner_channel = owner_channel
        self._on_daily_diary_created = on_daily_diary_created
        self._sleep_fn = sleep_fn
        self._wall_clock_fn = wall_clock_fn
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._closed = False
        self._empty_dates_cache: set[str] | None = None
        self._owner_identity_cache = OwnerIdentityCache()
        self._has_media_json_col: bool | None = None

    def invalidate_owner_identity_cache(self) -> None:
        """Invalidate cached owner identity metadata (e.g. after config reload)."""
        self._owner_identity_cache.invalidate()

    def _bot_identity_names(self) -> tuple[str, ...]:
        names = [self._config.napcat.bot_name, *self._config.napcat.bot_aliases]
        return tuple(str(n).strip() for n in names if str(n).strip())

    async def _resolve_owner_identity(self) -> OwnerIdentity:
        return await self._owner_identity_cache.get(
            self._config.access,
            adapter=self._adapter,
            db=self._db,
            excluded_names=self._bot_identity_names(),
        )

    def _tz(self) -> ZoneInfo:
        return ZoneInfo(self._config.session.timezone)

    async def _fetch_window_messages(
        self, start_ts: int, end_ts: int
    ) -> list[MessageRecord]:
        if self._has_media_json_col is None:
            col_rows = await self._db.fetchall("PRAGMA table_info(messages)")
            self._has_media_json_col = any(
                str(r["name"]) == "media_json" for r in col_rows
            )
        media_col = "media_json, " if self._has_media_json_col else ""
        rows = await self._db.fetchall(
            "SELECT id, group_id, user_id, sender_name, role, content, created_at, "
            f"platform_message_id, reply_to_message_id, {media_col}"
            "is_dry_run, recalled "
            "FROM messages "
            "WHERE created_at >= ? AND created_at < ? "
            "AND is_dry_run = 0 AND recalled = 0 "
            "ORDER BY created_at ASC, id ASC",
            (int(start_ts), int(end_ts)),
        )
        return [_row_to_record(r) for r in rows]

    async def _run_subagent(
        self,
        diary_date: str,
        cand: dict[str, Any],
        *,
        worth_score: float,
        weight: float,
        sem: asyncio.Semaphore,
        trace_id: str | None = None,
        owner_identity: OwnerIdentity | None = None,
    ) -> SessionDiaryRecord | None:
        scope_kw: dict[str, Any] = {"session_key": cand["session_key"]}
        if trace_id is not None:
            scope_kw["trace_id"] = trace_id
        with model_call_scope(**scope_kw):
            return await self._run_subagent_body(
                diary_date,
                cand,
                worth_score=worth_score,
                weight=weight,
                sem=sem,
                owner_identity=owner_identity,
            )

    async def _run_subagent_body(
        self,
        diary_date: str,
        cand: dict[str, Any],
        *,
        worth_score: float,
        weight: float,
        sem: asyncio.Semaphore,
        owner_identity: OwnerIdentity | None = None,
    ) -> SessionDiaryRecord | None:
        async with sem:
            gid, uid, skey = cand["group_id"], cand["user_id"], cand["session_key"]
            resolved_owner = (
                owner_identity
                if owner_identity is not None
                else await self._resolve_owner_identity()
            )
            persona = await self._persona_store.resolve_effective_persona(
                group_id=gid,
                user_id=uid,
                default_persona_id=self._config.session.default_persona_id,
            )
            profile = ""
            if self._memory_store is not None and self._config.memory.enabled:
                is_owner_dm = bool(
                    gid is None
                    and resolved_owner.is_configured
                    and uid == resolved_owner.owner_qq
                )
                profile = (
                    await self._memory_store.render_group_profile(gid)
                    if gid is not None
                    else await self._memory_store.render_private_profile(
                        uid,
                        excluded_aliases=self._bot_identity_names(),
                        is_owner=is_owner_dm,
                        owner_name=resolved_owner.display_name if is_owner_dm else "",
                        owner_aliases=resolved_owner.aliases if is_owner_dm else (),
                    )
                ).strip()
            task_prompt = (
                self._config.diary.prompts.subagent_session_prompt.strip()
                or DEFAULT_DIARY_SUBAGENT_SESSION_PROMPT
            )
            rendered_persona = render_bot_identity_placeholders(
                persona.system_prompt.strip(),
                bot_name=self._config.napcat.bot_name,
                bot_aliases=self._config.napcat.bot_aliases,
            )
            sys_parts = [p for p in (rendered_persona, task_prompt) if p]
            scene = "公开群聊" if gid is not None else "私密单聊"
            user_parts = [f"日期：{diary_date}", f"会话类型：{scene}（{skey}）"]
            if resolved_owner.is_configured:
                owner_anchor = format_owner_identity_anchor(
                    resolved_owner,
                    guidance=(
                        "群聊或私聊摘要中标有 `[主人]` 的发言就是主人本人，"
                        "请准确识别主人身份，不要把主人当成陌生群友。\n"
                        "填写 `owner_watch_item` 时必须以「向主人本人汇报」的视角，"
                        "严禁把主人自己的发言或经历写成第三人称陌生人让主人去围观。"
                    ),
                )
                if owner_anchor:
                    user_parts.append(owner_anchor)
            if profile:
                user_parts.append(f"【记忆画像】\n{profile}")
            user_parts.append(f"【今日对话摘要】\n{cand['digest']}")

            with model_call_scope(persona_id=persona.persona_id):
                resp = await self._llm_client.complete(
                    [
                        {"role": "system", "content": "\n\n".join(sys_parts)},
                        {"role": "user", "content": "\n\n".join(user_parts)},
                    ],
                    effort="default",
                    session_key=f"diary-sub:{diary_date}:{skey}",
                    scene="diary_session",
                )
            parsed = _parse_json_object(resp.content)
            if parsed is None:
                parsed = _extract_loose_subagent_json(resp.content)
            if parsed is None and _looks_like_broken_json(resp.content):
                logger.warning(
                    "Diary subagent returned unparseable JSON for %s (%s); dropping.",
                    diary_date,
                    skey,
                )
                return None
            parsed = parsed or {}
            fallback_sum = resp.content.strip()[:260] or "今天在这个会话里聊了一会儿。"
            return await self._store.upsert_session_diary(
                diary_date=diary_date,
                session_key=skey,
                group_id=gid,
                user_id=uid,
                user_msg_count=cand["user_msgs"],
                bot_msg_count=cand["bot_msgs"],
                worth_score=worth_score,
                weight=weight,
                mood=_clean_str(parsed.get("mood"), "平静"),
                summary=_clean_str(parsed.get("summary"), fallback_sum),
                highlights=_clean_highlights(parsed.get("highlights")),
                unspoken_thought=_clean_str(parsed.get("unspoken_thought")),
                owner_watch_item=_clean_str(parsed.get("owner_watch_item")),
            )

    async def _run_supervisor(
        self,
        diary_date: str,
        session_notes: Sequence[SessionDiaryRecord],
        *,
        owner_identity: OwnerIdentity | None = None,
    ) -> DailyDiaryRecord:
        owner_qq = self._config.access.owner_qq.strip()
        resolved_owner = (
            owner_identity
            if owner_identity is not None
            else await self._resolve_owner_identity()
        )
        persona = await self._persona_store.resolve_effective_persona(
            group_id=None,
            user_id="",
            default_persona_id=self._config.session.default_persona_id,
        )
        sup_prompt = (
            self._config.diary.prompts.supervisor_summary_prompt.strip()
            or DEFAULT_DIARY_SUPERVISOR_SUMMARY_PROMPT
        )
        rendered_persona = render_bot_identity_placeholders(
            persona.system_prompt.strip(),
            bot_name=self._config.napcat.bot_name,
            bot_aliases=self._config.napcat.bot_aliases,
        )
        sys_parts = [p for p in (rendered_persona, sup_prompt) if p]
        recent = await self._store.list_recent_daily_diaries(
            limit=3, before_date=diary_date
        )
        sections: list[str] = [f"日期：{diary_date}"]
        if resolved_owner.is_configured:
            owner_anchor = format_owner_identity_anchor(
                resolved_owner,
                guidance=(
                    "`public_diary` 面向公开展示，严禁出现“主人”称呼"
                    "或任何暴露/暗示主人身份的表述，"
                    "提到时只像普通群友一样自然用群昵称；\n"
                    "private_diary 与 owner_brief 是直接写给主人本人看的。"
                    "自然称呼「主人」，或用第二人称「你」；"
                    "早安问候不要直接使用网名、群昵称或别名。"
                    "提到主人自己的经历时，绝不能说「他/她」，"
                    "也不要叫主人去围观自己的事。"
                ),
            )
            if owner_anchor:
                sections.append(owner_anchor)
        if recent:
            recent_lines = [
                f"- {r.diary_date}（心情：{r.mood}）《{r.title}》" for r in recent
            ]
            sections.append("【近几日日记参考】\n" + "\n".join(recent_lines))

        blocks: list[str] = []
        for idx, note in enumerate(session_notes, start=1):
            tag = (
                "[公开群聊]"
                if note.group_id is not None
                else "[私密单聊-严禁写入公开日记]"
            )
            if note.group_id is None and owner_qq and note.user_id == owner_qq:
                tag += "[主人私聊]"
            hl = "；".join(note.highlights) if note.highlights else "无"
            lines = [
                f"{idx}. {tag} 权重={note.weight:.3f} 心情={note.mood}",
                f"   摘要：{note.summary}",
                f"   亮点：{hl}",
            ]
            if note.unspoken_thought:
                lines.append(f"   心里话：{note.unspoken_thought}")
            if note.owner_watch_item:
                lines.append(f"   主人关注点：{note.owner_watch_item}")
            blocks.append("\n".join(lines))
        sections.append("【今日各会话笔记（按权重降序）】\n" + "\n\n".join(blocks))

        with model_call_scope(persona_id=persona.persona_id):
            resp = await self._llm_client.complete(
                [
                    {"role": "system", "content": "\n\n".join(sys_parts)},
                    {"role": "user", "content": "\n\n".join(sections)},
                ],
                effort="default",
                session_key=f"diary-sup:{diary_date}",
                scene="diary_summary",
            )
        parsed = _parse_json_object(resp.content)
        public_notes = [
            n for n in session_notes if n.group_id is not None and n.summary.strip()
        ]
        public_fallback = public_notes[0].summary.strip() if public_notes else ""
        if parsed is None:
            logger.warning(
                "Diary supervisor returned unparseable JSON for %s; "
                "forcing empty public_diary.",
                diary_date,
            )
            pub = ""
            priv = session_notes[0].summary.strip()
            parsed_map: dict[str, Any] = {}
        else:
            parsed_map = parsed
            if "public_diary" in parsed_map and parsed_map["public_diary"] is not None:
                pub = str(parsed_map["public_diary"]).strip()
            else:
                pub = public_fallback
            priv = _clean_str(parsed_map.get("private_diary"), pub)
        raw_tier = _clean_str(parsed_map.get("tier"), "normal").lower()
        tier: DiaryTier = raw_tier if raw_tier in _VALID_TIERS else "normal"  # type: ignore[assignment]
        title = _clean_str(parsed_map.get("title"), f"{diary_date} 日记")
        mood = _clean_str(parsed_map.get("mood"), session_notes[0].mood or "平静")
        owner_brief = _clean_str(parsed_map.get("owner_brief"))

        guarded_fields: list[str] = []
        if "主人" in pub:
            pub = ""
            guarded_fields.append("public_diary")
        if "主人" in title:
            title = f"{diary_date} 日记"
            guarded_fields.append("title")
        if "主人" in mood:
            mood = "平静"
            guarded_fields.append("mood")
        if guarded_fields:
            logger.warning(
                "Suppressed literal owner address in public diary fields for %s: %s",
                diary_date,
                ", ".join(guarded_fields),
            )

        return await self._store.upsert_daily_diary(
            diary_date=diary_date,
            title=title,
            mood=mood,
            tier=tier,
            public_diary=pub,
            private_diary=priv,
            owner_brief=owner_brief,
            session_count=len(session_notes),
        )

    async def generate_for_date(
        self, diary_date: str, *, force: bool = False
    ) -> DailyDiaryRecord | None:
        """Generate (or fetch) the daily diary for ``diary_date`` under a lock."""
        with model_call_scope(trace_id=None, session_key=f"diary:{diary_date}"):
            rec, _ = await self._generate_for_date_with_status(diary_date, force=force)
        return rec

    async def _generate_for_date_with_status(
        self, diary_date: str, *, force: bool = False
    ) -> tuple[DailyDiaryRecord | None, bool]:
        """Return ``(daily_diary, is_truly_empty)`` under ``self._lock``."""
        with model_call_scope(trace_id=None, session_key=f"diary:{diary_date}"):
            return await self._generate_for_date_with_status_body(
                diary_date, force=force
            )

    async def _generate_for_date_with_status_body(
        self, diary_date: str, *, force: bool = False
    ) -> tuple[DailyDiaryRecord | None, bool]:
        async with self._lock:
            if not force:
                existing = await self._store.get_daily_diary(diary_date)
                if existing is not None:
                    return existing, False

            cfg = self._config.diary
            tz = self._tz()
            start_ts, end_ts = diary_window_bounds(
                diary_date,
                tz=tz,
                settle_hour=cfg.settle_hour,
                settle_minute=cfg.settle_minute,
            )
            messages = await self._fetch_window_messages(start_ts, end_ts)
            if not messages:
                return None, True

            grouped: dict[str, list[MessageRecord]] = defaultdict(list)
            for rec in messages:
                skey = (
                    f"group:{rec.group_id}"
                    if rec.group_id is not None
                    else f"private:{rec.user_id}"
                )
                grouped[skey].append(rec)

            owner_qq = self._config.access.owner_qq.strip()
            candidates: list[dict[str, Any]] = []
            for session_key, recs in grouped.items():
                gid = recs[0].group_id
                uid = recs[0].user_id if gid is None else ""
                if gid is not None:
                    if not self._config.access.is_group_allowed(gid):
                        continue
                elif uid and not self._config.access.is_private_allowed(uid):
                    continue
                user_msgs = sum(1 for r in recs if r.role == "user")
                bot_msgs = sum(1 for r in recs if r.role == "assistant")
                is_owner_dm = bool(gid is None and owner_qq and uid == owner_qq)
                if user_msgs < (1 if is_owner_dm else cfg.min_user_messages):
                    continue
                digest = build_hourly_digest(
                    recs,
                    bot_name=self._config.napcat.bot_name,
                    tz=tz,
                    samples_per_hour=cfg.samples_per_hour,
                    max_chars=cfg.max_digest_chars,
                    owner_qq=owner_qq,
                )
                if digest:
                    candidates.append(
                        {
                            "session_key": session_key,
                            "group_id": gid,
                            "user_id": uid,
                            "user_msgs": user_msgs,
                            "bot_msgs": bot_msgs,
                            "is_owner_dm": is_owner_dm,
                            "has_owner": is_owner_dm
                            or bool(
                                owner_qq
                                and any(
                                    r.role == "user" and r.user_id == owner_qq
                                    for r in recs
                                )
                            ),
                            "digest": digest,
                        }
                    )
            if not candidates:
                return None, True

            run_trace_id = f"diary:{diary_date}:{uuid4().hex[:8]}"
            with model_call_scope(
                trace_id=run_trace_id, session_key=f"diary:{diary_date}"
            ):
                worth_scores: dict[int, float] | None = None
                if self._jev_client is not None:
                    p = cfg.prompts
                    worth_scores = await self._jev_client.evaluate_diary_worth(
                        [
                            {
                                "session_key": c["session_key"],
                                "is_private": c["group_id"] is None,
                                "user_msgs": c["user_msgs"],
                                "bot_msgs": c["bot_msgs"],
                                "digest": c["digest"][:1200],
                            }
                            for c in candidates
                        ],
                        instructions=(
                            p.jev_worth_instructions.strip()
                            or DEFAULT_DIARY_JEV_WORTH_INSTRUCTIONS
                        ),
                        true_desc=p.jev_worth_true.strip()
                        or DEFAULT_DIARY_JEV_WORTH_TRUE,
                        false_desc=p.jev_worth_false.strip()
                        or DEFAULT_DIARY_JEV_WORTH_FALSE,
                    )

                weighted: list[tuple[float, float, dict[str, Any]]] = []
                for idx, c in enumerate(candidates):
                    score = (
                        float(worth_scores[idx])
                        if worth_scores is not None and idx in worth_scores
                        else min(
                            1.0, 0.35 + 0.05 * c["user_msgs"] + 0.08 * c["bot_msgs"]
                        )
                    )
                    if not c["is_owner_dm"] and score < cfg.jev_worth_threshold:
                        continue
                    w = round(
                        score
                        + min(0.30, math.log1p(c["bot_msgs"]) * 0.10)
                        + (cfg.owner_weight_bonus if c["has_owner"] else 0.0)
                        + (cfg.private_weight_bonus if c["group_id"] is None else 0.0),
                        3,
                    )
                    weighted.append((w, score, c))
                if not weighted:
                    return None, True

                weighted.sort(
                    key=lambda it: (it[0], it[1], it[2]["user_msgs"]), reverse=True
                )
                owner_identity = await self._resolve_owner_identity()
                sem = asyncio.Semaphore(cfg.subagent_concurrency)
                results = await asyncio.gather(
                    *(
                        self._run_subagent(
                            diary_date,
                            c,
                            worth_score=s,
                            weight=w,
                            sem=sem,
                            trace_id=run_trace_id,
                            owner_identity=owner_identity,
                        )
                        for w, s, c in weighted[: cfg.max_sessions_per_day]
                    ),
                    return_exceptions=True,
                )
                notes: list[SessionDiaryRecord] = []
                for item in results:
                    if isinstance(item, asyncio.CancelledError):
                        raise item
                    if isinstance(item, BaseException):
                        logger.warning(
                            "Diary subagent failed for %s: %s", diary_date, item
                        )
                    elif item is not None:
                        notes.append(item)
                if not notes:
                    logger.warning(
                        "All diary subagents failed for %s; skipping empty-date mark.",
                        diary_date,
                    )
                    return None, False

                notes.sort(key=lambda n: n.weight, reverse=True)
                daily = await self._run_supervisor(
                    diary_date, notes, owner_identity=owner_identity
                )
                if self._on_daily_diary_created is not None:
                    try:
                        await self._on_daily_diary_created(daily)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception(
                            "Unhandled error in on_daily_diary_created (%s).",
                            diary_date,
                        )
                return daily, False

    async def run_once(self, *, now_ts: int | None = None) -> list[DailyDiaryRecord]:
        """Run one settle + catch-up + owner-brief tick."""
        cfg = self._config.diary
        if not cfg.enabled:
            return []
        ts = int(self._wall_clock_fn()) if now_ts is None else int(now_ts)
        local_dt = datetime.fromtimestamp(ts, tz=self._tz())
        today_diary = date.fromisoformat(
            diary_date_for_dt(local_dt, cfg.settle_hour, cfg.settle_minute)
        )
        started_date = await self._store.get_started_date()
        if self._empty_dates_cache is None:
            self._empty_dates_cache = await self._store.get_empty_dates()

        generated: list[DailyDiaryRecord] = []
        for delta in range(cfg.catchup_days, 0, -1):
            target = (today_diary - timedelta(days=delta)).isoformat()
            if (started_date is not None and target < started_date) or (
                target in self._empty_dates_cache
            ):
                continue
            if await self._store.get_daily_diary(target) is not None:
                continue
            rec, is_empty = await self._generate_for_date_with_status(target)
            if rec is None:
                if is_empty:
                    self._empty_dates_cache.add(target)
                    await self._store.mark_empty_date(target)
            else:
                generated.append(rec)

        owner_qq = self._config.access.owner_qq.strip()
        if (
            cfg.push_brief_to_owner
            and (
                self._owner_channel is not None
                or (owner_qq and self._adapter is not None)
            )
            and (local_dt.hour, local_dt.minute)
            >= (cfg.push_brief_hour, cfg.push_brief_minute)
        ):
            yesterday = (today_diary - timedelta(days=1)).isoformat()
            rec = await self._store.get_daily_diary(yesterday)
            if rec is not None and rec.owner_brief.strip() and rec.brief_pushed_at == 0:
                brief_text = rec.owner_brief.strip()
                if self._owner_channel is not None:
                    delivery = await self._owner_channel.notify(
                        "diary_brief",
                        facts={
                            "diary_date": rec.diary_date,
                            "title": rec.title,
                            "mood": rec.mood,
                            "draft_brief": brief_text,
                        },
                        kind="diary_brief",
                        fallback_text=brief_text,
                        metadata={"diary_date": rec.diary_date},
                    )
                    if delivery.ok:
                        await self._store.mark_brief_pushed(yesterday, ts)
                elif self._adapter is not None and owner_qq:
                    await self._adapter.send_reply(
                        brief_text, group_id=None, user_id=owner_qq
                    )
                    await self._store.mark_brief_pushed(yesterday, ts)
        return generated

    def start(self) -> None:
        """Start the periodic background diary scheduler if not already running."""
        if self._task is None or self._task.done():
            self._closed = False
            self._task = asyncio.create_task(self._loop(), name="spectra-diary-manager")

    async def _loop(self) -> None:
        while not self._closed:
            await self._sleep_fn(self._config.diary.tick_interval_sec)
            if self._closed:
                break
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error in diary manager tick.")

    async def close(self) -> None:
        """Cancel and await the background diary scheduler task."""
        self._closed = True
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
