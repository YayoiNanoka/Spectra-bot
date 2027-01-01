"""Hourly aggregated multi-model usage storage and query helpers."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from spectra.db import Database

logger = logging.getLogger(__name__)

UsageKind = Literal["llm", "vision", "embedding", "jev", "director"]
UsageWindow = Literal["today", "7d", "30d", "all"]
UsageAgent = Literal[
    "speaker",
    "director",
    "vision",
    "memory",
    "profile",
    "diary",
    "jev",
    "embedding_kb",
    "sticker_agent",
]

USAGE_KINDS: tuple[str, ...] = ("llm", "vision", "embedding", "jev", "director")
VALID_USAGE_KINDS: frozenset[str] = frozenset(USAGE_KINDS)
VALID_USAGE_WINDOWS: frozenset[str] = frozenset({"today", "7d", "30d", "all"})
USAGE_AGENTS: tuple[str, ...] = (
    "speaker",
    "director",
    "vision",
    "memory",
    "profile",
    "diary",
    "jev",
    "embedding_kb",
    "sticker_agent",
)
VALID_USAGE_AGENTS: frozenset[str] = frozenset(USAGE_AGENTS)
_AGENT_ORDER: dict[str, int] = {name: idx for idx, name in enumerate(USAGE_AGENTS)}

_DIRECTOR_SCENES: frozenset[str] = frozenset({"director", "critic_gate"})
_SPEAKER_SCENES: frozenset[str] = frozenset(
    {
        "chat_reply",
        "proactive",
        "bedtime_goodnight",
        "owner_notify",
        "llm_compaction",
        "preset_test",
    }
)
_VISION_SCENES: frozenset[str] = frozenset(
    {"vision_inbound", "vision_sticker", "vision", "vision_tool"}
)
_STICKER_AGENT_SCENES: frozenset[str] = frozenset(
    {
        "sticker_agent",
        "sticker_agent_vision",
        "sticker_ai_edit",
        "sticker_ai_edit_vision",
    }
)
_MEMORY_SCENES: frozenset[str] = frozenset({"memory_extract", "consolidate_topic"})
_PROFILE_SCENES: frozenset[str] = frozenset(
    {"profile_observe", "profile_synthesis", "profile_compress"}
)
_DIARY_SCENES: frozenset[str] = frozenset(
    {"diary_session", "diary_summary", "signature", "diary"}
)
_JEV_SCENES: frozenset[str] = frozenset(
    {
        "jev_gate",
        "jev_continuity",
        "jev_rerank",
        "jev_sticker",
        "jev_sticker_collect",
        "jev_diary",
        "jev_still_fits",
        "jev_post_draft",
    }
)
_EMBEDDING_KB_SCENES: frozenset[str] = frozenset(
    {
        "embedding_memory",
        "embedding_sticker",
        "embedding_reembed",
        "embedding_sticker_reembed",
        "embedding_kb",
        "embedding",
        "character_detective",
        "detective_extract",
        "detective_verify",
    }
)

GLOBAL_USAGE_SCENES: frozenset[str] = frozenset(
    _VISION_SCENES | _EMBEDDING_KB_SCENES | _STICKER_AGENT_SCENES | {"preset_test"}
)
_GLOBAL_USAGE_PREFIXES: tuple[str, ...] = (
    "kb_",
    "detective_",
    "embedding_",
    "vision_",
    "sticker_agent_",
)


def is_global_usage_scene(scene: str) -> bool:
    """Return True if ``scene`` is shared infrastructure not owned by one persona."""
    norm = (scene or "").strip().lower()
    return norm in GLOBAL_USAGE_SCENES or norm.startswith(_GLOBAL_USAGE_PREFIXES)


def normalize_usage_session_key(raw: str | None) -> str:
    """Normalize a session key for usage storage.

    Only canonical ``group:<id>`` and ``private:<id>`` chat sessions are kept.
    All ephemeral/system scopes (e.g. ``diary:2026-12-24``, ``signature:...``,
    ``spectra:detective``, empty strings) collapse to ``""``.
    """
    text = str(raw or "").strip()
    if not text or ":" not in text:
        return ""
    prefix, ident = text.split(":", 1)
    norm_prefix = prefix.strip().lower()
    norm_ident = ident.strip()
    if norm_prefix in {"group", "private"} and norm_ident:
        return f"{norm_prefix}:{norm_ident}"
    return ""


def resolve_usage_agent(scene: str, kind: str = "") -> str:
    """Deterministically map ``(scene, kind)`` to one of the 9 standard agents."""
    norm_scene = (scene or "").strip().lower()
    norm_kind = (kind or "").strip().lower()
    if norm_scene in _STICKER_AGENT_SCENES or norm_scene.startswith("sticker_agent_"):
        return "sticker_agent"
    if norm_scene in _DIRECTOR_SCENES:
        return "director"
    if norm_scene in _SPEAKER_SCENES:
        return "speaker"
    if norm_scene in _VISION_SCENES or norm_scene.startswith("vision_"):
        return "vision"
    if norm_scene in _MEMORY_SCENES:
        return "memory"
    if norm_scene in _PROFILE_SCENES:
        return "profile"
    if norm_scene in _DIARY_SCENES:
        return "diary"
    if norm_scene in _JEV_SCENES:
        return "jev"
    if norm_scene in _EMBEDDING_KB_SCENES or norm_scene.startswith(
        ("kb_", "detective_", "embedding_")
    ):
        return "embedding_kb"
    if norm_kind == "director":
        return "director"
    if norm_kind == "vision":
        return "vision"
    if norm_kind == "jev":
        return "jev"
    if norm_kind == "embedding":
        return "embedding_kb"
    return "speaker"


def _effective_kind(scene: str, kind: str) -> str:
    norm_scene = (scene or "").strip().lower()
    norm_kind = (kind or "").strip().lower()
    if norm_scene == "director" and norm_kind == "jev":
        return "director"
    return norm_kind


_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS model_usage_hourly (
        hour_bucket INTEGER NOT NULL,
        kind TEXT NOT NULL,
        scene TEXT NOT NULL,
        model TEXT NOT NULL,
        request_count INTEGER NOT NULL DEFAULT 0,
        error_count INTEGER NOT NULL DEFAULT 0,
        local_cache_hits INTEGER NOT NULL DEFAULT 0,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        cached_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        reasoning_tokens INTEGER NOT NULL DEFAULT 0,
        total_latency_ms REAL NOT NULL DEFAULT 0.0,
        updated_at REAL NOT NULL,
        PRIMARY KEY (hour_bucket, kind, scene, model)
    );
    CREATE INDEX IF NOT EXISTS idx_model_usage_hourly_bucket
        ON model_usage_hourly(hour_bucket);
    CREATE INDEX IF NOT EXISTS idx_model_usage_hourly_kind_bucket
        ON model_usage_hourly(kind, hour_bucket);
    """,
    """
    CREATE TABLE model_usage_hourly_v2 (
        hour_bucket INTEGER NOT NULL,
        kind TEXT NOT NULL,
        scene TEXT NOT NULL,
        model TEXT NOT NULL,
        persona_id TEXT NOT NULL DEFAULT '',
        request_count INTEGER NOT NULL DEFAULT 0,
        error_count INTEGER NOT NULL DEFAULT 0,
        local_cache_hits INTEGER NOT NULL DEFAULT 0,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        cached_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        reasoning_tokens INTEGER NOT NULL DEFAULT 0,
        total_latency_ms REAL NOT NULL DEFAULT 0.0,
        updated_at REAL NOT NULL,
        PRIMARY KEY (hour_bucket, kind, scene, model, persona_id)
    );
    INSERT INTO model_usage_hourly_v2 (
        hour_bucket, kind, scene, model, persona_id,
        request_count, error_count, local_cache_hits,
        input_tokens, cached_tokens, output_tokens, reasoning_tokens,
        total_latency_ms, updated_at
    )
    SELECT
        hour_bucket, kind, scene, model, '',
        request_count, error_count, local_cache_hits,
        input_tokens, cached_tokens, output_tokens, reasoning_tokens,
        total_latency_ms, updated_at
    FROM model_usage_hourly;
    DROP TABLE model_usage_hourly;
    ALTER TABLE model_usage_hourly_v2 RENAME TO model_usage_hourly;
    CREATE INDEX IF NOT EXISTS idx_model_usage_hourly_bucket
        ON model_usage_hourly(hour_bucket);
    CREATE INDEX IF NOT EXISTS idx_model_usage_hourly_kind_bucket
        ON model_usage_hourly(kind, hour_bucket);
    CREATE INDEX IF NOT EXISTS idx_model_usage_hourly_persona_bucket
        ON model_usage_hourly(persona_id, hour_bucket);
    """,
    """
    CREATE TABLE model_usage_hourly_v3 (
        hour_bucket INTEGER NOT NULL,
        kind TEXT NOT NULL,
        scene TEXT NOT NULL,
        model TEXT NOT NULL,
        persona_id TEXT NOT NULL DEFAULT '',
        session_key TEXT NOT NULL DEFAULT '',
        request_count INTEGER NOT NULL DEFAULT 0,
        error_count INTEGER NOT NULL DEFAULT 0,
        local_cache_hits INTEGER NOT NULL DEFAULT 0,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        cached_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        reasoning_tokens INTEGER NOT NULL DEFAULT 0,
        total_latency_ms REAL NOT NULL DEFAULT 0.0,
        updated_at REAL NOT NULL,
        PRIMARY KEY (hour_bucket, kind, scene, model, persona_id, session_key)
    );
    INSERT INTO model_usage_hourly_v3 (
        hour_bucket, kind, scene, model, persona_id, session_key,
        request_count, error_count, local_cache_hits,
        input_tokens, cached_tokens, output_tokens, reasoning_tokens,
        total_latency_ms, updated_at
    )
    SELECT
        hour_bucket, kind, scene, model, persona_id, '',
        request_count, error_count, local_cache_hits,
        input_tokens, cached_tokens, output_tokens, reasoning_tokens,
        total_latency_ms, updated_at
    FROM model_usage_hourly;
    DROP TABLE model_usage_hourly;
    ALTER TABLE model_usage_hourly_v3 RENAME TO model_usage_hourly;
    CREATE INDEX IF NOT EXISTS idx_model_usage_hourly_bucket
        ON model_usage_hourly(hour_bucket);
    CREATE INDEX IF NOT EXISTS idx_model_usage_hourly_kind_bucket
        ON model_usage_hourly(kind, hour_bucket);
    CREATE INDEX IF NOT EXISTS idx_model_usage_hourly_persona_bucket
        ON model_usage_hourly(persona_id, hour_bucket);
    CREATE INDEX IF NOT EXISTS idx_model_usage_hourly_session_bucket
        ON model_usage_hourly(session_key, hour_bucket);
    """,
    """
    ALTER TABLE model_usage_hourly
        ADD COLUMN cache_creation_tokens INTEGER NOT NULL DEFAULT 0;
    """,
)

_UPSERT_USAGE_SQL = """
INSERT INTO model_usage_hourly (
    hour_bucket, kind, scene, model, persona_id, session_key,
    request_count, error_count, local_cache_hits,
    input_tokens, cached_tokens, cache_creation_tokens,
    output_tokens, reasoning_tokens,
    total_latency_ms, updated_at
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(hour_bucket, kind, scene, model, persona_id, session_key) DO UPDATE SET
    request_count = request_count + excluded.request_count,
    error_count = error_count + excluded.error_count,
    local_cache_hits = local_cache_hits + excluded.local_cache_hits,
    input_tokens = input_tokens + excluded.input_tokens,
    cached_tokens = cached_tokens + excluded.cached_tokens,
    cache_creation_tokens = cache_creation_tokens + excluded.cache_creation_tokens,
    output_tokens = output_tokens + excluded.output_tokens,
    reasoning_tokens = reasoning_tokens + excluded.reasoning_tokens,
    total_latency_ms = total_latency_ms + excluded.total_latency_ms,
    updated_at = MAX(updated_at, excluded.updated_at)
"""


@dataclass(slots=True, frozen=True)
class UsageRecord:
    """Single model invocation or local-cache-hit telemetry record."""

    kind: str
    scene: str
    model: str
    ok: bool = True
    local_cache_hit: bool = False
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0
    timestamp: float | None = None
    persona_id: str = ""
    session_key: str = ""
    cache_creation_tokens: int = 0


UsageCallback = Callable[[UsageRecord], Awaitable[None] | None]


async def emit_usage(callback: UsageCallback | None, record: UsageRecord) -> None:
    """Invoke a sync or async usage callback safely without disrupting callers."""
    if callback is None:
        return
    try:
        result = callback(record)
        if inspect.isawaitable(result):
            await result
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning(
            "Failed to record model usage (kind=%s, scene=%s, model=%s).",
            record.kind,
            record.scene,
            record.model,
            exc_info=True,
        )


def _resolve_timezone(tz_name: str) -> tuple[ZoneInfo | timezone, str]:
    cleaned = (tz_name or "").strip() or "Asia/Shanghai"
    try:
        return ZoneInfo(cleaned), cleaned
    except ZoneInfoNotFoundError:
        logger.warning(
            "Unknown timezone %r for usage summary; falling back to UTC.", cleaned
        )
        return UTC, "UTC"


def _non_neg_int(value: int) -> int:
    return 0 if isinstance(value, bool) else max(0, int(value))


def _non_neg_float(value: float) -> float:
    if isinstance(value, bool):
        return 0.0
    val = float(value)
    return max(0.0, val) if math.isfinite(val) else 0.0


def _new_bucket() -> dict[str, Any]:
    return {
        "request_count": 0,
        "error_count": 0,
        "local_cache_hits": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "cache_creation_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_latency_ms": 0.0,
    }


def _accumulate_bucket(target: dict[str, Any], row: Any) -> None:
    for col in (
        "request_count",
        "error_count",
        "local_cache_hits",
        "input_tokens",
        "cached_tokens",
        "cache_creation_tokens",
        "output_tokens",
        "reasoning_tokens",
    ):
        target[col] += int(row[col])
    target["total_latency_ms"] += float(row["total_latency_ms"])


def _finalize_metrics(bucket: dict[str, Any]) -> dict[str, Any]:
    req = int(bucket["request_count"])
    err = int(bucket["error_count"])
    inp = int(bucket["input_tokens"])
    cached = min(inp, max(0, int(bucket["cached_tokens"])))
    cache_creation = max(0, int(bucket["cache_creation_tokens"]))
    uncached = max(0, inp - cached)
    effective_inp = round(uncached + cached * 0.1)
    out = int(bucket["output_tokens"])
    return {
        "request_count": req,
        "success_count": max(0, req - err),
        "error_count": err,
        "local_cache_hits": int(bucket["local_cache_hits"]),
        "input_tokens": inp,
        "cached_tokens": cached,
        "cache_creation_tokens": cache_creation,
        "uncached_input_tokens": uncached,
        "effective_input_tokens": effective_inp,
        "cache_savings_ratio": round(max(0.0, (inp - effective_inp) / inp), 4)
        if inp > 0
        else None,
        "output_tokens": out,
        "reasoning_tokens": int(bucket["reasoning_tokens"]),
        "total_tokens": inp + out,
        "cache_hit_rate": round(min(1.0, max(0.0, cached / inp)), 4)
        if inp > 0
        else None,
        "avg_latency_ms": round(float(bucket["total_latency_ms"]) / req, 1)
        if req > 0
        else 0.0,
    }


def _finalize_metrics_with_avgs(bucket: dict[str, Any]) -> dict[str, Any]:
    metrics = _finalize_metrics(bucket)
    req = metrics["request_count"]
    metrics["avg_input_tokens"] = (
        round(metrics["input_tokens"] / req, 1) if req > 0 else 0.0
    )
    metrics["avg_output_tokens"] = (
        round(metrics["output_tokens"] / req, 1) if req > 0 else 0.0
    )
    metrics["avg_reasoning_tokens"] = (
        round(metrics["reasoning_tokens"] / req, 1) if req > 0 else 0.0
    )
    return metrics


def _finalize_series_point(
    label: str, bucket_ts: int, bucket: dict[str, Any]
) -> dict[str, Any]:
    inp = int(bucket["input_tokens"])
    cached = min(inp, max(0, int(bucket["cached_tokens"])))
    out = int(bucket["output_tokens"])
    return {
        "label": label,
        "bucket_ts": bucket_ts,
        "request_count": int(bucket["request_count"]),
        "error_count": int(bucket["error_count"]),
        "local_cache_hits": int(bucket["local_cache_hits"]),
        "input_tokens": inp,
        "cached_tokens": cached,
        "cache_creation_tokens": max(0, int(bucket["cache_creation_tokens"])),
        "uncached_input_tokens": max(0, inp - cached),
        "output_tokens": out,
        "reasoning_tokens": int(bucket["reasoning_tokens"]),
        "total_tokens": inp + out,
        "cache_hit_rate": round(min(1.0, max(0.0, cached / inp)), 4)
        if inp > 0
        else None,
    }


class UsageStore:
    """Async SQLite store for hourly aggregated multi-model usage metrics."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def init(self) -> None:
        """Apply idempotent schema migrations for ``model_usage_hourly``."""
        await self._db.migrate("model_usage_hourly", _MIGRATIONS)

    async def record(self, usage: UsageRecord | None = None, **kwargs: Any) -> None:
        """Upsert one usage event into its UTC hourly aggregation bucket."""
        rec = usage if usage is not None else UsageRecord(**kwargs)
        norm_kind = rec.kind.strip().lower()
        if norm_kind not in VALID_USAGE_KINDS:
            raise ValueError(
                f"Invalid usage kind {rec.kind!r}; expected one of {USAGE_KINDS}."
            )
        norm_scene = rec.scene.strip() or norm_kind
        norm_model = rec.model.strip() or "unknown"
        norm_persona = (rec.persona_id or "").strip()
        norm_session = normalize_usage_session_key(rec.session_key)
        ts = float(rec.timestamp) if rec.timestamp is not None else time.time()
        hour_bucket = (int(ts) // 3600) * 3600

        if rec.local_cache_hit:
            params: tuple[Any, ...] = (
                hour_bucket,
                norm_kind,
                norm_scene,
                norm_model,
                norm_persona,
                norm_session,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                0,
                0.0,
                ts,
            )
        else:
            in_tok = _non_neg_int(rec.input_tokens)
            cached_tok = _non_neg_int(rec.cached_tokens)
            cache_creation_tok = _non_neg_int(rec.cache_creation_tokens)
            if cached_tok > in_tok:
                in_tok = in_tok + cached_tok
            params = (
                hour_bucket,
                norm_kind,
                norm_scene,
                norm_model,
                norm_persona,
                norm_session,
                1,
                0 if rec.ok else 1,
                0,
                in_tok,
                min(in_tok, cached_tok),
                cache_creation_tok,
                _non_neg_int(rec.output_tokens),
                _non_neg_int(rec.reasoning_tokens),
                _non_neg_float(rec.latency_ms),
                ts,
            )
        await self._db.execute(_UPSERT_USAGE_SQL, params)

    async def record_safe(
        self, usage: UsageRecord | None = None, **kwargs: Any
    ) -> None:
        """Best-effort wrapper around :meth:`record` that logs and swallows errors."""
        try:
            await self.record(usage, **kwargs)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Failed to persist usage record (kind=%s, scene=%s, model=%s).",
                usage.kind if usage is not None else kwargs.get("kind", ""),
                usage.scene if usage is not None else kwargs.get("scene", ""),
                usage.model if usage is not None else kwargs.get("model", ""),
                exc_info=True,
            )

    async def query_summary(
        self,
        *,
        window: str = "today",
        kind: str = "all",
        agent: str = "all",
        persona: str = "all",
        session: str = "all",
        tz_name: str = "Asia/Shanghai",
        now: float | None = None,
    ) -> dict[str, Any]:
        """Aggregate usage metrics over the requested window and filters."""
        norm_window = (window or "").strip().lower()
        if norm_window not in VALID_USAGE_WINDOWS:
            raise ValueError(
                f"Invalid usage window {window!r}; expected one of "
                f"{sorted(VALID_USAGE_WINDOWS)}."
            )
        norm_kind = (kind or "").strip().lower()
        if norm_kind != "all" and norm_kind not in VALID_USAGE_KINDS:
            raise ValueError(
                f"Invalid usage kind {kind!r}; expected 'all' or one of {USAGE_KINDS}."
            )
        norm_agent = (agent or "all").strip().lower()
        if norm_agent != "all" and norm_agent not in VALID_USAGE_AGENTS:
            raise ValueError(
                f"Invalid usage agent {agent!r}; expected 'all' or one of "
                f"{USAGE_AGENTS}."
            )
        raw_persona = (persona or "all").strip()
        if not raw_persona or raw_persona.lower() == "all":
            norm_persona = "all"
        elif raw_persona.lower() == "__global__":
            norm_persona = "__global__"
        else:
            norm_persona = raw_persona

        raw_session = (session or "all").strip()
        if not raw_session or raw_session.lower() == "all":
            norm_session = "all"
        elif raw_session.lower() == "__global__":
            norm_session = "__global__"
        else:
            norm_session = normalize_usage_session_key(raw_session) or raw_session

        tz, resolved_tz_name = _resolve_timezone(tz_name)
        now_ts = float(now) if now is not None else time.time()
        now_dt = datetime.fromtimestamp(now_ts, tz=tz)
        today_start = now_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        to_hour_bucket = (int(now_ts) // 3600) * 3600

        days_back = {"today": 0, "7d": 6, "30d": 29}.get(norm_window)
        from_dt = (
            today_start - timedelta(days=days_back) if days_back is not None else None
        )
        from_ts = int(from_dt.timestamp()) if from_dt is not None else None

        clauses: list[str] = []
        params: list[Any] = []
        if from_ts is not None:
            clauses.extend(["hour_bucket >= ?", "hour_bucket <= ?"])
            params.extend([(from_ts // 3600) * 3600, to_hour_bucket])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        table_cols = {
            str(r["name"])
            for r in await self._db.fetchall("PRAGMA table_info(model_usage_hourly)")
        }
        cache_creation_expr = (
            "cache_creation_tokens"
            if "cache_creation_tokens" in table_cols
            else "0 AS cache_creation_tokens"
        )
        rows = await self._db.fetchall(
            "SELECT hour_bucket, kind, scene, model, persona_id, session_key, "
            "request_count, error_count, local_cache_hits, input_tokens, "
            f"cached_tokens, {cache_creation_expr}, output_tokens, "
            "reasoning_tokens, total_latency_ms "
            f"FROM model_usage_hourly {where_sql} ORDER BY hour_bucket ASC",
            params,
        )

        totals_acc = _new_bucket()
        by_kind_acc: dict[str, dict[str, Any]] = {}
        by_model_acc: dict[tuple[str, str], dict[str, Any]] = {}
        by_scene_acc: dict[tuple[str, str], dict[str, Any]] = {}
        by_agent_acc: dict[str, dict[str, Any]] = {}
        by_agent_scene_acc: dict[tuple[str, str, str], dict[str, Any]] = {}
        by_agent_scene_models: dict[tuple[str, str, str], dict[str, int]] = {}
        by_persona_acc: dict[str, dict[str, Any]] = {}
        available_persona_acc: dict[str, dict[str, Any]] = {}
        by_session_acc: dict[str, dict[str, Any]] = {}
        by_session_scene_counts: dict[str, dict[str, int]] = {}
        available_session_acc: dict[str, dict[str, Any]] = {}
        agent_dist_acc: dict[str, dict[str, Any]] = {}
        hourly_acc: dict[int, dict[str, Any]] = {}
        daily_acc: dict[date, dict[str, Any]] = {}
        heatmap_acc: dict[int, dict[str, Any]] = {h: _new_bucket() for h in range(24)}

        if norm_window == "today" and from_dt is not None:
            start_hour = (int(from_dt.timestamp()) // 3600) * 3600
            for hb in range(start_hour, to_hour_bucket + 3600, 3600):
                hourly_acc[hb] = _new_bucket()
        elif norm_window in {"7d", "30d"} and from_dt is not None:
            cur_day = from_dt.date()
            while cur_day <= today_start.date():
                daily_acc[cur_day] = _new_bucket()
                cur_day += timedelta(days=1)

        min_row_bucket: int | None = None
        for row in rows:
            hb = int(row["hour_bucket"])
            rs = str(row["scene"])
            rs_lower = rs.strip().lower()
            rk = _effective_kind(rs, str(row["kind"]))
            rm = str(row["model"])
            rp = str(row["persona_id"] or "").strip()
            rsk = normalize_usage_session_key(str(row["session_key"] or ""))
            ra = resolve_usage_agent(rs, rk)

            _accumulate_bucket(available_persona_acc.setdefault(rp, _new_bucket()), row)

            kind_ok = norm_kind == "all" or rk == norm_kind
            agent_ok = norm_agent == "all" or ra == norm_agent
            persona_ok = norm_persona == "all" or (
                rp == "" if norm_persona == "__global__" else rp == norm_persona
            )
            session_ok = norm_session == "all" or (
                rsk == "" if norm_session == "__global__" else rsk == norm_session
            )

            if kind_ok and persona_ok and agent_ok:
                _accumulate_bucket(
                    available_session_acc.setdefault(rsk, _new_bucket()), row
                )

            if kind_ok and agent_ok and session_ok:
                _accumulate_bucket(by_persona_acc.setdefault(rp, _new_bucket()), row)

            if kind_ok and persona_ok and session_ok:
                _accumulate_bucket(agent_dist_acc.setdefault(ra, _new_bucket()), row)

            if not (kind_ok and agent_ok and persona_ok and session_ok):
                continue

            if min_row_bucket is None or hb < min_row_bucket:
                min_row_bucket = hb
            _accumulate_bucket(totals_acc, row)
            _accumulate_bucket(by_kind_acc.setdefault(rk, _new_bucket()), row)
            _accumulate_bucket(by_model_acc.setdefault((rk, rm), _new_bucket()), row)
            _accumulate_bucket(by_scene_acc.setdefault((rk, rs), _new_bucket()), row)
            _accumulate_bucket(by_agent_acc.setdefault(ra, _new_bucket()), row)
            _accumulate_bucket(by_session_acc.setdefault(rsk, _new_bucket()), row)
            sc_map = by_session_scene_counts.setdefault(
                rsk,
                {"director": 0, "speaker": 0, "vision": 0, "critic": 0, "other": 0},
            )
            row_reqs = int(row["request_count"])
            if rs_lower == "director":
                sc_map["director"] += row_reqs
            elif rs_lower == "chat_reply":
                sc_map["speaker"] += row_reqs
            elif rs_lower in _VISION_SCENES:
                sc_map["vision"] += row_reqs
            elif rs_lower == "critic_gate":
                sc_map["critic"] += row_reqs
            else:
                sc_map["other"] += row_reqs

            scene_key = (ra, rk, rs)
            _accumulate_bucket(
                by_agent_scene_acc.setdefault(scene_key, _new_bucket()), row
            )
            model_map = by_agent_scene_models.setdefault(scene_key, {})
            model_map[rm] = model_map.get(rm, 0) + (
                int(row["input_tokens"]) + int(row["output_tokens"])
            )
            local_dt = datetime.fromtimestamp(hb, tz=tz)
            _accumulate_bucket(heatmap_acc[local_dt.hour], row)
            if norm_window == "today":
                _accumulate_bucket(hourly_acc.setdefault(hb, _new_bucket()), row)
            else:
                _accumulate_bucket(
                    daily_acc.setdefault(local_dt.date(), _new_bucket()), row
                )

        by_kind = sorted(
            [{"kind": k, **_finalize_metrics(a)} for k, a in by_kind_acc.items()],
            key=lambda x: (-x["total_tokens"], -x["request_count"], x["kind"]),
        )
        by_model = sorted(
            [
                {"kind": k, "model": m, **_finalize_metrics(a)}
                for (k, m), a in by_model_acc.items()
            ],
            key=lambda x: (
                -x["total_tokens"],
                -x["request_count"],
                x["kind"],
                x["model"],
            ),
        )
        by_scene = sorted(
            [
                {"kind": k, "scene": s, **_finalize_metrics(a)}
                for (k, s), a in by_scene_acc.items()
            ],
            key=lambda x: (
                -x["total_tokens"],
                -x["request_count"],
                x["kind"],
                x["scene"],
            ),
        )

        scenes_by_agent: dict[str, list[dict[str, Any]]] = {}
        for (ag, k, s), acc in by_agent_scene_acc.items():
            model_weights = by_agent_scene_models.get((ag, k, s), {})
            ordered_models = [
                m
                for m, _ in sorted(
                    model_weights.items(), key=lambda kv: (-kv[1], kv[0])
                )
            ]
            scenes_by_agent.setdefault(ag, []).append(
                {
                    "scene": s,
                    "kind": k,
                    "models": ordered_models,
                    **_finalize_metrics(acc),
                }
            )
        for ag_scenes in scenes_by_agent.values():
            ag_scenes.sort(
                key=lambda x: (
                    -x["total_tokens"],
                    -x["request_count"],
                    x["scene"],
                    x["kind"],
                )
            )

        by_agent = sorted(
            [
                {
                    "agent": ag,
                    **_finalize_metrics_with_avgs(acc),
                    "scenes": scenes_by_agent.get(ag, []),
                }
                for ag, acc in by_agent_acc.items()
            ],
            key=lambda x: (
                -x["total_tokens"],
                -x["request_count"],
                _AGENT_ORDER.get(x["agent"], 99),
            ),
        )

        by_persona = sorted(
            [
                {"persona_id": pid, **_finalize_metrics_with_avgs(acc)}
                for pid, acc in by_persona_acc.items()
            ],
            key=lambda x: (
                -x["total_tokens"],
                -x["request_count"],
                x["persona_id"] == "",
                x["persona_id"],
            ),
        )

        available_personas = sorted(
            [
                {
                    "persona_id": pid,
                    "has_usage": True,
                    "request_count": int(acc["request_count"]),
                    "total_tokens": int(acc["input_tokens"])
                    + int(acc["output_tokens"]),
                }
                for pid, acc in available_persona_acc.items()
            ],
            key=lambda x: (
                x["persona_id"] == "",
                -x["total_tokens"],
                -x["request_count"],
                x["persona_id"],
            ),
        )

        agent_distribution = sorted(
            [
                {"agent": ag, **_finalize_metrics(acc)}
                for ag, acc in agent_dist_acc.items()
            ],
            key=lambda x: (
                -x["total_tokens"],
                -x["request_count"],
                _AGENT_ORDER.get(x["agent"], 99),
            ),
        )

        by_session: list[dict[str, Any]] = []
        for skey, acc in by_session_acc.items():
            metrics = _finalize_metrics(acc)
            sc_counts = by_session_scene_counts.get(
                skey,
                {"director": 0, "speaker": 0, "vision": 0, "critic": 0, "other": 0},
            )
            speaker_replies = int(sc_counts["speaker"])
            tokens_per_reply = (
                round(metrics["total_tokens"] / speaker_replies)
                if speaker_replies > 0
                else None
            )
            by_session.append(
                {
                    "session_key": skey,
                    **metrics,
                    "scene_counts": dict(sc_counts),
                    "tokens_per_reply": tokens_per_reply,
                }
            )
        by_session.sort(
            key=lambda x: (
                -x["total_tokens"],
                -x["request_count"],
                x["session_key"] == "",
                x["session_key"],
            )
        )

        available_sessions = sorted(
            [
                {
                    "session_key": skey,
                    "has_usage": True,
                    "request_count": int(acc["request_count"]),
                    "total_tokens": int(acc["input_tokens"])
                    + int(acc["output_tokens"]),
                }
                for skey, acc in available_session_acc.items()
            ],
            key=lambda x: (
                x["session_key"] == "",
                -x["total_tokens"],
                -x["request_count"],
                x["session_key"],
            ),
        )

        hourly_heatmap: list[dict[str, Any]] = []
        for hour in range(24):
            h_acc = heatmap_acc[hour]
            inp = int(h_acc["input_tokens"])
            cached = min(inp, max(0, int(h_acc["cached_tokens"])))
            out = int(h_acc["output_tokens"])
            hourly_heatmap.append(
                {
                    "hour": hour,
                    "input_tokens": inp,
                    "cached_tokens": cached,
                    "cache_creation_tokens": max(
                        0, int(h_acc["cache_creation_tokens"])
                    ),
                    "output_tokens": out,
                    "total_tokens": inp + out,
                    "request_count": int(h_acc["request_count"]),
                    "cache_hit_rate": round(min(1.0, max(0.0, cached / inp)), 4)
                    if inp > 0
                    else None,
                }
            )

        series: list[dict[str, Any]] = []
        if norm_window == "today":
            for hb in sorted(hourly_acc):
                label = datetime.fromtimestamp(hb, tz=tz).strftime("%H:00")
                series.append(_finalize_series_point(label, hb, hourly_acc[hb]))
        else:
            date_fmt = "%m-%d" if norm_window in {"7d", "30d"} else "%Y-%m-%d"
            for day in sorted(daily_acc):
                day_ts = int(
                    datetime(day.year, day.month, day.day, tzinfo=tz).timestamp()
                )
                series.append(
                    _finalize_series_point(
                        day.strftime(date_fmt), day_ts, daily_acc[day]
                    )
                )

        return {
            "window": norm_window,
            "kind": norm_kind,
            "agent": norm_agent,
            "persona": norm_persona,
            "session": norm_session,
            "timezone": resolved_tz_name,
            "from_ts": from_ts if from_ts is not None else min_row_bucket,
            "to_ts": int(now_ts),
            "totals": _finalize_metrics(totals_acc),
            "by_kind": by_kind,
            "by_model": by_model,
            "by_scene": by_scene,
            "by_agent": by_agent,
            "by_persona": by_persona,
            "by_session": by_session,
            "available_personas": available_personas,
            "available_sessions": available_sessions,
            "agent_distribution": agent_distribution,
            "hourly_heatmap": hourly_heatmap,
            "series": series,
        }
