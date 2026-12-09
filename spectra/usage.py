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

USAGE_KINDS: tuple[str, ...] = ("llm", "vision", "embedding", "jev", "director")
VALID_USAGE_KINDS: frozenset[str] = frozenset(USAGE_KINDS)
VALID_USAGE_WINDOWS: frozenset[str] = frozenset({"today", "7d", "30d", "all"})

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
)

_UPSERT_USAGE_SQL = """
INSERT INTO model_usage_hourly (
    hour_bucket, kind, scene, model,
    request_count, error_count, local_cache_hits,
    input_tokens, cached_tokens, output_tokens, reasoning_tokens,
    total_latency_ms, updated_at
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(hour_bucket, kind, scene, model) DO UPDATE SET
    request_count = request_count + excluded.request_count,
    error_count = error_count + excluded.error_count,
    local_cache_hits = local_cache_hits + excluded.local_cache_hits,
    input_tokens = input_tokens + excluded.input_tokens,
    cached_tokens = cached_tokens + excluded.cached_tokens,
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
    out = int(bucket["output_tokens"])
    return {
        "request_count": req,
        "success_count": max(0, req - err),
        "error_count": err,
        "local_cache_hits": int(bucket["local_cache_hits"]),
        "input_tokens": inp,
        "cached_tokens": cached,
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
        "output_tokens": out,
        "reasoning_tokens": int(bucket["reasoning_tokens"]),
        "total_tokens": inp + out,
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
        ts = float(rec.timestamp) if rec.timestamp is not None else time.time()
        hour_bucket = (int(ts) // 3600) * 3600

        if rec.local_cache_hit:
            params: tuple[Any, ...] = (
                hour_bucket,
                norm_kind,
                norm_scene,
                norm_model,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                0.0,
                ts,
            )
        else:
            in_tok = _non_neg_int(rec.input_tokens)
            params = (
                hour_bucket,
                norm_kind,
                norm_scene,
                norm_model,
                1,
                0 if rec.ok else 1,
                0,
                in_tok,
                min(in_tok, _non_neg_int(rec.cached_tokens)),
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
        tz_name: str = "Asia/Shanghai",
        now: float | None = None,
    ) -> dict[str, Any]:
        """Aggregate usage metrics over the requested window and kind filter."""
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
        if norm_kind != "all":
            clauses.append("kind = ?")
            params.append(norm_kind)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = await self._db.fetchall(
            "SELECT hour_bucket, kind, scene, model, request_count, error_count, "
            "local_cache_hits, input_tokens, cached_tokens, output_tokens, "
            "reasoning_tokens, total_latency_ms "
            f"FROM model_usage_hourly {where_sql} ORDER BY hour_bucket ASC",
            params,
        )

        totals_acc = _new_bucket()
        by_kind_acc: dict[str, dict[str, Any]] = {}
        by_model_acc: dict[tuple[str, str], dict[str, Any]] = {}
        by_scene_acc: dict[tuple[str, str], dict[str, Any]] = {}
        hourly_acc: dict[int, dict[str, Any]] = {}
        daily_acc: dict[date, dict[str, Any]] = {}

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
            if min_row_bucket is None or hb < min_row_bucket:
                min_row_bucket = hb
            rk, rs, rm = str(row["kind"]), str(row["scene"]), str(row["model"])
            _accumulate_bucket(totals_acc, row)
            _accumulate_bucket(by_kind_acc.setdefault(rk, _new_bucket()), row)
            _accumulate_bucket(by_model_acc.setdefault((rk, rm), _new_bucket()), row)
            _accumulate_bucket(by_scene_acc.setdefault((rk, rs), _new_bucket()), row)
            if norm_window == "today":
                _accumulate_bucket(hourly_acc.setdefault(hb, _new_bucket()), row)
            else:
                local_day = datetime.fromtimestamp(hb, tz=tz).date()
                _accumulate_bucket(daily_acc.setdefault(local_day, _new_bucket()), row)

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
            "timezone": resolved_tz_name,
            "from_ts": from_ts if from_ts is not None else min_row_bucket,
            "to_ts": int(now_ts),
            "totals": _finalize_metrics(totals_acc),
            "by_kind": by_kind,
            "by_model": by_model,
            "by_scene": by_scene,
            "series": series,
        }
