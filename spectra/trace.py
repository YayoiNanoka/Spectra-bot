"""Async structured JSONL trace logger for Spectra-bot.

Writes one self-contained compact JSON line per evaluated message batch so
gate filtering, Jev probabilities, and LLM execution telemetry can be analyzed
offline without affecting online chat reliability.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
import zlib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spectra.config import TraceConfig
from spectra.db import Database
from spectra.gate import GateDecision

logger = logging.getLogger(__name__)

TRACE_REASON_LABELS: dict[str, str] = {
    "filtered_sleep": "睡眠时段静默拦截",
    "filtered_group_muted": "群禁言跳过",
    "filtered_unanswered_backoff": "连续无人理退避中",
    "filtered_proactive_cooldown": "主动起话头冷却中",
    "filtered_recent_share": "近期话语份额已满",
    "filtered_group_silent": "该群已设静默仅回@",
    "filtered_at_other": "句首@他人拦截",
    "filtered_at_other_followup": "跟进@他人拦截",
    "filtered_pair_private": "群友双人私聊拦截",
    "filtered_bot_loop": "外部机器人防乒乓死循环拦截",
    "filtered_external_bot_cooldown": "外部机器人冷插话冷却中",
    "filtered_external_bot_target": "目标为外部机器人拦截",
    "filtered_external_bot_replied": "外部机器人已回复该消息拦截",
    "filtered_dropped_target": "同目标近期已弃权/拦截跳过",
    "filtered_drop_backoff": "主动插话连续弃权/拦截退避中",
    "skipped_low_signal": "低信号直跳",
    "shadow_mode": "影子模式仅评估不发送",
    "cancelled_critic": "品控闸拦截",
    "cancelled_group_muted": "禁言中止",
}


def classify_trace_reason(reason: str | None) -> str:
    """Return a canonical category for a trace ``reason`` / ``skip_reason``."""
    key = str(reason or "").strip()
    if key in (
        "filtered_bot_loop",
        "filtered_external_bot_cooldown",
        "filtered_external_bot_target",
        "filtered_external_bot_replied",
    ):
        return "filtered_external_bot"
    if key.startswith("filtered_"):
        return "filtered"
    if key.startswith("cancelled_"):
        return "cancelled"
    if key in ("director_reply", "director_mentioned"):
        return "replied"
    if key.startswith("director_"):
        return "director"
    return "other"


_TRACE_PAYLOAD_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS trace_payloads (
        trace_id TEXT PRIMARY KEY,
        session_key TEXT NOT NULL,
        reply_db_id INTEGER,
        batch_db_ids_json TEXT NOT NULL DEFAULT '[]',
        source TEXT NOT NULL DEFAULT 'gate',
        reason TEXT NOT NULL DEFAULT '',
        created_at INTEGER NOT NULL,
        summary_json TEXT NOT NULL,
        payload_zlib BLOB NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_trace_payloads_session_created
        ON trace_payloads (session_key, created_at DESC);
    CREATE INDEX IF NOT EXISTS idx_trace_payloads_reply_db_id
        ON trace_payloads (reply_db_id)
        WHERE reply_db_id IS NOT NULL;
    """,
)


def new_trace_id() -> str:
    """Return a compact 16-hex-character trace identifier."""
    return uuid.uuid4().hex[:16]


def compute_cache_hit_rate(
    input_other: int | None,
    input_cached: int | None,
) -> float | None:
    """Return cached-input token ratio in ``[0.0, 1.0]`` or ``None``."""
    if input_other is None and input_cached is None:
        return None
    other = max(0, int(input_other or 0))
    cached = max(0, int(input_cached or 0))
    total = other + cached
    return round(cached / total, 4) if total > 0 else 0.0


def extract_tool_steps(
    messages: Sequence[dict[str, Any]],
    *,
    start_index: int,
) -> list[dict[str, Any]]:
    """Extract assistant tool-call turns and tool responses after ``start_index``."""
    steps: list[dict[str, Any]] = []
    for msg in messages[start_index:]:
        role = msg.get("role")
        if role == "tool":
            steps.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.get("tool_call_id"),
                    "name": msg.get("name"),
                    "content": msg.get("content"),
                }
            )
        elif role == "assistant" and (
            msg.get("tool_calls") or msg.get("reasoning_content")
        ):
            step: dict[str, Any] = {"role": "assistant"}
            if msg.get("content") is not None:
                step["content"] = msg.get("content")
            if msg.get("reasoning_content"):
                step["reasoning_content"] = msg.get("reasoning_content")
            if msg.get("tool_calls"):
                step["tool_calls"] = msg.get("tool_calls")
            steps.append(step)
    return steps


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass(slots=True, frozen=True)
class TraceEntry:
    """Single self-contained trace record for one evaluated message batch."""

    timestamp: str
    session_key: str
    group_id: str | None
    user_id: str
    batch_size: int
    batch_db_ids: list[int]
    batch_mentioned: bool
    should_reply: bool
    shadow: bool
    reason: str
    effort: str
    decision_latency_ms: float
    jev_model: str | None = None
    jev_reply_probability: float | None = None
    jev_high_effort_probability: float | None = None
    jev_input_tokens: int | None = None
    jev_degraded: bool | None = None
    llm_model: str | None = None
    steps: int | None = None
    tool_calls: list[str] = field(default_factory=list)
    input_other_tokens: int | None = None
    input_cached_tokens: int | None = None
    output_tokens: int | None = None
    reply_chars: int | None = None
    reply_sent: bool = False
    llm_latency_ms: float | None = None
    total_latency_ms: float | None = None
    error: str | None = None
    episode_id: int | None = None
    new_episode: bool | None = None
    continuity_reason: str | None = None
    continuity_probability: float | None = None
    dry_run: bool = False
    trace_id: str = ""
    reply_db_id: int | None = None
    reply_to_msg_id: str | None = None
    persona_id: str | None = None
    has_payload: bool = False
    source: str = "gate"
    skip_reason: str | None = None

    @classmethod
    def from_decision(
        cls,
        decision: GateDecision,
        *,
        timestamp: str | None = None,
        llm_model: str | None = None,
        steps: int | None = None,
        tool_calls: Sequence[str] = (),
        input_other_tokens: int | None = None,
        input_cached_tokens: int | None = None,
        output_tokens: int | None = None,
        reply_chars: int | None = None,
        reply_sent: bool = False,
        llm_latency_ms: float | None = None,
        total_latency_ms: float | None = None,
        error: str | None = None,
        episode_id: int | None = None,
        new_episode: bool | None = None,
        continuity_reason: str | None = None,
        continuity_probability: float | None = None,
        dry_run: bool = False,
        trace_id: str | None = None,
        reply_db_id: int | None = None,
        reply_to_msg_id: str | None = None,
        persona_id: str | None = None,
        has_payload: bool = False,
        source: str = "gate",
        skip_reason: str | None = None,
    ) -> TraceEntry:
        """Build a :class:`TraceEntry` from a :class:`GateDecision` and LLM stats."""
        jev = decision.jev
        resolved_total = (
            decision.decision_latency_ms
            if total_latency_ms is None
            else total_latency_ms
        )
        resolved_trace_id = (trace_id or "").strip() or new_trace_id()
        resolved_reply_to = (
            (decision.reply_to_msg_id or None)
            if reply_to_msg_id is None
            else reply_to_msg_id
        )
        resolved_reason = (
            skip_reason
            if (decision.should_reply and not reply_sent and skip_reason)
            else decision.reason
        )
        return cls(
            timestamp=timestamp or _utc_now_iso(),
            session_key=decision.session_key,
            group_id=decision.group_id,
            user_id=decision.user_id,
            batch_size=len(decision.messages),
            batch_db_ids=[m.db_id for m in decision.messages],
            batch_mentioned=decision.batch_mentioned,
            should_reply=decision.should_reply,
            shadow=decision.shadow,
            reason=resolved_reason,
            effort=decision.effort,
            decision_latency_ms=round(decision.decision_latency_ms, 3),
            jev_model=jev.model if jev is not None else None,
            jev_reply_probability=jev.reply_probability if jev is not None else None,
            jev_high_effort_probability=(
                jev.high_effort_probability if jev is not None else None
            ),
            jev_input_tokens=jev.input_tokens if jev is not None else None,
            jev_degraded=jev.degraded if jev is not None else None,
            llm_model=llm_model,
            steps=steps,
            tool_calls=list(tool_calls),
            input_other_tokens=input_other_tokens,
            input_cached_tokens=input_cached_tokens,
            output_tokens=output_tokens,
            reply_chars=reply_chars,
            reply_sent=reply_sent,
            llm_latency_ms=(
                None if llm_latency_ms is None else round(llm_latency_ms, 3)
            ),
            total_latency_ms=round(resolved_total, 3),
            error=error,
            episode_id=episode_id,
            new_episode=new_episode,
            continuity_reason=continuity_reason,
            continuity_probability=continuity_probability,
            dry_run=dry_run,
            trace_id=resolved_trace_id,
            reply_db_id=reply_db_id,
            reply_to_msg_id=resolved_reply_to,
            persona_id=persona_id,
            has_payload=has_payload,
            source=source,
            skip_reason=skip_reason,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this trace entry into a JSON-compatible dictionary."""
        data = asdict(self)
        for key in (
            "trace_id",
            "reply_db_id",
            "reply_to_msg_id",
            "persona_id",
            "skip_reason",
        ):
            if data[key] in (None, ""):
                data.pop(key, None)
        return data


def _rotate_trace_files_sync(path: Path, backup_count: int) -> None:
    if backup_count < 1:
        return
    for idx in range(backup_count - 1, 0, -1):
        src = Path(f"{path}.{idx}")
        dst = Path(f"{path}.{idx + 1}")
        if src.exists():
            src.replace(dst)
    if path.exists():
        path.replace(Path(f"{path}.1"))


def _append_line_sync(
    path: Path,
    line: str,
    *,
    max_bytes: int = 0,
    backup_count: int = 5,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if max_bytes > 0 and backup_count >= 1 and path.exists():
        line_bytes = len(line.encode("utf-8"))
        if path.stat().st_size + line_bytes > max_bytes:
            _rotate_trace_files_sync(path, backup_count)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def _read_tail_lines(path: Path, max_bytes: int = 4 * 1024 * 1024) -> list[str]:
    if not path.exists() or not path.is_file():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
                fh.readline()
            return fh.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return []


def read_recent_traces(
    path: Path,
    *,
    session_key: str = "",
    reason: str = "",
    only_replied: bool = False,
    only_errors: bool = False,
    q: str = "",
    limit: int = 100,
) -> dict[str, Any]:
    """Read recent trace JSONL records from ``path`` (and ``path.1`` if needed)."""
    raw_lines = _read_tail_lines(path)
    min_desired = max(limit, 200)
    for backup_idx in (1, 2):
        if len(raw_lines) >= min_desired:
            break
        backup = Path(f"{path}.{backup_idx}")
        if backup.exists():
            raw_lines = _read_tail_lines(backup) + raw_lines

    records: list[dict[str, Any]] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)

    replied_count = sum(1 for r in records if r.get("reply_sent"))
    shadow_count = sum(1 for r in records if r.get("shadow"))
    filtered_count = sum(
        1 for r in records if not r.get("should_reply") and not r.get("shadow")
    )
    error_count = sum(1 for r in records if r.get("error"))
    latencies = [
        float(r["total_latency_ms"])
        for r in records
        if isinstance(r.get("total_latency_ms"), (int, float))
    ]
    avg_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    stats = {
        "total": len(records),
        "replied_count": replied_count,
        "filtered_count": filtered_count,
        "shadow_count": shadow_count,
        "error_count": error_count,
        "avg_latency_ms": avg_latency_ms,
    }

    if limit <= 0:
        return {"entries": [], "stats": stats}

    sk_needle = session_key.strip().lower()
    reason_needle = reason.strip().lower()
    q_needle = q.strip().lower()

    entries: list[dict[str, Any]] = []
    for rec in reversed(records):
        if sk_needle and sk_needle not in str(rec.get("session_key", "")).lower():
            continue
        if reason_needle and reason_needle not in str(rec.get("reason", "")).lower():
            continue
        if only_replied and not rec.get("reply_sent"):
            continue
        if only_errors and not rec.get("error"):
            continue
        if q_needle:
            haystack = json.dumps(rec, ensure_ascii=False).lower()
            if q_needle not in haystack:
                continue
        entries.append(rec)
        if len(entries) >= limit:
            break

    return {"entries": entries, "stats": stats}


class TraceLogger:
    """Async append-only JSONL trace writer serialized by an :class:`asyncio.Lock`.

    Args:
        config: :class:`spectra.config.TraceConfig` specifying enabled flag and
            destination file path.
    """

    def __init__(self, config: TraceConfig) -> None:
        self._config = config
        self._lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        """Return whether trace logging is enabled."""
        return self._config.enabled

    @property
    def path(self) -> Path:
        """Return the configured JSONL trace file path."""
        return self._config.path

    async def write(self, entry: TraceEntry) -> None:
        """Serialize ``entry`` and append it as one UTF-8 JSON line.

        Swallows :class:`OSError` with a warning log so filesystem errors never
        disrupt live chat processing.
        """
        if not self._config.enabled:
            return
        payload = json.dumps(
            entry.to_dict(),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        line = payload.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + "\n"
        async with self._lock:
            try:
                await asyncio.to_thread(
                    _append_line_sync,
                    self._config.path,
                    line,
                    max_bytes=self._config.max_bytes,
                    backup_count=self._config.backup_count,
                )
            except OSError as exc:
                logger.warning(
                    "Failed to write trace entry to %s: %s",
                    self._config.path,
                    exc,
                )


class TracePayloadStore:
    """SQLite store for zlib-compressed full-pipeline debug trace payloads."""

    def __init__(
        self,
        db: Database,
        *,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self._db = db
        self._time_fn = time_fn

    async def init(self) -> None:
        """Apply schema migrations for the ``trace_payloads`` module."""
        await self._db.migrate("trace_payloads", _TRACE_PAYLOAD_MIGRATIONS)

    async def save_payload(
        self,
        entry: TraceEntry,
        payload: dict[str, Any],
        *,
        max_entries: int = 2000,
        max_rows: int | None = None,
        created_at: int | None = None,
    ) -> str:
        """Compress, upsert, and prune full trace payloads in SQLite."""
        trace_id = (entry.trace_id or "").strip() or new_trace_id()
        ts = int(self._time_fn()) if created_at is None else int(created_at)
        effective_max = int(max_entries if max_rows is None else max_rows)
        summary = {**entry.to_dict(), "trace_id": trace_id, "has_payload": True}
        summary_json = json.dumps(
            summary, ensure_ascii=False, separators=(",", ":"), default=str
        )
        batch_json = json.dumps(
            [int(m) for m in entry.batch_db_ids], separators=(",", ":")
        )
        compressed = zlib.compress(
            json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"), default=str
            ).encode("utf-8"),
            level=6,
        )

        async with self._db.transaction() as tx:
            await tx.execute(
                """
                INSERT INTO trace_payloads (
                    trace_id, session_key, reply_db_id, batch_db_ids_json,
                    source, reason, created_at, summary_json, payload_zlib
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    session_key=excluded.session_key, reply_db_id=excluded.reply_db_id,
                    batch_db_ids_json=excluded.batch_db_ids_json,
                    source=excluded.source, reason=excluded.reason,
                    created_at=excluded.created_at, summary_json=excluded.summary_json,
                    payload_zlib=excluded.payload_zlib
                """,
                (
                    trace_id,
                    entry.session_key,
                    entry.reply_db_id,
                    batch_json,
                    entry.source,
                    entry.reason,
                    ts,
                    summary_json,
                    compressed,
                ),
            )
            if effective_max > 0:
                await tx.execute(
                    "DELETE FROM trace_payloads WHERE rowid NOT IN ("
                    "SELECT rowid FROM trace_payloads "
                    "ORDER BY created_at DESC, rowid DESC LIMIT ?)",
                    (effective_max,),
                )
        return trace_id

    async def get_payload(self, trace_id: str) -> dict[str, Any] | None:
        """Return decompressed ``{"summary": ..., "payload": ...}`` or ``None``."""
        tid = trace_id.strip()
        if not tid:
            return None
        row = await self._db.fetchone(
            "SELECT summary_json, payload_zlib FROM trace_payloads WHERE trace_id = ?",
            (tid,),
        )
        if row is None:
            return None
        try:
            summary = json.loads(str(row["summary_json"]))
            raw_bytes = zlib.decompress(bytes(row["payload_zlib"]))
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (ValueError, zlib.error, UnicodeDecodeError) as exc:
            logger.warning("Failed to decode trace payload %s: %s", tid, exc)
            return None
        return {"summary": summary, "payload": payload}

    async def list_summaries_for_session_msgs(
        self,
        session_key: str,
        msg_ids: Sequence[int],
    ) -> list[dict[str, Any]]:
        """Return parsed summary dicts matching any ID in ``msg_ids`` for a session."""
        id_set = {int(mid) for mid in msg_ids}
        if not id_set or not session_key.strip():
            return []
        rows = await self._db.fetchall(
            """
            SELECT reply_db_id, batch_db_ids_json, summary_json
            FROM trace_payloads
            WHERE session_key = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (session_key.strip(),),
        )
        matched: list[dict[str, Any]] = []
        for row in rows:
            hit = row["reply_db_id"] is not None and int(row["reply_db_id"]) in id_set
            if not hit:
                try:
                    batch_ids = json.loads(str(row["batch_db_ids_json"]))
                except ValueError:
                    batch_ids = []
                if isinstance(batch_ids, list) and any(
                    isinstance(mid, int) and mid in id_set for mid in batch_ids
                ):
                    hit = True
            if not hit:
                continue
            try:
                summary = json.loads(str(row["summary_json"]))
            except ValueError:
                continue
            if isinstance(summary, dict):
                matched.append(summary)
        return matched

    async def list_summaries_for_session_range(
        self,
        session_key: str,
        min_msg_id: int,
        max_msg_id: int,
    ) -> list[dict[str, Any]]:
        """Return summary dicts linked to messages in ``[min_msg_id, max_msg_id]``."""
        lo = int(min_msg_id)
        hi = int(max_msg_id)
        sk = session_key.strip()
        if hi < lo or not sk:
            return []
        rows = await self._db.fetchall(
            """
            SELECT reply_db_id, batch_db_ids_json, summary_json
            FROM trace_payloads
            WHERE session_key = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (sk,),
        )
        matched: list[dict[str, Any]] = []
        for row in rows:
            reply_raw = row["reply_db_id"]
            hit = reply_raw is not None and lo <= int(reply_raw) <= hi
            if not hit:
                try:
                    batch_ids = json.loads(str(row["batch_db_ids_json"]))
                except ValueError:
                    batch_ids = []
                if isinstance(batch_ids, list) and any(
                    isinstance(mid, int) and lo <= mid <= hi for mid in batch_ids
                ):
                    hit = True
            if not hit:
                continue
            try:
                summary = json.loads(str(row["summary_json"]))
            except ValueError:
                continue
            if isinstance(summary, dict):
                matched.append(summary)
        return matched
