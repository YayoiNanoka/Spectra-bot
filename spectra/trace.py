"""Async structured JSONL trace logger for Spectra-bot.

Writes one self-contained compact JSON line per evaluated message batch so
gate filtering, Jev probabilities, and LLM execution telemetry can be analyzed
offline without affecting online chat reliability.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spectra.config import TraceConfig
from spectra.gate import GateDecision

logger = logging.getLogger(__name__)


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
    ) -> TraceEntry:
        """Build a :class:`TraceEntry` from a :class:`GateDecision` and LLM stats."""
        jev = decision.jev
        resolved_total = (
            decision.decision_latency_ms
            if total_latency_ms is None
            else total_latency_ms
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
            reason=decision.reason,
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
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this trace entry into a JSON-compatible dictionary."""
        return asdict(self)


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
    backup_one = Path(f"{path}.1")
    if len(raw_lines) < min_desired and backup_one.exists():
        raw_lines = _read_tail_lines(backup_one) + raw_lines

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
