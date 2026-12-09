"""SQLite gzip-backed unified model call ledger (``model_calls``)."""

from __future__ import annotations

import gzip
import json
import logging
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from spectra.model_transport import (
    ModelCallEvent,
    sanitize_error_body,
    sanitize_payload_for_trace,
    sanitize_text_for_trace,
)

logger = logging.getLogger(__name__)
_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS model_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT, session_key TEXT,
    scene TEXT NOT NULL, role_label TEXT NOT NULL, protocol TEXT NOT NULL,
    provider_host TEXT NOT NULL DEFAULT '', endpoint_path TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '', status TEXT NOT NULL, http_status INTEGER,
    started_at REAL NOT NULL, latency_ms REAL NOT NULL DEFAULT 0.0,
    input_tokens INTEGER NOT NULL DEFAULT 0, cached_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    error_code TEXT NOT NULL DEFAULT '', payload_gz BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_model_calls_trace_id ON model_calls (trace_id, id);
CREATE INDEX IF NOT EXISTS idx_model_calls_session_time
    ON model_calls (session_key, started_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_model_calls_started_at
    ON model_calls (started_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_model_calls_status_time
    ON model_calls (status, started_at DESC);
"""
_META_COLS = (
    "id, trace_id, session_key, scene, role_label, protocol, provider_host, "
    "endpoint_path, model, status, http_status, started_at, latency_ms, "
    "input_tokens, cached_tokens, output_tokens, reasoning_tokens, error_code"
)
_INSERT_SQL = (
    f"INSERT INTO model_calls ({_META_COLS[4:]}, payload_gz) "
    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
)
_CAPTURED_CALL_IDS_VAR: ContextVar[list[int] | None] = ContextVar(
    "spectra_captured_model_call_ids", default=None
)


@contextmanager
def capture_model_call_ids(bucket: list[int]) -> Iterator[list[int]]:
    """Capture ``model_calls.id`` values recorded within the current async context."""
    tok = _CAPTURED_CALL_IDS_VAR.set(bucket)
    try:
        yield bucket
    finally:
        _CAPTURED_CALL_IDS_VAR.reset(tok)


def _extract_response_tool_calls(res: Any) -> Any:
    if isinstance(res, Mapping) and isinstance(ch := res.get("choices"), list) and ch:
        if isinstance(ch[0], Mapping) and isinstance(
            m := ch[0].get("message"), Mapping
        ):
            return m.get("tool_calls")
    return None


def _row_to_meta(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d.pop("payload_gz", None)
    d["latency_ms"] = round(float(d.get("latency_ms") or 0.0), 3)
    return d


_EMPTY_PAYLOAD: dict[str, Any] = {
    "request": None,
    "response": None,
    "reasoning_content": "",
    "output_text": "",
    "tool_calls": None,
    "error_body": "",
}


def _decode_payload_gz(blob: bytes | bytearray | memoryview | None) -> dict[str, Any]:
    if not blob:
        return dict(_EMPTY_PAYLOAD)
    try:
        data = json.loads(gzip.decompress(bytes(blob)).decode("utf-8"))
        if not isinstance(data, dict):
            return dict(_EMPTY_PAYLOAD)
        return {
            k: (data.get(k) if v is None else str(data.get(k) or ""))
            for k, v in _EMPTY_PAYLOAD.items()
        }
    except Exception:
        logger.warning("Failed to decompress model_calls payload_gz.", exc_info=True)
        return dict(_EMPTY_PAYLOAD)


class ModelCallStore:
    """Thread-safe SQLite ledger for unified model call telemetry and payloads."""

    def __init__(
        self, db_path: str | Path, *, max_rows: int = 5000, prune_every: int = 50
    ) -> None:
        raw = str(db_path).strip()
        self._is_memory = raw == ":memory:"
        self._db_path = raw if self._is_memory else str(Path(raw))
        self._max_rows = max(1, int(max_rows))
        self._prune_every = max(1, int(prune_every))
        self._lock = threading.Lock()
        self._write_count = 0
        self._mem_conn: sqlite3.Connection | None = None
        self._initialized = False
        try:
            with self._lock, self._connection() as conn:
                conn.executescript(_SCHEMA_SQL)
                conn.commit()
                self._initialized = True
        except Exception:
            logger.warning("Failed to init model_calls table.", exc_info=True)

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                conn, self._mem_conn = self._mem_conn, None
                conn.close()

    def __enter__(self) -> ModelCallStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._mem_conn.row_factory = sqlite3.Row
            yield self._mem_conn
            return
        path = Path(self._db_path)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=30000")
            if not self._initialized:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
        finally:
            conn.close()

    def record(self, event: ModelCallEvent) -> int | None:
        """Persist a :class:`ModelCallEvent` and return its new row ID."""
        try:
            res_p = (
                sanitize_payload_for_trace(event.response_payload)
                if event.response_payload is not None
                else None
            )
            raw_tc = (
                event.tool_calls
                if event.tool_calls is not None
                else _extract_response_tool_calls(res_p)
            )
            payload_obj = {
                "request": sanitize_payload_for_trace(event.request_payload),
                "response": res_p,
                "reasoning_content": sanitize_text_for_trace(
                    event.reasoning_content or ""
                ),
                "output_text": sanitize_text_for_trace(event.output_text or ""),
                "tool_calls": (
                    sanitize_payload_for_trace(raw_tc) if raw_tc is not None else None
                ),
                "error_body": sanitize_error_body(event.error_body or ""),
            }
            gz = gzip.compress(
                json.dumps(
                    payload_obj, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8"),
                compresslevel=6,
            )
            u = event.usage
            with self._lock, self._connection() as conn:
                if not self._initialized:
                    conn.executescript(_SCHEMA_SQL)
                    self._initialized = True
                cur = conn.execute(
                    _INSERT_SQL,
                    (
                        (event.trace_id or "").strip() or None,
                        (event.session_key or "").strip() or None,
                        str(event.scene or "unknown"),
                        str(event.role_label or event.scene or "unknown"),
                        str(event.protocol or "openai_chat"),
                        str(event.provider_host or ""),
                        str(event.endpoint_path or ""),
                        str(event.model or ""),
                        str(event.status or "ok"),
                        event.http_status,
                        float(event.started_at),
                        float(event.latency_ms),
                        int(u.input_tokens),
                        int(u.cached_tokens),
                        int(u.output_tokens),
                        int(u.reasoning_tokens),
                        str(event.error_code or ""),
                        sqlite3.Binary(gz),
                    ),
                )
                row_id = int(cur.lastrowid) if cur.lastrowid is not None else None
                self._write_count += 1
                if self._write_count % self._prune_every == 0:
                    cnt = conn.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0]
                    if (excess := int(cnt) - self._max_rows) > 0:
                        conn.execute(
                            "DELETE FROM model_calls WHERE id IN ("
                            "SELECT id FROM model_calls ORDER BY id ASC LIMIT ?)",
                            (excess,),
                        )
                conn.commit()
            if (
                row_id is not None
                and (bucket := _CAPTURED_CALL_IDS_VAR.get()) is not None
            ):
                bucket.append(row_id)
            return row_id
        except Exception:
            logger.warning("Failed to record model call.", exc_info=True)
            return None

    def attach_trace_id(
        self,
        call_ids: Sequence[int],
        trace_id: str,
        session_key: str | None = None,
    ) -> int:
        tid = (trace_id or "").strip()
        ids = [
            int(c)
            for c in dict.fromkeys(call_ids)
            if isinstance(c, int) and not isinstance(c, bool) and c > 0
        ]
        if not tid or not ids:
            return 0
        sk = (session_key or "").strip() or None
        updated = 0
        try:
            with self._lock, self._connection() as conn:
                for i in range(0, len(ids), 500):
                    chunk = ids[i : i + 500]
                    ph = ",".join("?" for _ in chunk)
                    if sk is not None:
                        cur = conn.execute(
                            "UPDATE model_calls SET trace_id = ?, "
                            "session_key = COALESCE(NULLIF(session_key, ''), ?) "
                            f"WHERE id IN ({ph})",
                            [tid, sk, *chunk],
                        )
                    else:
                        cur = conn.execute(
                            f"UPDATE model_calls SET trace_id = ? WHERE id IN ({ph})",
                            [tid, *chunk],
                        )
                    updated += max(0, int(cur.rowcount))
                conn.commit()
                return updated
        except Exception:
            logger.warning("Failed to attach trace_id=%s.", tid, exc_info=True)
            return 0

    def get_calls_by_trace_id(
        self, trace_id: str, *, include_payload: bool = True
    ) -> list[dict[str, Any]]:
        tid = (trace_id or "").strip()
        if not tid:
            return []
        cols = f"{_META_COLS}, payload_gz" if include_payload else _META_COLS
        try:
            with self._lock, self._connection() as conn:
                rows = conn.execute(
                    f"SELECT {cols} FROM model_calls "
                    "WHERE trace_id = ? ORDER BY id ASC",
                    (tid,),
                ).fetchall()
            return [
                (
                    {**_row_to_meta(r), **_decode_payload_gz(r["payload_gz"])}
                    if include_payload
                    else _row_to_meta(r)
                )
                for r in rows
            ]
        except Exception:
            return []

    def get_badges_by_trace_ids(
        self, trace_ids: Sequence[str]
    ) -> dict[str, list[dict[str, Any]]]:
        tids = [t for t in dict.fromkeys(str(x or "").strip() for x in trace_ids) if t]
        if not tids:
            return {}
        res: dict[str, list[dict[str, Any]]] = {t: [] for t in tids}
        try:
            with self._lock, self._connection() as conn:
                for i in range(0, len(tids), 500):
                    chunk = tids[i : i + 500]
                    ph = ",".join("?" for _ in chunk)
                    rows = conn.execute(
                        f"SELECT {_META_COLS} FROM model_calls "
                        f"WHERE trace_id IN ({ph}) ORDER BY id ASC",
                        chunk,
                    ).fetchall()
                    for r in rows:
                        if (tid := str(r["trace_id"] or "")) in res:
                            res[tid].append(_row_to_meta(r))
            return res
        except Exception:
            return res

    def list_calls(
        self,
        *,
        session_key: str | None = None,
        background_only: bool = False,
        scene: str | None = None,
        status: str | None = None,
        errors_only: bool = False,
        limit: int = 50,
        before_id: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        for col, val in (
            ("session_key", session_key),
            ("scene", scene),
            ("status", status),
        ):
            if val and val.strip():
                clauses.append(f"{col} = ?")
                params.append(val.strip())
        if background_only:
            clauses.append("(trace_id IS NULL OR trace_id = '')")
        if errors_only:
            clauses.append("status != 'ok'")
        if before_id is not None:
            clauses.append("id < ?")
            params.append(int(before_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(500, int(limit))))
        try:
            with self._lock, self._connection() as conn:
                rows = conn.execute(
                    f"SELECT {_META_COLS} FROM model_calls {where} "
                    "ORDER BY id DESC LIMIT ?",
                    params,
                ).fetchall()
            return [_row_to_meta(r) for r in rows]
        except Exception:
            return []

    def get_call_detail(self, call_id: int) -> dict[str, Any] | None:
        try:
            with self._lock, self._connection() as conn:
                row = conn.execute(
                    f"SELECT {_META_COLS}, payload_gz FROM model_calls WHERE id = ?",
                    (int(call_id),),
                ).fetchone()
            return (
                {**_row_to_meta(row), **_decode_payload_gz(row["payload_gz"])}
                if row is not None
                else None
            )
        except Exception:
            return None
