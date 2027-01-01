"""SQLite gzip-backed unified model call ledger (``model_calls``)."""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import queue
import sqlite3
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from spectra.db import build_readonly_sqlite_uri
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
    cache_creation_tokens INTEGER NOT NULL DEFAULT 0,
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
_META_COLS_LEGACY = (
    "id, trace_id, session_key, scene, role_label, protocol, provider_host, "
    "endpoint_path, model, status, http_status, started_at, latency_ms, "
    "input_tokens, cached_tokens, output_tokens, reasoning_tokens, error_code"
)
_META_COLS = (
    "id, trace_id, session_key, scene, role_label, protocol, provider_host, "
    "endpoint_path, model, status, http_status, started_at, latency_ms, "
    "input_tokens, cached_tokens, cache_creation_tokens, output_tokens, "
    "reasoning_tokens, error_code"
)
_INSERT_SQL = (
    f"INSERT INTO model_calls ({_META_COLS}, payload_gz) "
    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
)
_INSERT_AUTO_SQL = (
    f"INSERT INTO model_calls ({_META_COLS[4:]}, payload_gz) "
    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
)
_DEFAULT_QUEUE_MAXSIZE = 2048
_DEFAULT_BUSY_TIMEOUT_MS = 2000
_DEFAULT_PROTECTED_MAX_ROWS = 2000
_DEFAULT_EMBEDDING_MAX_ROWS = 2000
_CLOSE_JOIN_TIMEOUT_SEC = 5.0
_FLUSH_TIMEOUT_SEC = 2.5
_STOP_SENTINEL = object()
PROTECTED_BACKGROUND_SCENES: frozenset[str] = frozenset(
    {
        "diary_session",
        "diary_summary",
        "jev_diary",
        "signature",
        "profile_observe",
        "profile_synthesis",
        "profile_compress",
        "memory_extract",
        "critic_gate",
        "owner_notify",
        "bedtime_goodnight",
        "proactive",
        "jev_sticker",
        "jev_sticker_collect",
        "sticker_agent",
        "sticker_agent_vision",
        "sticker_ai_edit",
        "sticker_ai_edit_vision",
        "vision_sticker",
        "embedding_sticker",
        "embedding_sticker_reembed",
        "kb_web_distill",
        "kb_public_ref_fallback",
        "kb_same_referent",
        "embedding_kb",
        "detective_extract",
        "detective_verify",
        "preset_test",
    }
)
EMBEDDING_BUCKET_SCENES: frozenset[str] = frozenset({"embedding_memory"})
_PROTECTED_SCENES_TUPLE: tuple[str, ...] = tuple(sorted(PROTECTED_BACKGROUND_SCENES))
_PROTECTED_SCENES_PH: str = ",".join("?" for _ in _PROTECTED_SCENES_TUPLE)
_EMBEDDING_SCENES_TUPLE: tuple[str, ...] = tuple(sorted(EMBEDDING_BUCKET_SCENES))
_EMBEDDING_SCENES_PH: str = ",".join("?" for _ in _EMBEDDING_SCENES_TUPLE)
_NON_NORMAL_SCENES_TUPLE: tuple[str, ...] = tuple(
    sorted(PROTECTED_BACKGROUND_SCENES | EMBEDDING_BUCKET_SCENES)
)
_NON_NORMAL_SCENES_PH: str = ",".join("?" for _ in _NON_NORMAL_SCENES_TUPLE)
_PROFILE_TRACE_SCENES: tuple[str, ...] = (
    "profile_synthesis",
    "profile_compress",
    "profile_observe",
    "memory_extract",
)
_PROFILE_TRACE_SCENES_PH: str = ",".join("?" for _ in _PROFILE_TRACE_SCENES)
BACKGROUND_TRACE_PREFIXES: tuple[str, ...] = (
    "diary:",
    "profile:",
    "memory:",
    "kb:",
    "detective:",
    "reembed:",
    "sticker:",
    "sticker_collect:",
    "sticker_agent:",
    "sticker_ai:",
    "preset_test:",
)
_LEGACY_DIARY_WINDOW_SEC = 600.0
_CAPTURED_CALL_IDS_VAR: ContextVar[list[int] | None] = ContextVar(
    "spectra_captured_model_call_ids", default=None
)


def is_background_trace_id(trace_id: str | None) -> bool:
    """Return True if ``trace_id`` is a legacy or structured background trace."""
    tid = (trace_id or "").strip()
    return (not tid) or tid.startswith(BACKGROUND_TRACE_PREFIXES)


def _summarize_trace_run(
    trace_id: str,
    calls: list[dict[str, Any]],
    *,
    legacy: bool = False,
) -> dict[str, Any]:
    ordered = sorted(calls, key=lambda c: int(c.get("id") or 0))
    started_at = min((float(c.get("started_at") or 0.0) for c in ordered), default=0.0)
    ended_at = max(
        (
            float(c.get("started_at") or 0.0)
            + float(c.get("latency_ms") or 0.0) / 1000.0
            for c in ordered
        ),
        default=started_at,
    )
    return {
        "trace_id": trace_id,
        "legacy": bool(legacy),
        "started_at": started_at,
        "ended_at": ended_at,
        "call_count": len(ordered),
        "total_latency_ms": round(
            sum(float(c.get("latency_ms") or 0.0) for c in ordered), 3
        ),
        "total_input_tokens": sum(int(c.get("input_tokens") or 0) for c in ordered),
        "total_cached_tokens": sum(int(c.get("cached_tokens") or 0) for c in ordered),
        "total_cache_creation_tokens": sum(
            int(c.get("cache_creation_tokens") or 0) for c in ordered
        ),
        "total_output_tokens": sum(int(c.get("output_tokens") or 0) for c in ordered),
        "total_reasoning_tokens": sum(
            int(c.get("reasoning_tokens") or 0) for c in ordered
        ),
        "error_count": sum(1 for c in ordered if str(c.get("status") or "") != "ok"),
        "stages": list(
            dict.fromkeys(str(c.get("scene") or "unknown") for c in ordered)
        ),
        "calls": ordered,
    }


def _in_running_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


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
    d["cache_creation_tokens"] = int(d.get("cache_creation_tokens") or 0)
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
        self,
        db_path: str | Path,
        *,
        max_rows: int = 8000,
        protected_max_rows: int | None = None,
        embedding_max_rows: int | None = None,
        prune_every: int = 50,
        queue_maxsize: int = _DEFAULT_QUEUE_MAXSIZE,
        busy_timeout_ms: int = _DEFAULT_BUSY_TIMEOUT_MS,
        read_only: bool = False,
        immutable: bool = False,
    ) -> None:
        raw = str(db_path).strip()
        self._is_memory = raw == ":memory:"
        self._db_path = raw if self._is_memory else str(Path(raw))
        self._read_only = bool(read_only)
        self._immutable = bool(immutable) if self._read_only else False
        self._sqlite_uri: str | None = (
            build_readonly_sqlite_uri(Path(self._db_path), immutable=self._immutable)
            if self._read_only and not self._is_memory
            else None
        )
        self._max_rows = int(max_rows)
        self._protected_max_rows = (
            max(0, int(protected_max_rows))
            if protected_max_rows is not None
            else _DEFAULT_PROTECTED_MAX_ROWS
        )
        self._embedding_max_rows = (
            max(0, int(embedding_max_rows))
            if embedding_max_rows is not None
            else _DEFAULT_EMBEDDING_MAX_ROWS
        )
        self._prune_every = max(1, int(prune_every))
        self._queue_maxsize = max(1, int(queue_maxsize))
        self._busy_timeout_ms = max(
            1, min(_DEFAULT_BUSY_TIMEOUT_MS, int(busy_timeout_ms))
        )
        self._lock = threading.Lock()
        self._id_lock = threading.Lock()
        self._write_count = 0
        self._pending_writes = 0
        self._next_id = 0
        self._closed = False
        self._mem_conn: sqlite3.Connection | None = None
        self._initialized = False
        self._has_cache_creation_col: bool | None = None
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self._queue_maxsize)
        self._writer_thread: threading.Thread | None = None
        if self._read_only:
            self._initialized = True
            return
        try:
            with self._lock, self._connection() as conn:
                self._ensure_schema(conn)
                conn.commit()
                self._seed_next_id(conn)
                self._initialized = True
        except Exception:
            logger.warning("Failed to init model_calls table.", exc_info=True)
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name="spectra-model-calls-writer",
            daemon=True,
        )
        self._writer_thread.start()

    @property
    def db_path(self) -> str:
        """Return the configured database path."""
        return self._db_path

    @property
    def read_only(self) -> bool:
        """Return whether this store is opened in read-only mode."""
        return self._read_only

    @property
    def sqlite_uri(self) -> str | None:
        """Return the read-only SQLite URI when opened in read-only mode."""
        return self._sqlite_uri

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        """Create ``model_calls`` and idempotently migrate missing columns."""
        conn.executescript(_SCHEMA_SQL)
        cols = {
            str(r[1]) for r in conn.execute("PRAGMA table_info(model_calls)").fetchall()
        }
        if "cache_creation_tokens" not in cols:
            conn.execute(
                "ALTER TABLE model_calls "
                "ADD COLUMN cache_creation_tokens INTEGER NOT NULL DEFAULT 0"
            )
        self._has_cache_creation_col = True

    def _meta_cols_for(self, conn: sqlite3.Connection) -> str:
        """Return SELECT column list compatible with old read-only DB schemas."""
        if self._has_cache_creation_col is None:
            rows = conn.execute("PRAGMA table_info(model_calls)").fetchall()
            if not rows:
                return _META_COLS_LEGACY
            self._has_cache_creation_col = any(
                str(r[1]) == "cache_creation_tokens" for r in rows
            )
        return _META_COLS if self._has_cache_creation_col else _META_COLS_LEGACY

    def _seed_next_id(self, conn: sqlite3.Connection) -> None:
        row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM model_calls").fetchone()
        max_id = int(row[0]) if row and row[0] is not None else 0
        try:
            seq_row = conn.execute(
                "SELECT seq FROM sqlite_sequence WHERE name = 'model_calls'"
            ).fetchone()
            if seq_row and seq_row[0] is not None:
                max_id = max(max_id, int(seq_row[0]))
        except sqlite3.OperationalError:
            pass
        with self._id_lock:
            if max_id > self._next_id:
                self._next_id = max_id

    def flush(self, timeout: float = _FLUSH_TIMEOUT_SEC) -> bool:
        """Wait for currently queued writes to finish (up to ``timeout`` seconds)."""
        if self._read_only:
            return True
        with self._id_lock:
            if self._pending_writes <= 0:
                return True
        if self._writer_thread is None or not self._writer_thread.is_alive():
            return False
        deadline = time.monotonic() + max(0.0, float(timeout))
        done = threading.Event()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                self._queue.put(("flush", done), timeout=min(0.1, remaining))
                break
            except queue.Full:
                if not self._writer_thread.is_alive():
                    return False
        remaining = max(0.0, deadline - time.monotonic())
        return done.wait(timeout=remaining)

    def close(self, *, timeout: float = _CLOSE_JOIN_TIMEOUT_SEC) -> None:
        """Drain queued writes, stop the background writer thread, and close DB."""
        with self._id_lock:
            if self._closed:
                return
            self._closed = True
        if self._read_only:
            return
        deadline = time.monotonic() + max(0.1, float(timeout))
        enqueued = False
        while time.monotonic() < deadline:
            try:
                self._queue.put(_STOP_SENTINEL, timeout=0.1)
                enqueued = True
                break
            except queue.Full:
                try:
                    dropped = self._queue.get_nowait()
                    if isinstance(dropped, tuple) and dropped:
                        if dropped[0] == "flush" and isinstance(
                            dropped[1], threading.Event
                        ):
                            dropped[1].set()
                        else:
                            if (
                                dropped[0] == "attach"
                                and len(dropped) >= 5
                                and isinstance(dropped[4], threading.Event)
                            ):
                                dropped[4].set()
                            with self._id_lock:
                                self._pending_writes = max(0, self._pending_writes - 1)
                    self._queue.task_done()
                    logger.warning(
                        "Dropped queued model_calls write while closing full queue."
                    )
                except queue.Empty:
                    pass
        if not enqueued:
            logger.warning(
                "Timed out enqueuing stop sentinel for ModelCallStore writer."
            )
        remaining = max(0.0, deadline - time.monotonic())
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=remaining)
            if self._writer_thread.is_alive():
                logger.warning(
                    "ModelCallStore writer thread did not exit within %.1fs.",
                    timeout,
                )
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
                if self._closed:
                    raise sqlite3.ProgrammingError(
                        "Cannot operate on a closed database."
                    )
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._mem_conn.row_factory = sqlite3.Row
            yield self._mem_conn
            return
        if self._read_only and self._sqlite_uri is not None:
            timeout_sec = self._busy_timeout_ms / 1000.0
            conn = sqlite3.connect(
                self._sqlite_uri,
                uri=True,
                timeout=timeout_sec,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA query_only=ON")
                if not self._immutable:
                    conn.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
                yield conn
            finally:
                conn.close()
            return
        path = Path(self._db_path)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        timeout_sec = self._busy_timeout_ms / 1000.0
        conn = sqlite3.connect(
            self._db_path, timeout=timeout_sec, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
            if not self._initialized:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
        finally:
            conn.close()

    def _writer_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP_SENTINEL:
                self._queue.task_done()
                break
            is_write = not (isinstance(item, tuple) and item and item[0] == "flush")
            try:
                self._handle_write_item(item)
            except Exception:
                logger.warning("Failed to process model_calls write.", exc_info=True)
            finally:
                if is_write:
                    with self._id_lock:
                        self._pending_writes = max(0, self._pending_writes - 1)
                self._queue.task_done()

    def _handle_write_item(self, item: Any) -> None:
        if not isinstance(item, tuple) or not item:
            return
        kind = item[0]
        if kind == "flush":
            ev: threading.Event = item[1]
            ev.set()
            return
        if kind == "insert":
            _, row_id, event = item
            self._exec_insert(row_id, event)
            return
        if kind == "attach":
            _, ids, tid, sk, ev_opt, result_box = item
            updated = self._exec_attach(ids, tid, sk)
            if result_box is not None:
                result_box.append(updated)
            if ev_opt is not None:
                ev_opt.set()

    def _exec_insert(self, row_id: int, event: ModelCallEvent) -> None:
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
            "reasoning_content": sanitize_text_for_trace(event.reasoning_content or ""),
            "output_text": sanitize_text_for_trace(event.output_text or ""),
            "tool_calls": (
                sanitize_payload_for_trace(raw_tc) if raw_tc is not None else None
            ),
            "error_body": sanitize_error_body(event.error_body or ""),
        }
        gz = gzip.compress(
            json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            ),
            compresslevel=6,
        )
        u = event.usage
        base_params = (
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
            int(u.cache_creation_tokens),
            int(u.output_tokens),
            int(u.reasoning_tokens),
            str(event.error_code or ""),
            sqlite3.Binary(gz),
        )
        with self._lock, self._connection() as conn:
            if not self._initialized:
                self._ensure_schema(conn)
                self._initialized = True
            try:
                conn.execute(_INSERT_SQL, (row_id, *base_params))
            except sqlite3.IntegrityError:
                cur = conn.execute(_INSERT_AUTO_SQL, base_params)
                if cur.lastrowid is not None:
                    with self._id_lock:
                        self._next_id = max(self._next_id, int(cur.lastrowid))
            self._write_count += 1
            if self._max_rows > 0 and self._write_count % self._prune_every == 0:
                self._prune_rows(conn)
            conn.commit()

    def _prune_rows(self, conn: sqlite3.Connection) -> None:
        """Prune protected, embedding_memory, and normal rows in 3 buckets."""
        protected_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM model_calls "
                f"WHERE scene IN ({_PROTECTED_SCENES_PH})",
                _PROTECTED_SCENES_TUPLE,
            ).fetchone()[0]
        )
        if (p_excess := protected_cnt - self._protected_max_rows) > 0:
            conn.execute(
                "DELETE FROM model_calls WHERE id IN ("
                f"SELECT id FROM model_calls WHERE scene IN ({_PROTECTED_SCENES_PH}) "
                "ORDER BY id ASC LIMIT ?)",
                (*_PROTECTED_SCENES_TUPLE, p_excess),
            )

        embedding_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM model_calls "
                f"WHERE scene IN ({_EMBEDDING_SCENES_PH})",
                _EMBEDDING_SCENES_TUPLE,
            ).fetchone()[0]
        )
        if (e_excess := embedding_cnt - self._embedding_max_rows) > 0:
            conn.execute(
                "DELETE FROM model_calls WHERE id IN ("
                "SELECT id FROM model_calls "
                f"WHERE scene IN ({_EMBEDDING_SCENES_PH}) "
                "ORDER BY id ASC LIMIT ?)",
                (*_EMBEDDING_SCENES_TUPLE, e_excess),
            )

        normal_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM model_calls "
                f"WHERE scene NOT IN ({_NON_NORMAL_SCENES_PH})",
                _NON_NORMAL_SCENES_TUPLE,
            ).fetchone()[0]
        )
        if (n_excess := normal_cnt - self._max_rows) > 0:
            conn.execute(
                "DELETE FROM model_calls WHERE id IN ("
                "SELECT id FROM model_calls "
                f"WHERE scene NOT IN ({_NON_NORMAL_SCENES_PH}) "
                "ORDER BY id ASC LIMIT ?)",
                (*_NON_NORMAL_SCENES_TUPLE, n_excess),
            )

    def _exec_attach(self, ids: list[int], tid: str, sk: str | None) -> int:
        updated = 0
        try:
            with self._lock, self._connection() as conn:
                if not self._initialized:
                    self._ensure_schema(conn)
                    self._initialized = True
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

    def record(self, event: ModelCallEvent) -> int | None:
        """Enqueue a :class:`ModelCallEvent` for async persistence and return its ID.

        Never blocks on SQLite I/O; drops the event with a warning if the bounded
        write queue is full or the store is already closed.
        """
        if self._read_only:
            return None
        try:
            with self._id_lock:
                if self._closed:
                    return None
                candidate_id = self._next_id + 1
                try:
                    self._queue.put_nowait(("insert", candidate_id, event))
                except queue.Full:
                    logger.warning(
                        "ModelCallStore write queue full (maxsize=%d); "
                        "dropping event scene=%s.",
                        self._queue_maxsize,
                        getattr(event, "scene", "unknown"),
                    )
                    return None
                self._next_id = candidate_id
                self._pending_writes += 1
                row_id = candidate_id
            if (bucket := _CAPTURED_CALL_IDS_VAR.get()) is not None:
                bucket.append(row_id)
            return row_id
        except Exception:
            logger.warning("Failed to enqueue model call.", exc_info=True)
            return None

    def attach_trace_id(
        self,
        call_ids: Sequence[int],
        trace_id: str,
        session_key: str | None = None,
    ) -> int:
        if self._read_only:
            return 0
        tid = (trace_id or "").strip()
        ids = [
            int(c)
            for c in dict.fromkeys(call_ids)
            if isinstance(c, int) and not isinstance(c, bool) and c > 0
        ]
        if not tid or not ids:
            return 0
        sk = (session_key or "").strip() or None
        in_loop = _in_running_event_loop()
        done_ev = None if in_loop else threading.Event()
        result_box: list[int] | None = None if in_loop else []
        with self._id_lock:
            if self._closed:
                return 0
            try:
                self._queue.put_nowait(("attach", ids, tid, sk, done_ev, result_box))
            except queue.Full:
                logger.warning(
                    "ModelCallStore write queue full (maxsize=%d); "
                    "dropping attach_trace_id=%s.",
                    self._queue_maxsize,
                    tid,
                )
                return 0
            self._pending_writes += 1
        if in_loop:
            return len(ids)
        assert done_ev is not None and result_box is not None
        if done_ev.wait(timeout=_FLUSH_TIMEOUT_SEC) and result_box:
            return result_box[0]
        return 0

    def get_calls_by_trace_id(
        self, trace_id: str, *, include_payload: bool = True
    ) -> list[dict[str, Any]]:
        tid = (trace_id or "").strip()
        if not tid:
            return []
        self.flush()
        try:
            with self._lock, self._connection() as conn:
                meta_cols = self._meta_cols_for(conn)
                cols = f"{meta_cols}, payload_gz" if include_payload else meta_cols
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
        self.flush()
        try:
            with self._lock, self._connection() as conn:
                meta_cols = self._meta_cols_for(conn)
                for i in range(0, len(tids), 500):
                    chunk = tids[i : i + 500]
                    ph = ",".join("?" for _ in chunk)
                    rows = conn.execute(
                        f"SELECT {meta_cols} FROM model_calls "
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
            prefix_clauses = " OR ".join(
                "substr(trace_id, 1, ?) = ?" for _ in BACKGROUND_TRACE_PREFIXES
            )
            clauses.append(f"(trace_id IS NULL OR trace_id = '' OR {prefix_clauses})")
            for prefix in BACKGROUND_TRACE_PREFIXES:
                params.extend((len(prefix), prefix))
        if errors_only:
            clauses.append("status != 'ok'")
        if before_id is not None:
            clauses.append("id < ?")
            params.append(int(before_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(500, int(limit))))
        self.flush()
        try:
            with self._lock, self._connection() as conn:
                meta_cols = self._meta_cols_for(conn)
                rows = conn.execute(
                    f"SELECT {meta_cols} FROM model_calls {where} "
                    "ORDER BY id DESC LIMIT ?",
                    params,
                ).fetchall()
            return [_row_to_meta(r) for r in rows]
        except Exception:
            return []

    def list_diary_trace_runs(self, diary_date: str) -> list[dict[str, Any]]:
        """Group model calls for ``diary_date`` into chronological pipeline runs.

        Supports both unified ``diary:<date>:<hex>`` trace runs and legacy
        ``trace_id IS NULL`` diary runs (merging ``diary_session`` calls within
        ±10 minutes of legacy ``diary:<date>`` / ``signature:<date>`` anchors).
        """
        target = (diary_date or "").strip()
        if not target:
            return []
        self.flush()
        try:
            with self._lock, self._connection() as conn:
                meta_cols = self._meta_cols_for(conn)
                modern_rows = conn.execute(
                    f"SELECT {meta_cols} FROM model_calls "
                    "WHERE trace_id LIKE ? ORDER BY id ASC",
                    (f"diary:{target}:%",),
                ).fetchall()
                legacy_anchors = conn.execute(
                    f"SELECT {meta_cols} FROM model_calls "
                    "WHERE (trace_id IS NULL OR trace_id = '') "
                    "AND session_key IN (?, ?) ORDER BY id ASC",
                    (f"diary:{target}", f"signature:{target}"),
                ).fetchall()
                legacy_sessions: list[sqlite3.Row] = []
                if legacy_anchors:
                    min_ts = (
                        min(float(r["started_at"] or 0.0) for r in legacy_anchors)
                        - _LEGACY_DIARY_WINDOW_SEC
                    )
                    max_ts = (
                        max(float(r["started_at"] or 0.0) for r in legacy_anchors)
                        + _LEGACY_DIARY_WINDOW_SEC
                    )
                    legacy_sessions = conn.execute(
                        f"SELECT {meta_cols} FROM model_calls "
                        "WHERE (trace_id IS NULL OR trace_id = '') "
                        "AND scene = 'diary_session' "
                        "AND started_at >= ? AND started_at <= ? "
                        "ORDER BY id ASC",
                        (min_ts, max_ts),
                    ).fetchall()
        except Exception:
            return []

        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in modern_rows:
            meta = _row_to_meta(row)
            tid = str(meta.get("trace_id") or "").strip()
            if tid:
                grouped.setdefault(tid, []).append(meta)

        runs: list[dict[str, Any]] = [
            _summarize_trace_run(tid, calls, legacy=False)
            for tid, calls in grouped.items()
        ]

        if legacy_anchors:
            by_id: dict[int, dict[str, Any]] = {}
            for row in (*legacy_anchors, *legacy_sessions):
                meta = _row_to_meta(row)
                by_id[int(meta["id"])] = meta
            if by_id:
                runs.append(
                    _summarize_trace_run(
                        f"legacy:diary:{target}",
                        list(by_id.values()),
                        legacy=True,
                    )
                )

        runs.sort(
            key=lambda r: (
                float(r["started_at"]),
                max((int(c["id"]) for c in r["calls"]), default=0),
            ),
            reverse=True,
        )
        return runs

    def list_profile_trace_runs(
        self, session_key: str, *, limit: int = 40
    ) -> list[dict[str, Any]]:
        """List recent profile synthesis / observation / memory extraction runs."""
        sk = (session_key or "").strip()
        if not sk:
            return []
        cap = max(1, min(100, int(limit)))
        self.flush()
        try:
            with self._lock, self._connection() as conn:
                meta_cols = self._meta_cols_for(conn)
                rows = conn.execute(
                    f"SELECT {meta_cols} FROM model_calls "
                    f"WHERE session_key = ? AND scene IN ({_PROFILE_TRACE_SCENES_PH}) "
                    "ORDER BY id DESC LIMIT ?",
                    (sk, *_PROFILE_TRACE_SCENES, cap),
                ).fetchall()
        except Exception:
            return []

        grouped: dict[str, list[dict[str, Any]]] = {}
        runs: list[dict[str, Any]] = []
        for row in rows:
            meta = _row_to_meta(row)
            tid = str(meta.get("trace_id") or "").strip()
            if tid:
                grouped.setdefault(tid, []).append(meta)
            else:
                runs.append(
                    _summarize_trace_run(
                        f"legacy:call:{meta['id']}",
                        [meta],
                        legacy=True,
                    )
                )
        for tid, calls in grouped.items():
            runs.append(_summarize_trace_run(tid, calls, legacy=False))

        runs.sort(
            key=lambda r: (
                float(r["started_at"]),
                max((int(c["id"]) for c in r["calls"]), default=0),
            ),
            reverse=True,
        )
        return runs

    def get_call_detail(self, call_id: int) -> dict[str, Any] | None:
        self.flush()
        try:
            with self._lock, self._connection() as conn:
                meta_cols = self._meta_cols_for(conn)
                row = conn.execute(
                    f"SELECT {meta_cols}, payload_gz FROM model_calls WHERE id = ?",
                    (int(call_id),),
                ).fetchone()
            return (
                {**_row_to_meta(row), **_decode_payload_gz(row["payload_gz"])}
                if row is not None
                else None
            )
        except Exception:
            return None
