"""Runtime logging setup, secret redaction, ring buffer, and log tail reader."""

from __future__ import annotations

import logging
import re
import sys
import threading
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from spectra.config import LoggingConfig

LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

_NOISY_LOGGERS = ("httpx", "httpcore", "hypercorn.access")
_TAIL_READ_MAX_BYTES = 2 * 1024 * 1024  # 2 MiB

_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)[^\s\"',;)}\]]+")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_TVLY_KEY_RE = re.compile(r"\btvly-[A-Za-z0-9_-]{8,}\b")
_FC_KEY_RE = re.compile(r"\bfc-[A-Za-z0-9_-]{8,}\b")
_AUTH_TOKEN_RE = re.compile(
    r"(?i)(['\"]?(?:auth_token|webui_token|access_token|api_key|"
    r"baidu_app_builder_key)['\"]?\s*[:=]\s*['\"]?)[^'\"\s,;)}\]]+"
)

_LOG_LINE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d{3})?)\s+"
    r"(DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+\[([^\]]+)\]\s?(.*)$"
)

_LEVEL_MAP: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def redact_secrets(text: str) -> str:
    """Mask API keys, bearer tokens, and auth tokens in log text."""
    if not text:
        return text
    masked = _BEARER_RE.sub(r"\1***", text)
    masked = _SK_KEY_RE.sub("sk-***", masked)
    masked = _TVLY_KEY_RE.sub("tvly-***", masked)
    masked = _FC_KEY_RE.sub("fc-***", masked)
    masked = _AUTH_TOKEN_RE.sub(r"\1***", masked)
    return masked


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts known secret patterns in log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        redacted = redact_secrets(rendered)
        if redacted != rendered or record.args:
            record.msg = redacted
            record.args = None
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        return True


class _RedactingFormatter(logging.Formatter):
    """Formatter that ensures formatted messages and tracebacks are redacted."""

    def format(self, record: logging.LogRecord) -> str:
        return redact_secrets(super().format(record))


@dataclass(slots=True, frozen=True)
class LogEntry:
    """Single structured runtime log entry captured in memory or from disk."""

    seq: int
    timestamp: str
    level: str
    level_no: int
    logger_name: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this entry to a JSON-compatible dictionary."""
        return asdict(self)


def _resolve_min_level(min_level: str) -> int:
    cleaned = min_level.strip().upper()
    return _LEVEL_MAP.get(cleaned, 0)


class RingBufferLogHandler(logging.Handler):
    """Thread-safe bounded in-memory log handler with monotonic sequence numbers."""

    def __init__(self, capacity: int = 1000) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._entries: deque[LogEntry] = deque(maxlen=max(1, capacity))
        self._next_seq = 1
        self._head_seq = 0
        self._exc_formatter = logging.Formatter()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            ts = datetime.fromtimestamp(record.created).strftime(
                "%Y-%m-%d %H:%M:%S.%f"
            )[:-3]
            msg = record.getMessage()
            if record.exc_info:
                exc_text = record.exc_text or self._exc_formatter.formatException(
                    record.exc_info
                )
                msg = f"{msg}\n{exc_text}" if msg else exc_text
            elif record.exc_text:
                msg = f"{msg}\n{record.exc_text}" if msg else record.exc_text
            safe_msg = redact_secrets(msg)
            with self._lock:
                seq = self._next_seq
                self._next_seq += 1
                self._head_seq = seq
                self._entries.append(
                    LogEntry(
                        seq=seq,
                        timestamp=ts,
                        level=record.levelname,
                        level_no=record.levelno,
                        logger_name=record.name,
                        message=safe_msg,
                    )
                )
        except Exception:
            self.handleError(record)

    def query(
        self,
        *,
        after_seq: int = 0,
        min_level: str = "",
        logger_substr: str = "",
        q: str = "",
        limit: int = 200,
    ) -> tuple[list[dict[str, Any]], int]:
        """Query buffered log entries with optional incremental and text filters."""
        min_level_no = _resolve_min_level(min_level)
        logger_needle = logger_substr.strip().lower()
        q_needle = q.strip().lower()

        with self._lock:
            snapshot = list(self._entries)
            head_seq = self._head_seq

        if limit <= 0:
            return [], head_seq

        matched: list[dict[str, Any]] = []
        for entry in snapshot:
            if entry.seq <= after_seq:
                continue
            if entry.level_no < min_level_no:
                continue
            if logger_needle and logger_needle not in entry.logger_name.lower():
                continue
            if q_needle and (
                q_needle not in entry.message.lower()
                and q_needle not in entry.logger_name.lower()
            ):
                continue
            matched.append(entry.to_dict())

        return matched[-limit:], head_seq

    def clear(self) -> None:
        """Clear all currently buffered log entries (keeping monotonic sequence)."""
        with self._lock:
            self._entries.clear()


def read_log_file_tail(
    path: Path,
    *,
    min_level: str = "",
    logger_substr: str = "",
    q: str = "",
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Read and parse the tail of a rotated log file, grouping tracebacks."""
    if limit <= 0 or not path.exists() or not path.is_file():
        return []

    try:
        file_size = path.stat().st_size
        with path.open("rb") as fh:
            if file_size > _TAIL_READ_MAX_BYTES:
                fh.seek(file_size - _TAIL_READ_MAX_BYTES)
                fh.readline()  # discard partial first line
            raw_text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []

    parsed: list[dict[str, Any]] = []
    for raw_line in raw_text.splitlines():
        match = _LOG_LINE_RE.match(raw_line)
        if match:
            ts, level, logger_name, message = match.groups()
            parsed.append(
                {
                    "timestamp": ts,
                    "level": level,
                    "level_no": _LEVEL_MAP.get(level, logging.INFO),
                    "logger_name": logger_name,
                    "message": message,
                }
            )
        elif parsed:
            parsed[-1]["message"] = f"{parsed[-1]['message']}\n{raw_line}"

    min_level_no = _resolve_min_level(min_level)
    logger_needle = logger_substr.strip().lower()
    q_needle = q.strip().lower()

    filtered: list[dict[str, Any]] = []
    for item in parsed:
        safe_msg = redact_secrets(item["message"])
        if item["level_no"] < min_level_no:
            continue
        if logger_needle and logger_needle not in item["logger_name"].lower():
            continue
        if q_needle and (
            q_needle not in safe_msg.lower()
            and q_needle not in item["logger_name"].lower()
        ):
            continue
        filtered.append(
            {
                "timestamp": item["timestamp"],
                "level": item["level"],
                "level_no": item["level_no"],
                "logger_name": item["logger_name"],
                "message": safe_msg,
            }
        )

    tail = filtered[-limit:]
    return [{"seq": idx + 1, **entry} for idx, entry in enumerate(tail)]


def close_logging() -> None:
    """Remove and close only Spectra-managed handlers on the root logger."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_spectra_managed", False) is True:
            root.removeHandler(handler)
            try:
                handler.flush()
            except Exception:
                pass
            try:
                handler.close()
            except Exception:
                pass


def setup_logging(
    config: LoggingConfig,
    *,
    cli_level_override: str | None = None,
) -> RingBufferLogHandler:
    """Configure Spectra-managed root logging handlers and return the ring buffer."""
    close_logging()

    effective_level_name = (cli_level_override or config.level).upper()
    effective_level = _LEVEL_MAP.get(effective_level_name, logging.INFO)

    root = logging.getLogger()
    root.setLevel(effective_level)

    formatter = _RedactingFormatter(fmt=LOG_FORMAT, datefmt=LOG_DATEFMT)
    redact_filter = SecretRedactingFilter()

    ring_handler = RingBufferLogHandler(capacity=config.ring_buffer_size)
    ring_handler.setLevel(effective_level)
    ring_handler.addFilter(redact_filter)
    ring_handler._spectra_managed = True  # type: ignore[attr-defined]
    root.addHandler(ring_handler)

    if config.console_enabled:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setLevel(effective_level)
        console_handler.setFormatter(formatter)
        console_handler.addFilter(redact_filter)
        console_handler._spectra_managed = True  # type: ignore[attr-defined]
        root.addHandler(console_handler)

    if config.file_enabled:
        try:
            config.file_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                config.file_path,
                maxBytes=config.max_bytes,
                backupCount=config.backup_count,
                encoding="utf-8",
            )
            file_handler.setLevel(effective_level)
            file_handler.setFormatter(formatter)
            file_handler.addFilter(redact_filter)
            file_handler._spectra_managed = True  # type: ignore[attr-defined]
            root.addHandler(file_handler)
        except OSError as exc:
            root.warning(
                "Failed to initialize rotating log file %s: %s",
                config.file_path,
                exc,
            )

    if config.suppress_noisy_loggers and effective_level_name != "DEBUG":
        for name in _NOISY_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)

    return ring_handler
