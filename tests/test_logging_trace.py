"""Tests for runtime logging, secret redaction, ring buffer, and trace rotation."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from spectra.config import LoggingConfig, TraceConfig
from spectra.log_system import (
    RingBufferLogHandler,
    SecretRedactingFilter,
    close_logging,
    read_log_file_tail,
    redact_secrets,
    setup_logging,
)
from spectra.trace import TraceEntry, TraceLogger, read_recent_traces


def test_redact_secrets_and_filter() -> None:
    raw = (
        "Authorization: Bearer tok_abc123XYZ key=sk-1234567890abcdef "
        "tavily=tvly-abcdef123456 fc=fc-9988776655 auth_token='super_secret_pw'"
    )
    masked = redact_secrets(raw)
    assert "tok_abc123XYZ" not in masked
    assert "Bearer ***" in masked
    assert "sk-1234567890abcdef" not in masked
    assert "sk-***" in masked
    assert "tvly-abcdef123456" not in masked
    assert "tvly-***" in masked
    assert "fc-9988776655" not in masked
    assert "fc-***" in masked
    assert "super_secret_pw" not in masked
    assert "auth_token='***'" in masked

    flt = SecretRedactingFilter()
    rec = logging.LogRecord(
        name="spectra.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="API header Bearer %s key=%s",
        args=("my_secret_bearer", "sk-secretkey987654"),
        exc_info=None,
    )
    assert flt.filter(rec) is True
    assert rec.args is None
    assert "my_secret_bearer" not in rec.getMessage()
    assert "sk-secretkey987654" not in rec.getMessage()
    assert "Bearer ***" in rec.getMessage()
    assert "sk-***" in rec.getMessage()


def test_setup_logging_rotation_and_caplog_preservation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    log_file = tmp_path / "logs" / "spectra.log"
    cfg = LoggingConfig(
        level="INFO",
        console_enabled=False,
        file_enabled=True,
        file_path=log_file,
        max_bytes=2048,
        backup_count=2,
        ring_buffer_size=200,
        suppress_noisy_loggers=True,
    )
    root = logging.getLogger()
    prev_level = root.level
    prev_httpx_level = logging.getLogger("httpx").level
    try:
        buf = setup_logging(cfg)
        assert caplog.handler in root.handlers
        assert logging.getLogger("httpx").level == logging.WARNING

        test_logger = logging.getLogger("spectra.rotation_test")
        for idx in range(60):
            test_logger.info("entry-%02d %s sk-secret12345678", idx, "x" * 60)

        assert log_file.exists()
        assert Path(f"{log_file}.1").exists()
        content = log_file.read_text(encoding="utf-8")
        assert "sk-secret12345678" not in content
        assert "sk-***" in content
        items, head = buf.query(logger_substr="rotation_test", limit=100)
        assert len(items) == 60
        assert head >= 60
        assert "sk-secret12345678" not in items[-1]["message"]
    finally:
        close_logging()
        root.setLevel(prev_level)
        logging.getLogger("httpx").setLevel(prev_httpx_level)

    # caplog handler must remain intact after close_logging().
    assert caplog.handler in root.handlers


def test_ring_buffer_incremental_and_filters() -> None:
    handler = RingBufferLogHandler(capacity=5)
    test_logger = logging.getLogger("spectra.ring_unit")
    test_logger.setLevel(logging.DEBUG)
    test_logger.propagate = False
    test_logger.addHandler(handler)
    try:
        test_logger.debug("dbg-1")
        test_logger.info("hello world Bearer secret_tok")
        test_logger.warning("warn-1")
        try:
            raise RuntimeError("boom sk-secret99999999")
        except RuntimeError:
            test_logger.error("err-1", exc_info=True)

        all_items, head = handler.query(limit=20)
        assert len(all_items) == 4
        assert head == 4
        assert "secret_tok" not in all_items[1]["message"]
        assert "RuntimeError: boom sk-***" in all_items[3]["message"]

        inc_items, head2 = handler.query(after_seq=2, min_level="WARNING")
        assert head2 == 4
        assert [it["seq"] for it in inc_items] == [3, 4]

        q_items, _ = handler.query(q="warn-1", logger_substr="ring_unit")
        assert len(q_items) == 1
        assert q_items[0]["level"] == "WARNING"

        handler.clear()
        empty_items, head3 = handler.query()
        assert empty_items == []
        assert head3 == 4
    finally:
        test_logger.removeHandler(handler)
        test_logger.propagate = True


def test_read_log_file_tail_multiline_traceback(tmp_path: Path) -> None:
    log_file = tmp_path / "spectra.log"
    log_file.write_text(
        "\n".join(
            [
                "2026-06-01 10:00:00 INFO [spectra.bot] 启动完成",
                "2026-06-01 10:00:05 ERROR [spectra.llm] 请求失败 sk-secret12345678",
                "Traceback (most recent call last):",
                '  File "llm.py", line 42, in call',
                "RuntimeError: Bearer leak_token_abc",
                "2026-06-01 10:00:09 WARNING [spectra.gate] 触发限流",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    items = read_log_file_tail(log_file, min_level="WARNING")
    assert len(items) == 2
    assert [it["seq"] for it in items] == [1, 2]
    assert items[0]["level"] == "ERROR"
    assert "Traceback (most recent call last):" in items[0]["message"]
    assert "sk-secret12345678" not in items[0]["message"]
    assert "leak_token_abc" not in items[0]["message"]
    assert "sk-***" in items[0]["message"]
    assert "Bearer ***" in items[0]["message"]
    assert items[1]["logger_name"] == "spectra.gate"


async def test_trace_logger_rotation_and_read_recent_traces(tmp_path: Path) -> None:
    trace_path = tmp_path / "traces.jsonl"
    tl = TraceLogger(
        TraceConfig(enabled=True, path=trace_path, max_bytes=1600, backup_count=2)
    )

    def _make_entry(
        idx: int,
        *,
        session_key: str,
        should_reply: bool,
        reply_sent: bool,
        shadow: bool = False,
        reason: str = "jev_reply",
        error: str | None = None,
    ) -> TraceEntry:
        return TraceEntry(
            timestamp=f"2026-06-01T10:00:{idx:02d}.000+00:00",
            session_key=session_key,
            group_id="100" if session_key.startswith("group:") else None,
            user_id="42",
            batch_size=1,
            batch_db_ids=[idx],
            batch_mentioned=False,
            should_reply=should_reply,
            shadow=shadow,
            reason=reason,
            effort="default",
            decision_latency_ms=10.0,
            jev_reply_probability=0.85,
            llm_model="gpt-4o" if reply_sent else None,
            total_latency_ms=100.0 + idx,
            reply_sent=reply_sent,
            error=error,
        )

    await tl.write(
        _make_entry(
            1,
            session_key="group:100",
            should_reply=False,
            reply_sent=False,
            reason="jev_skip",
        )
    )
    await tl.write(
        _make_entry(
            2,
            session_key="group:100",
            should_reply=True,
            reply_sent=True,
            reason="jev_reply",
        )
    )
    await tl.write(
        _make_entry(
            3,
            session_key="private:42",
            should_reply=False,
            reply_sent=False,
            shadow=True,
            reason="shadow_mode",
        )
    )
    await tl.write(
        _make_entry(
            4,
            session_key="group:200",
            should_reply=True,
            reply_sent=False,
            reason="llm_failed",
            error="timeout",
        )
    )

    assert trace_path.exists()
    backup_one = trace_path.with_name(f"{trace_path.name}.1")
    assert backup_one.exists()

    res = read_recent_traces(trace_path, limit=10)
    stats = res["stats"]
    assert stats["total"] == 4
    assert stats["replied_count"] == 1
    assert stats["filtered_count"] == 1
    assert stats["shadow_count"] == 1
    assert stats["error_count"] == 1
    assert stats["avg_latency_ms"] == 102.5
    # Newest first
    assert res["entries"][0]["batch_db_ids"] == [4]
    assert res["entries"][-1]["batch_db_ids"] == [1]

    err_only = read_recent_traces(trace_path, only_errors=True)
    assert len(err_only["entries"]) == 1
    assert err_only["entries"][0]["error"] == "timeout"

    rep_only = read_recent_traces(
        trace_path, session_key="group:100", only_replied=True
    )
    assert len(rep_only["entries"]) == 1
    assert rep_only["entries"][0]["reason"] == "jev_reply"
