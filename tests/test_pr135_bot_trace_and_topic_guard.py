"""Tests for PR #135: speaker_kb_res init before try, recall guard cleanup,
unassigned target topic isolation, and dynamic reminder target-focus guard.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from spectra.bot import SpectraBot
from spectra.config import AppConfig
from spectra.db import Database
from spectra.director import DirectorDecision, DirectorResult
from spectra.gate import GateDecision
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import GroupRecallEvent, InboundMessage
from spectra.personas import PersonaStore
from spectra.prompts import DEFAULT_SPEAKER_SYSTEM_PROMPT
from spectra.sessions import SessionStore, format_director_dynamic_reminder
from spectra.topics import TopicStore
from spectra.trace import TraceLogger, TracePayloadStore

_TARGET_FOCUS_LINE = (
    "只接目标消息当前表达的意思。除非有明确引用、追问或语义延续，"
    "不要把早先无关的话题拼进回复。"
)


def _make_config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "pr135.db"
    cfg.access.group_mode = "whitelist"
    cfg.access.group_whitelist = ["10001"]
    cfg.napcat.bot_name = "Spectra"
    cfg.trace.enabled = True
    cfg.trace.path = tmp_path / "trace.jsonl"
    cfg.trace.capture_payloads = True
    cfg.director.natural_batch_debounce_sec = 0.0
    cfg.memory.enabled = False
    cfg.kb.enabled = False
    return cfg


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_reply(self, text: str, **kwargs: Any) -> int:
        self.sent.append({"text": text, **kwargs})
        return 999

    def is_group_muted(self, group_id: str) -> bool:
        return False

    def is_dry_run(self, group_id: str | None = None) -> bool:
        return False

    async def wait_for_group_vision(self, *args: Any, **kwargs: Any) -> None:
        return None


class _RecordingSpeakerLLM:
    def __init__(self, reply_text: str = "收到啦") -> None:
        self.calls: list[list[dict[str, Any]]] = []
        self._reply_text = reply_text

    async def run_tool_loop(
        self, messages: list[dict[str, Any]], *args: Any, **kwargs: Any
    ) -> AgentResult:
        self.calls.append(messages)
        return AgentResult(
            content=self._reply_text,
            model="fake-speaker",
            usage=TokenUsage(),
            messages=messages,
            steps=1,
        )


@pytest.mark.asyncio
async def test_pre_speaker_recall_with_payload_store_both_director_ctx_modes(
    tmp_path: Path,
) -> None:
    """Pre-speaker recall guard saves cancelled_recalled payload cleanly
    without UnboundLocalError when director_ctx is provided or None.
    """
    cfg = _make_config(tmp_path)
    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        topic_store = TopicStore(db)
        await topic_store.init()
        persona_store = PersonaStore(db, prompts_dir=tmp_path)
        await persona_store.init()
        trace_logger = TraceLogger(cfg.trace)
        trace_payload_store = TracePayloadStore(db)
        await trace_payload_store.init()

        db_id = await msg_store.append_message(
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            role="user",
            content="马上撤回的消息",
            created_at=5000,
            platform_message_id="-301",
        )

        fake_adapter = _FakeAdapter()
        fake_llm = _RecordingSpeakerLLM()
        bot = SpectraBot(
            cfg,
            db=db,
            topic_store=topic_store,
            adapter=fake_adapter,  # type: ignore[arg-type]
            llm_client=fake_llm,  # type: ignore[arg-type]
        )
        bot._message_store = msg_store
        bot._session_store = session_store
        bot._persona_store = persona_store
        bot._trace_logger = trace_logger
        bot._trace_payload_store = trace_payload_store

        await bot._handle_group_recall(
            GroupRecallEvent(
                self_id="9999",
                group_id="10001",
                user_id="2001",
                operator_id="2001",
                message_id="-301",
                timestamp=5001,
            )
        )

        msg = InboundMessage(
            db_id=db_id,
            message_id="-301",
            self_id="9999",
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            content="马上撤回的消息",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=5000,
        )
        decision = GateDecision(
            session_key="group:10001",
            group_id="10001",
            user_id="2001",
            self_id="9999",
            reply_to_msg_id="-301",
            messages=(msg,),
            batch_mentioned=True,
            should_reply=True,
            shadow=False,
            effort="default",
            reason="director_reply",
        )
        dir_ctx = {
            "target_msg": msg,
            "should_quote": True,
            "reply_kind": "mentioned",
            "would_backoff": False,
            "director_payload": {},
            "dir_res": DirectorResult(
                message_updates=(),
                decision=DirectorDecision(action="reply", target_msg_id=db_id),
            ),
        }

        # Case A: with director_ctx
        sent_with_ctx = await bot._handle_trigger_locked(decision, director_ctx=dir_ctx)
        assert sent_with_ctx is False

        # Case B: with director_ctx=None
        sent_no_ctx = await bot._handle_trigger_locked(decision, director_ctx=None)
        assert sent_no_ctx is False

        assert fake_llm.calls == []
        assert fake_adapter.sent == []

        raw_trace = await asyncio.to_thread(
            Path(cfg.trace.path).read_text, encoding="utf-8"
        )
        entries = [json.loads(line) for line in raw_trace.strip().splitlines()]
        assert len(entries) == 2
        for entry in entries:
            assert entry["skip_reason"] == "cancelled_recalled"
            assert entry["reason"] == "cancelled_recalled"
            assert entry["has_payload"] is True
            saved = await trace_payload_store.get_payload(entry["trace_id"])
            assert saved is not None
            assert saved["summary"]["skip_reason"] == "cancelled_recalled"
            assert saved["summary"]["reason"] == "cancelled_recalled"
            assert "kb_layer_hits" not in saved["payload"]["context"]
            assert "kb_vector_shadow_trace" not in saved["payload"]["context"]


@pytest.mark.asyncio
async def test_early_exception_before_kb_recall_not_masked_by_unbound_local(
    tmp_path: Path,
) -> None:
    """An exception raised before KB recall propagates cleanly without being
    masked by UnboundLocalError in finally: when TracePayloadStore is enabled.
    """
    cfg = _make_config(tmp_path)
    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        topic_store = TopicStore(db)
        await topic_store.init()
        persona_store = PersonaStore(db, prompts_dir=tmp_path)
        await persona_store.init()
        trace_logger = TraceLogger(cfg.trace)
        trace_payload_store = TracePayloadStore(db)
        await trace_payload_store.init()

        db_id = await msg_store.append_message(
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            role="user",
            content="触发早期异常",
            created_at=6000,
            platform_message_id="-401",
        )

        class _ExplodingTopicStore:
            def __init__(self, exc: BaseException) -> None:
                self._exc = exc

            async def list_active_topics(self, session_key: str) -> list[Any]:
                raise self._exc

        fake_adapter = _FakeAdapter()
        fake_llm = _RecordingSpeakerLLM()
        bot = SpectraBot(
            cfg,
            db=db,
            topic_store=_ExplodingTopicStore(RuntimeError("topic store boom")),  # type: ignore[arg-type]
            adapter=fake_adapter,  # type: ignore[arg-type]
            llm_client=fake_llm,  # type: ignore[arg-type]
        )
        bot._message_store = msg_store
        bot._session_store = session_store
        bot._persona_store = persona_store
        bot._trace_logger = trace_logger
        bot._trace_payload_store = trace_payload_store

        msg = InboundMessage(
            db_id=db_id,
            message_id="-401",
            self_id="9999",
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            content="触发早期异常",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=6000,
        )
        decision = GateDecision(
            session_key="group:10001",
            group_id="10001",
            user_id="2001",
            self_id="9999",
            reply_to_msg_id="-401",
            messages=(msg,),
            batch_mentioned=True,
            should_reply=True,
            shadow=False,
            effort="default",
            reason="director_reply",
        )

        # Regular Exception is handled cleanly (no UnboundLocalError in finally:)
        # and the original error is preserved in trace + payload store.
        sent = await bot._handle_trigger_locked(decision, director_ctx=None)
        assert sent is False

        raw_trace = await asyncio.to_thread(
            Path(cfg.trace.path).read_text, encoding="utf-8"
        )
        last_entry = json.loads(raw_trace.strip().splitlines()[-1])
        assert last_entry["error"] is not None
        assert "topic store boom" in last_entry["error"]
        saved = await trace_payload_store.get_payload(last_entry["trace_id"])
        assert saved is not None
        assert "kb_layer_hits" not in saved["payload"]["context"]

        # BaseException (CancelledError) before KB recall propagates cleanly
        # without being masked by UnboundLocalError in finally:.
        bot._topic_store = _ExplodingTopicStore(  # type: ignore[assignment]
            asyncio.CancelledError("early cancel")
        )
        with pytest.raises(asyncio.CancelledError, match="early cancel"):
            await bot._handle_trigger_locked(decision, director_ctx=None)


@pytest.mark.asyncio
async def test_unassigned_target_does_not_inherit_other_batch_message_topic(
    tmp_path: Path,
) -> None:
    """In a mixed-topic Director batch, an unassigned target (topic_id=None)
    must keep dir_target_topic_id=None instead of inheriting another batch
    message's topic_id, while an explicitly assigned target keeps its topic_id.
    """
    cfg = _make_config(tmp_path)
    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        topic_store = TopicStore(db)
        await topic_store.init()
        persona_store = PersonaStore(db, prompts_dir=tmp_path)
        await persona_store.init()
        trace_logger = TraceLogger(cfg.trace)
        trace_payload_store = TracePayloadStore(db)
        await trace_payload_store.init()

        # Insert an active topic with explicit id=66
        await db.execute(
            "INSERT INTO topics "
            "(id, session_key, title, summary, status, "
            "created_seq, last_msg_seq, created_at, last_active_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                66,
                "group:10001",
                "手冲咖啡技巧",
                "讨论滤杯和研磨度",
                "active",
                1,
                1,
                7000,
                7000,
            ),
        )

        # Earlier message assigned to topic 66
        m1_id = await msg_store.append_message(
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            role="user",
            content="V60 滤杯水温控制多少合适",
            created_at=7001,
            platform_message_id="-501",
        )
        await db.execute("UPDATE messages SET topic_id = ? WHERE id = ?", (66, m1_id))

        # Target message explicitly unassigned (topic_id=None)
        m2_id = await msg_store.append_message(
            group_id="10001",
            user_id="2002",
            sender_name="Bob",
            role="user",
            content="今晚吃啥",
            created_at=7002,
            platform_message_id="-502",
        )

        # Later message also assigned to topic 66
        m3_id = await msg_store.append_message(
            group_id="10001",
            user_id="2003",
            sender_name="Carol",
            role="user",
            content="浅烘豆子一般 92 度",
            created_at=7003,
            platform_message_id="-503",
        )
        await db.execute("UPDATE messages SET topic_id = ? WHERE id = ?", (66, m3_id))

        m1 = InboundMessage(
            db_id=m1_id,
            message_id="-501",
            self_id="9999",
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            content="V60 滤杯水温控制多少合适",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=7001,
        )
        m2 = InboundMessage(
            db_id=m2_id,
            message_id="-502",
            self_id="9999",
            group_id="10001",
            user_id="2002",
            sender_name="Bob",
            content="今晚吃啥",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=7002,
        )
        m3 = InboundMessage(
            db_id=m3_id,
            message_id="-503",
            self_id="9999",
            group_id="10001",
            user_id="2003",
            sender_name="Carol",
            content="浅烘豆子一般 92 度",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=7003,
        )

        fake_adapter = _FakeAdapter()
        fake_llm = _RecordingSpeakerLLM()
        bot = SpectraBot(
            cfg,
            db=db,
            topic_store=topic_store,
            adapter=fake_adapter,  # type: ignore[arg-type]
            llm_client=fake_llm,  # type: ignore[arg-type]
        )
        bot._message_store = msg_store
        bot._session_store = session_store
        bot._persona_store = persona_store
        bot._trace_logger = trace_logger
        bot._trace_payload_store = trace_payload_store

        # Case 1: Target m2 has topic_id=None while m1 & m3 have topic_id=66
        decision_unassigned = GateDecision(
            session_key="group:10001",
            group_id="10001",
            user_id="2002",
            self_id="9999",
            reply_to_msg_id="-502",
            messages=(m1, m2, m3),
            batch_mentioned=True,
            should_reply=True,
            shadow=False,
            effort="default",
            reason="director_reply",
        )
        dir_ctx_unassigned = {
            "target_msg": m2,
            "should_quote": True,
            "reply_kind": "mentioned",
            "would_backoff": False,
            "director_payload": {},
            "dir_res": DirectorResult(
                message_updates=(),
                decision=DirectorDecision(action="reply", target_msg_id=m2_id),
            ),
        }
        sent1 = await bot._handle_trigger_locked(
            decision_unassigned, director_ctx=dir_ctx_unassigned
        )
        assert sent1 is True

        raw_trace = await asyncio.to_thread(
            Path(cfg.trace.path).read_text, encoding="utf-8"
        )
        entry1 = json.loads(raw_trace.strip().splitlines()[-1])
        saved1 = await trace_payload_store.get_payload(entry1["trace_id"])
        assert saved1 is not None
        assert saved1["payload"]["context"]["target_topic_id"] is None
        last_user_msg_1 = str(fake_llm.calls[-1][-1]["content"])
        assert "手冲咖啡技巧" not in last_user_msg_1
        assert _TARGET_FOCUS_LINE in last_user_msg_1

        # Case 2: Target m3 explicitly has topic_id=66 -> preserved as 66
        decision_assigned = GateDecision(
            session_key="group:10001",
            group_id="10001",
            user_id="2003",
            self_id="9999",
            reply_to_msg_id="-503",
            messages=(m1, m2, m3),
            batch_mentioned=False,
            should_reply=True,
            shadow=False,
            effort="default",
            reason="director_reply",
        )
        dir_ctx_assigned = {
            "target_msg": m3,
            "should_quote": True,
            "reply_kind": "initiation",
            "would_backoff": False,
            "director_payload": {},
            "dir_res": DirectorResult(
                message_updates=(),
                decision=DirectorDecision(action="reply", target_msg_id=m3_id),
            ),
        }
        sent2 = await bot._handle_trigger_locked(
            decision_assigned, director_ctx=dir_ctx_assigned
        )
        assert sent2 is True

        raw_trace_2 = await asyncio.to_thread(
            Path(cfg.trace.path).read_text, encoding="utf-8"
        )
        entry2 = json.loads(raw_trace_2.strip().splitlines()[-1])
        saved2 = await trace_payload_store.get_payload(entry2["trace_id"])
        assert saved2 is not None
        assert saved2["payload"]["context"]["target_topic_id"] == 66
        last_user_msg_2 = str(fake_llm.calls[-1][-1]["content"])
        assert "（聊着：手冲咖啡技巧）" in last_user_msg_2
        assert _TARGET_FOCUS_LINE in last_user_msg_2


def test_dynamic_reminder_includes_target_focus_without_mutating_static_prefix() -> (
    None
):
    """Target-focus clarification lives in the dynamic reminder only, leaving
    the static Speaker system prompt prefix completely untouched for KV cache.
    """
    tz = ZoneInfo("Asia/Shanghai")
    ts = int(datetime(2026, 12, 29, 16, 30, tzinfo=tz).timestamp())
    reminder = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        target_sender="Bob",
        target_seq=12,
        reply_kind="mentioned",
    )
    assert reminder.startswith("<system-reminder>\n")
    assert reminder.endswith("\n</system-reminder>")
    assert _TARGET_FOCUS_LINE in reminder

    # Static system prompt prefix remains untouched
    assert _TARGET_FOCUS_LINE not in DEFAULT_SPEAKER_SYSTEM_PROMPT

    # Empty reminder stays empty when no sections exist
    assert format_director_dynamic_reminder() == ""
