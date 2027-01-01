"""Comprehensive tests for PR #81: dry_run isolation, bg perf, and 4 targeted fixes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from openai import AsyncOpenAI
from tenacity import wait_none

from spectra.bot import (
    SpectraBot,
    is_allowed_rhetorical_question,
    trim_initiation_tail_bubbles,
)
from spectra.config import (
    AccessConfig,
    AppConfig,
    DatabaseConfig,
    DirectorConfig,
    LLMConfig,
    MemoryConfig,
    NapCatConfig,
    SegmentedReplyConfig,
    SessionConfig,
    TraceConfig,
)
from spectra.consolidation import MemoryConsolidator
from spectra.db import Database
from spectra.diary import DiaryManager
from spectra.director import DirectorDecision, DirectorResult, ReplyBrief
from spectra.gate import GateDecision, InboundMessage
from spectra.llm import LLMClient, LLMResponse
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.napcat import InboundPokeEvent
from spectra.owner_channel import OwnerChannel, OwnerOutboundMessage
from spectra.poke import PokeManager
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.sessions import (
    ClosedEpisode,
    SessionStore,
    format_director_dynamic_reminder,
)
from spectra.topics import TopicStore
from spectra.trace import TraceEntry

# ---------------------------------------------------------------------------
# 1. Migration v3 -> v4 & is_dry_run persistence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_messages_migration_v3_to_v4_and_is_dry_run_persistence(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "mig.db")
    await db.connect()
    try:
        # Simulate pre-PR81 schema (v1..v3 without is_dry_run)
        from spectra.messages import _MIGRATIONS

        await db.migrate("messages", _MIGRATIONS[:3])
        await db.execute(
            "INSERT INTO messages "
            "(group_id, user_id, sender_name, role, content, created_at) "
            "VALUES ('g1', 'u1', 'Alice', 'user', 'legacy row', 1000)"
        )

        # Apply full migrations (v4 adds is_dry_run DEFAULT 0)
        store = MessageStore(db)
        await store.init()

        legacy = await store.get_message(1)
        assert legacy is not None
        assert legacy.is_dry_run is False

        # Group dry-run vs live
        live_gid = await store.append_message(
            group_id="g1",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="live group reply",
            created_at=1001,
            is_dry_run=False,
        )
        dry_gid = await store.append_message(
            group_id="g1",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="dry group reply",
            created_at=1002,
            is_dry_run=True,
        )
        # Private without platform_ids (hits non-tx INSERT branch)
        dry_priv = await store.append_message(
            group_id=None,
            user_id="u1",
            sender_name="Bot",
            role="assistant",
            content="dry private reply",
            created_at=1003,
            is_dry_run=True,
        )
        live_priv = await store.append_message(
            group_id=None,
            user_id="u1",
            sender_name="Bot",
            role="assistant",
            content="live private reply",
            created_at=1004,
            is_dry_run=False,
        )

        rec_live = await store.get_message(live_gid)
        rec_dry = await store.get_message(dry_gid)
        rec_dp = await store.get_message(dry_priv)
        rec_lp = await store.get_message(live_priv)
        assert rec_live is not None and rec_live.is_dry_run is False
        assert rec_dry is not None and rec_dry.is_dry_run is True
        assert rec_dp is not None and rec_dp.is_dry_run is True
        assert rec_lp is not None and rec_lp.is_dry_run is False
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. Background queries fail-closed & WebUI preserves + exposes is_dry_run
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_background_queries_exclude_dry_run_and_webui_exposes_flag(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "bg.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        topic_store = TopicStore(db)
        await topic_store.init()

        u_id = await msg_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="今天天气不错",
            created_at=1_700_000_000,
        )
        dry_id = await msg_store.append_message(
            group_id="g1",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="干跑回复不应该进入后台统计",
            created_at=1_700_000_010,
            is_dry_run=True,
        )

        # Dual activity / active groups / restart quota must ignore dry_run=1
        assert (
            await msg_store.has_dual_recent_group_activity("g1", since_ts=1_699_999_900)
            is False
        )
        assert await msg_store.list_recently_active_groups(since_ts=1_699_999_900) == []
        assert (
            await msg_store.get_recent_assistant_timestamps_by_group(1_699_999_900)
            == {}
        )
        assert (
            len(
                await msg_store.get_messages_in_range(
                    group_id="g1", user_id="", start_id=u_id, end_id=dry_id
                )
            )
            == 1
        )

        # Topic messages default include_dry_run=False
        topic = await topic_store.promote_topic(
            "group:g1",
            [u_id],
            title="天气",
            summary="",
            current_seq=1,
            now=1_700_000_000,
        )
        assert topic is not None
        await topic_store.assign_message(
            "group:g1",
            dry_id,
            2,
            topic.id,
            sender_name="Bot",
            is_bot=True,
            now=1_700_000_010,
        )
        topic_live = await topic_store.get_topic_messages("g1", topic.id)
        assert [m.id for m in topic_live] == [u_id]
        topic_all = await topic_store.get_topic_messages(
            "g1", topic.id, include_dry_run=True
        )
        assert [m.id for m in topic_all] == [u_id, dry_id]

        # Diary window query always excludes dry_run=1
        diary_mgr = DiaryManager(
            db,
            AppConfig(db=DatabaseConfig(path=tmp_path / "bg.db")),
            diary_store=None,  # type: ignore[arg-type]
            message_store=msg_store,
            persona_store=None,  # type: ignore[arg-type]
            llm_client=None,  # type: ignore[arg-type]
        )
        diary_rows = await diary_mgr._fetch_window_messages(
            1_699_999_900, 1_700_000_100
        )
        assert [r.id for r in diary_rows] == [u_id]

        # WebUI chatroom keeps is_dry_run=1 and exposes boolean flag
        sessions = await msg_store.list_chat_sessions(chat_type="group")
        assert len(sessions) == 1
        assert sessions[0]["message_count"] == 2
        page = await msg_store.get_chat_messages_page(
            group_id="g1", user_id=None, limit=10
        )
        assert [(m["id"], m["is_dry_run"]) for m in page["messages"]] == [
            (u_id, False),
            (dry_id, True),
        ]
        after = await msg_store.get_chat_messages_after("group:g1", 0, limit=10)
        assert [(r.id, r.is_dry_run) for r in after] == [
            (u_id, False),
            (dry_id, True),
        ]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Write sites: poke.py & owner_channel.py propagate is_dry_run
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_poke_and_owner_channel_propagate_is_dry_run(tmp_path: Path) -> None:
    db = Database(tmp_path / "writes.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()

        class _FakeAdapter:
            def __init__(self, dry: bool) -> None:
                self._dry = dry

            def is_dry_run(self, _group_id: str | None = None) -> bool:
                return self._dry

            async def send_poke(self, **_kw: Any) -> bool:
                return True

            def get_cached_member_name(
                self, _group_id: str | None, _user_id: str
            ) -> str:
                return "Alice"

        poke_mgr = PokeManager(
            AppConfig().poke,
            bot_name="Bot",
            rand_fn=lambda: 0.0,
        )
        details: dict[str, Any] = {}
        res = await poke_mgr.handle_inbound_poke(
            InboundPokeEvent(
                self_id="bot",
                group_id="g1",
                user_id="u1",
                target_id="bot",
                timestamp=1_700_000_000,
            ),
            adapter=_FakeAdapter(dry=True),  # type: ignore[arg-type]
            message_store=msg_store,
            gate=None,
            details_out=details,
        )
        assert res == "reversed"
        reply_rec = await msg_store.get_message(int(details["reply_db_id"]))
        assert reply_rec is not None and reply_rec.is_dry_run is True

        # OwnerChannel dry_run write
        cfg = AppConfig(
            access=AccessConfig(owner_qq="99999"),
            napcat=NapCatConfig(dry_run=True),
        )

        class _FakeTransport:
            name = "qq"

            def is_available(self) -> bool:
                return True

            async def send(self, **_kw: Any) -> Any:
                return SimpleNamespace(ok=True, platform_message_ids=(), error=None)

        oc = OwnerChannel(config=cfg, message_store=msg_store)
        oc.register_transport(_FakeTransport())  # type: ignore[arg-type]
        delivery = await oc.send_direct(
            OwnerOutboundMessage(
                kind="reply",
                text="主人测试干跑",
                persist_to_history=True,
                sync_session=False,
                record_trace=False,
            )
        )
        assert delivery.ok is True and delivery.dry_run is True
        assert delivery.message_db_id is not None
        oc_rec = await msg_store.get_message(delivery.message_db_id)
        assert oc_rec is not None and oc_rec.is_dry_run is True
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. sessions.py: 5 pointer-monotonic vs 12 mode-filtered + goodnight overwrite
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sessions_pointer_monotonic_vs_filtered_and_goodnight_overwrite(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "sess.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, SessionConfig())
        await sess_store.init()

        u1 = await msg_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="消息一",
            created_at=1_700_000_000,
        )
        dry_a = await msg_store.append_message(
            group_id="g1",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="干跑回复一",
            created_at=1_700_000_005,
            is_dry_run=True,
        )
        u2 = await msg_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="消息二",
            created_at=1_700_000_010,
        )
        # PK-inverted dry-run assistant row with id > u2
        dry_later = await msg_store.append_message(
            group_id="g1",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="干跑PK倒挂回复",
            created_at=1_700_000_015,
            is_dry_run=True,
        )

        # Pointer-monotonic _fetch_episode_bounds MUST include dry_later
        bounds = await sess_store._fetch_episode_bounds(
            group_id="g1", user_id="", start_id=u1, end_id=dry_later
        )
        assert bounds == (u1, dry_later)

        # _fetch_range_messages (include_later_assistant=True, include_dry_run=False)
        # MUST exclude BOTH dry_a (<= u2) AND dry_later (> u2)!
        live_range = await sess_store._fetch_range_messages(
            group_id="g1",
            user_id="",
            start_id=u1,
            up_to_id=u2,
            include_later_assistant=True,
            include_dry_run=False,
        )
        assert [r.id for r in live_range] == [u1, u2]

        dry_range = await sess_store._fetch_range_messages(
            group_id="g1",
            user_id="",
            start_id=u1,
            up_to_id=u2,
            include_later_assistant=True,
            include_dry_run=True,
        )
        assert [r.id for r in dry_range] == [u1, dry_a, u2, dry_later]

        # Nightly cleanup _reset_one MUST advance window_start_id past dry_later
        await sess_store.get_or_create("group:g1", now=1_700_000_015)
        await sess_store.reset_group_contexts_for_nightly_cleanup(now=1_700_010_000)
        reset_sess = await sess_store.get_or_create("group:g1")
        assert reset_sess.window_start_id == dry_later + 1

        # Goodnight: dry-run record does NOT block live, and live overwrites dry-run
        assert (
            await sess_store.record_goodnight_sent(
                "2026-12-19", "g1", sent_at=1000, dry_run=True
            )
            is True
        )
        assert (
            await sess_store.has_goodnight_sent(
                "2026-12-19", "g1", include_dry_run=False
            )
            is False
        )
        assert (
            await sess_store.has_goodnight_sent(
                "2026-12-19", "g1", include_dry_run=True
            )
            is True
        )
        assert await sess_store.list_goodnight_groups("2026-12-19") == set()
        assert await sess_store.list_goodnight_groups(
            "2026-12-19", include_dry_run=True
        ) == {"g1"}

        # Live send overwrites dry-run row
        assert (
            await sess_store.record_goodnight_sent(
                "2026-12-19", "g1", sent_at=2000, dry_run=False
            )
            is True
        )
        assert (
            await sess_store.has_goodnight_sent(
                "2026-12-19", "g1", include_dry_run=False
            )
            is True
        )
        assert await sess_store.list_goodnight_groups("2026-12-19") == {"g1"}
        # Duplicate live send is a no-op; subsequent dry-run cannot revert live
        assert (
            await sess_store.record_goodnight_sent(
                "2026-12-19", "g1", sent_at=3000, dry_run=False
            )
            is False
        )
        assert (
            await sess_store.record_goodnight_sent(
                "2026-12-19", "g1", sent_at=4000, dry_run=True
            )
            is False
        )
        row = await db.fetchone(
            "SELECT sent_at, dry_run FROM goodnight_log "
            "WHERE sleep_date='2026-12-19' AND group_id='g1'"
        )
        assert (
            row is not None and int(row["dry_run"]) == 0 and int(row["sent_at"]) == 2000
        )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. gate.py dry-run backoff snapshot & hot-reload runtime state clearing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gate_hot_reload_clears_dry_run_runtime_state(tmp_path: Path) -> None:
    cfg = AppConfig(
        db=DatabaseConfig(path=tmp_path / "gate.db"),
        napcat=NapCatConfig(dry_run=False, dry_run_groups=["g1", "g2"]),
        trace=TraceConfig(path=tmp_path / "trace.jsonl"),
    )
    bot = SpectraBot(cfg)
    async with bot:
        assert bot.gate is not None
        bot.gate.record_group_reply(
            "g1",
            reply_kind="initiation",
            proactive=True,
            target_user_id="u1",
            dry_run=True,
        )
        bot.gate.record_group_reply(
            "g2",
            reply_kind="initiation",
            proactive=True,
            target_user_id="u2",
            dry_run=True,
        )
        assert bot.gate.get_group_rate_snapshot("g1")["hourly_used"] == 1
        assert bot.gate.get_group_rate_snapshot("g2")["hourly_used"] == 1

        # Remove g1 from dry_run_groups via hot-reload; g2 remains in dry_run_groups
        new_cfg = cfg.model_copy(deep=True)
        new_cfg.napcat.dry_run_groups = ["g2"]
        await bot.apply_hot_config(new_cfg)

        assert bot.gate.get_group_rate_snapshot("g1")["hourly_used"] == 0
        assert bot.gate.get_group_rate_snapshot("g2")["hourly_used"] == 1

        # Global dry_run True -> False clears groups not in dry_run_groups
        global_on = cfg.model_copy(deep=True)
        global_on.napcat.dry_run = True
        global_on.napcat.dry_run_groups = ["g2"]
        await bot.apply_hot_config(global_on)
        bot.gate.record_group_reply(
            "g1",
            reply_kind="initiation",
            proactive=True,
            target_user_id="u1",
            dry_run=True,
        )
        assert bot.gate.get_group_rate_snapshot("g1")["hourly_used"] == 1

        global_off = global_on.model_copy(deep=True)
        global_off.napcat.dry_run = False
        await bot.apply_hot_config(global_off)
        assert bot.gate.get_group_rate_snapshot("g1")["hourly_used"] == 0
        assert bot.gate.get_group_rate_snapshot("g2")["hourly_used"] == 1

        # has_recent_bot_share respects include_dry_run (P1 fix)
        assert bot.message_store is not None
        await bot.message_store.append_message(
            group_id="g1",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="干跑回复",
            created_at=1_700_000_000,
            is_dry_run=True,
        )
        assert (
            await bot.gate.has_recent_bot_share(
                "g1", now_ts=1_700_000_010.0, include_dry_run=False
            )
            is False
        )
        assert (
            await bot.gate.has_recent_bot_share(
                "g1", now_ts=1_700_000_010.0, include_dry_run=True
            )
            is True
        )


# ---------------------------------------------------------------------------
# 6. Background reasoning effort split & 120s timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bg_reasoning_effort_override_and_timeout(tmp_path: Path) -> None:
    mem_cfg = MemoryConfig()
    assert mem_cfg.profile_reasoning_effort == "none"
    assert mem_cfg.memory_extract_reasoning_effort == "low"
    assert mem_cfg.consolidation_timeout_sec == 120.0
    assert mem_cfg.consolidation_max_messages == 120

    # Verify LLMClient.complete sends overridden reasoning_effort and timeout
    captured_bodies: list[dict[str, Any]] = []
    captured_timeouts: list[Any] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(req.content))
        captured_timeouts.append(req.extensions.get("timeout"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "{}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    sdk = AsyncOpenAI(
        api_key="sk-test",
        base_url="https://api.example.invalid/v1",
        http_client=http_client,
        max_retries=0,
    )
    llm = LLMClient(
        LLMConfig(
            api_key="sk-test",
            model="test-model",
            default_effort="high",
            timeout_sec=30.0,
        ),
        openai_client=sdk,
        retry_wait=wait_none(),
    )
    try:
        await llm.complete(
            [{"role": "user", "content": "hi"}],
            effort="default",
            reasoning_effort_override="none",
            timeout_sec=120.0,
        )
        assert captured_bodies[0]["reasoning_effort"] == "none"
        assert captured_timeouts[0]["read"] == 120.0
    finally:
        await llm.close()
        await sdk.close()
        await http_client.aclose()

    # Verify MemoryConsolidator & ProfileSynthesisManager pass exact scene overrides
    class _SpyLLM:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def complete(
            self,
            messages: Any,
            *,
            effort: str = "default",
            session_key: str | None = None,
            scene: str = "",
            reasoning_effort_override: str | None = None,
            timeout_sec: float | None = None,
        ) -> LLMResponse:
            self.calls.append(
                {
                    "scene": scene,
                    "reasoning_effort_override": reasoning_effort_override,
                    "timeout_sec": timeout_sec,
                }
            )
            return LLMResponse(content="{}", model="spy")

    db = Database(tmp_path / "bg_llm.db")
    await db.connect()
    try:
        cfg = AppConfig(db=DatabaseConfig(path=tmp_path / "bg_llm.db"))
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, cfg.session)
        await sess_store.init()
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()
        spy = _SpyLLM()

        u1 = await msg_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="我平时很喜欢喝冰美式和拿铁",
            created_at=1_700_000_000,
        )
        consolidator = MemoryConsolidator(
            config=cfg,
            message_store=msg_store,
            session_store=sess_store,
            memory_store=mem_store,
            llm_client=spy,  # type: ignore[arg-type]
        )
        ep = ClosedEpisode(
            session_key="group:g1",
            group_id="g1",
            user_id="u1",
            episode_id=1,
            start_msg_id=u1,
            end_msg_id=u1,
            closed_at=1_700_000_010,
        )
        await consolidator.consolidate_episode(ep)

        by_scene = {c["scene"]: c for c in spy.calls}
        assert by_scene["memory_extract"]["reasoning_effort_override"] == "low"
        assert by_scene["memory_extract"]["timeout_sec"] == 120.0
        assert by_scene["profile_observe"]["reasoning_effort_override"] == "none"
        assert by_scene["profile_observe"]["timeout_sec"] == 120.0

        synth = ProfileSynthesisManager(
            config=cfg,
            memory_store=mem_store,
            message_store=msg_store,
            llm_client=spy,  # type: ignore[arg-type]
        )
        await synth._call_json("sys", {"k": "v"}, "group:g1")
        synth_call = [c for c in spy.calls if c["scene"] == "profile_synthesis"][-1]
        assert synth_call["reasoning_effort_override"] == "none"
        assert synth_call["timeout_sec"] == 120.0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. Four targeted fixes: trace reason, det_replied_to_target, rhetorical Q, reminder
# ---------------------------------------------------------------------------


def test_trace_entry_reason_alignment() -> None:
    msg = InboundMessage(
        db_id=1,
        message_id="m1",
        self_id="bot",
        group_id="g1",
        user_id="u1",
        sender_name="Alice",
        content="hi",
        is_mentioned_bot=False,
        starts_with_at_other=False,
        timestamp=1_700_000_000,
    )
    reply_dec = GateDecision(
        session_key="group:g1",
        group_id="g1",
        user_id="u1",
        self_id="bot",
        messages=(msg,),
        batch_mentioned=False,
        should_reply=True,
        shadow=False,
        reason="director_reply",
        effort="default",
        decision_latency_ms=10.0,
        reply_to_msg_id="m1",
    )
    for sr in (
        "cancelled_stale_deterministic",
        "speaker_no_reply",
        "cancelled_stale",
        "cancelled_low_value",
    ):
        entry = TraceEntry.from_decision(reply_dec, reply_sent=False, skip_reason=sr)
        assert entry.reason == sr
        assert entry.skip_reason == sr

    # When should_reply=False (e.g. director_wait_exhausted), keep decision.reason
    wait_dec = GateDecision(
        session_key="group:g1",
        group_id="g1",
        user_id="u1",
        self_id="bot",
        messages=(msg,),
        batch_mentioned=False,
        should_reply=False,
        shadow=False,
        reason="director_wait_exhausted",
        effort="default",
        decision_latency_ms=10.0,
        reply_to_msg_id=None,
    )
    wait_entry = TraceEntry.from_decision(
        wait_dec, reply_sent=False, skip_reason="director_ignore"
    )
    assert wait_entry.reason == "director_wait_exhausted"


def test_rhetorical_question_14chars_trailing_and_shadow_q() -> None:
    assert is_allowed_rhetorical_question("是不是又要维护了？！") is True
    assert is_allowed_rhetorical_question("这都能翻盘啊？！~ &&震惊&&") is True
    assert is_allowed_rhetorical_question("一二三四五六七八九十十一十二？") is True
    assert (
        is_allowed_rhetorical_question("你是不是又迟到了？") is True
    )  # PR #109: natural banter allowed
    assert (
        is_allowed_rhetorical_question("真的吗？！") is True
    )  # PR #109: natural banter allowed
    assert (
        is_allowed_rhetorical_question(
            "一二三四五六七八九十一二三四五六七八九十一二三四五？"
        )
        is False
    )  # >24 chars
    assert is_allowed_rhetorical_question("要不要一起去？") is False  # solicitation

    seg = SegmentedReplyConfig()
    out, trimmed, shadow_q = trim_initiation_tail_bubbles(
        "太离谱了。是不是又要维护了？！ &&震惊&&",
        intent="react",
        seg_cfg=seg,
    )
    assert trimmed == []
    assert out == "太离谱了。是不是又要维护了？！ &&震惊&&"
    assert shadow_q is True


def test_dynamic_reminder_single_topic_and_sender_hhmm() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    ts = int(datetime(2026, 12, 19, 14, 35, tzinfo=tz).timestamp())
    topics = [
        SimpleNamespace(id=1, title="新版本讨论"),
        SimpleNamespace(id=2, title="无关话题"),
    ]
    rem = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        active_topics=topics,
        target_topic_id=1,
        target_sender="Alice",
        target_seq=42,
        target_timestamp=ts,
        reply_brief=ReplyBrief(intent="react"),
        reply_kind="initiation",
    )
    assert "现在是 2026-12-19 周六 14:35（聊着：新版本讨论）" in rem
    assert "无关话题" not in rem
    assert (
        "候选消息：#42 Alice (14:35)（可跳过；若开口，参考方向：随口接一句）。" in rem
    )
    assert "允许自然的吐槽或反将式反问" in rem

    # Unmatched / None target_topic_id omits active topics section entirely
    rem_no_topic = format_director_dynamic_reminder(
        active_topics=topics,
        target_topic_id=None,
        target_sender="Bob",
        target_seq=7,
        target_timestamp=0,
    )
    assert "聊着：" not in rem_no_topic
    assert "这句在接 #7 Bob 的话" in rem_no_topic
    assert "(08:00)" not in rem_no_topic


@pytest.mark.asyncio
async def test_det_replied_to_target_catches_same_batch_quote_without_false_moved_on(
    tmp_path: Path,
) -> None:
    """det_replied_to_target scans from target db_id; moved_on stays > up_to_id."""

    @dataclass
    class _FakeAdapter:
        sent: list[str]
        is_dry: bool = False

        def is_dry_run(self, _gid: str | None = None) -> bool:
            return self.is_dry

        async def send_reply(self, text: str, **_kw: Any) -> int:
            self.sent.append(text)
            return 999

        async def shutdown(self) -> None:
            return None

    class _FakeLLM:
        async def run_tool_loop(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(
                content="哈哈哈确实",
                steps=1,
                tool_calls=[],
                messages=[],
                usage=SimpleNamespace(input_other=10, input_cached=0, output=5),
                model="fake-spk",
            )

    cfg = AppConfig(
        db=DatabaseConfig(path=tmp_path / "det.db"),
        access=AccessConfig(group_whitelist=["g1"]),
        director=DirectorConfig(enabled=True),
        trace=TraceConfig(path=tmp_path / "trace.jsonl", capture_payloads=True),
    )
    adapter = _FakeAdapter(sent=[])
    bot = SpectraBot(cfg, adapter=adapter, llm_client=_FakeLLM())  # type: ignore[arg-type]
    async with bot:
        assert bot.message_store is not None
        # Case A: 3 other users in SAME batch (no quote) -> no false moved_on
        t1_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="我刚抽到金了",
            created_at=1_700_000_000,
            platform_message_id="pm_1",
        )
        m2_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="路过1",
            created_at=1_700_000_001,
            platform_message_id="pm_2",
        )
        m3_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u3",
            sender_name="Carol",
            role="user",
            content="路过2",
            created_at=1_700_000_002,
            platform_message_id="pm_3",
        )
        m4_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u4",
            sender_name="Dave",
            role="user",
            content="路过3",
            created_at=1_700_000_003,
            platform_message_id="pm_4",
        )
        msgs_a = (
            InboundMessage(
                t1_id,
                "pm_1",
                "bot",
                "g1",
                "u1",
                "Alice",
                "我刚抽到金了",
                False,
                False,
                1_700_000_000,
            ),
            InboundMessage(
                m2_id,
                "pm_2",
                "bot",
                "g1",
                "u2",
                "Bob",
                "路过1",
                False,
                False,
                1_700_000_001,
            ),
            InboundMessage(
                m3_id,
                "pm_3",
                "bot",
                "g1",
                "u3",
                "Carol",
                "路过2",
                False,
                False,
                1_700_000_002,
            ),
            InboundMessage(
                m4_id,
                "pm_4",
                "bot",
                "g1",
                "u4",
                "Dave",
                "路过3",
                False,
                False,
                1_700_000_003,
            ),
        )
        dec_a = GateDecision(
            session_key="group:g1",
            group_id="g1",
            user_id="u1",
            self_id="bot",
            messages=msgs_a,
            batch_mentioned=False,
            should_reply=True,
            shadow=False,
            reason="director_reply",
            effort="default",
            decision_latency_ms=1.0,
            reply_to_msg_id="pm_1",
        )
        dir_res = DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=t1_id,
                addressee="open_to_group",
                reply_brief=ReplyBrief(intent="react"),
            ),
        )
        sent_a = await bot._handle_trigger_locked(
            dec_a,
            director_ctx={
                "dir_res": dir_res,
                "target_msg": msgs_a[0],
                "should_quote": False,
                "reply_kind": "initiation",
                "director_payload": {},
            },
        )
        assert sent_a is True
        assert len(adapter.sent) == 1

        # Case B: Another user quotes target WITHIN the same batch -> already seen
        # by Director & Speaker, so MUST NOT false-cancel as stale!
        t2_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="这题怎么解",
            created_at=1_700_000_100,
            platform_message_id="pm_10",
        )
        q_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="选 C",
            created_at=1_700_000_101,
            platform_message_id="pm_11",
            reply_to_message_id="pm_10",
        )
        msgs_b = (
            InboundMessage(
                t2_id,
                "pm_10",
                "bot",
                "g1",
                "u1",
                "Alice",
                "这题怎么解",
                False,
                False,
                1_700_000_100,
            ),
            InboundMessage(
                q_id,
                "pm_11",
                "bot",
                "g1",
                "u2",
                "Bob",
                "选 C",
                False,
                False,
                1_700_000_101,
                reply_to_message_id="pm_10",
            ),
        )
        dec_b = GateDecision(
            session_key="group:g1",
            group_id="g1",
            user_id="u1",
            self_id="bot",
            messages=msgs_b,
            batch_mentioned=False,
            should_reply=True,
            shadow=False,
            reason="director_reply",
            effort="default",
            decision_latency_ms=1.0,
            reply_to_msg_id="pm_10",
        )
        dir_res_b = DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=t2_id,
                addressee="open_to_group",
                reply_brief=ReplyBrief(intent="react"),
            ),
        )
        sent_b = await bot._handle_trigger_locked(
            dec_b,
            director_ctx={
                "dir_res": dir_res_b,
                "target_msg": msgs_b[0],
                "should_quote": False,
                "reply_kind": "initiation",
                "director_payload": {},
            },
        )
        assert sent_b is True
        assert len(adapter.sent) == 2

        # Case C: Another user quotes target AFTER up_to_id -> MUST cancel stale!
        t3_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="下一题怎么解",
            created_at=1_700_000_200,
            platform_message_id="pm_20",
        )
        await bot.message_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="选 D",
            created_at=1_700_000_201,
            platform_message_id="pm_21",
            reply_to_message_id="pm_20",
        )
        msgs_c = (
            InboundMessage(
                t3_id,
                "pm_20",
                "bot",
                "g1",
                "u1",
                "Alice",
                "下一题怎么解",
                False,
                False,
                1_700_000_200,
            ),
        )
        dec_c = GateDecision(
            session_key="group:g1",
            group_id="g1",
            user_id="u1",
            self_id="bot",
            messages=msgs_c,
            batch_mentioned=False,
            should_reply=True,
            shadow=False,
            reason="director_reply",
            effort="default",
            decision_latency_ms=1.0,
            reply_to_msg_id="pm_20",
        )
        dir_res_c = DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=t3_id,
                addressee="open_to_group",
                reply_brief=ReplyBrief(intent="react"),
            ),
        )
        sent_c = await bot._handle_trigger_locked(
            dec_c,
            director_ctx={
                "dir_res": dir_res_c,
                "target_msg": msgs_c[0],
                "should_quote": False,
                "reply_kind": "initiation",
                "director_payload": {},
            },
        )
        assert sent_c is False
        assert len(adapter.sent) == 2
        traces = [
            json.loads(line)
            for line in (tmp_path / "trace.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert traces[-1]["reason"] == "cancelled_stale_deterministic"
        assert traces[-1]["skip_reason"] == "cancelled_stale_deterministic"
