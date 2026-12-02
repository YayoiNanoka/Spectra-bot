"""Unit and integration tests for spectra.proactive."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from spectra.bot import SpectraBot
from spectra.config import AppConfig, ProactiveConfig
from spectra.db import Database
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import NapCatAdapter
from spectra.personas import PersonaStore
from spectra.proactive import ProactiveChatScheduler, is_in_quiet_hours
from spectra.sessions import SessionStore


class _FakeLLM:
    def __init__(self, replies: list[str] | None = None) -> None:
        self._replies = list(replies or ["最近忙完啦吗？"])
        self.calls: list[dict[str, Any]] = []

    async def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = (),
        effort: str = "default",
        session_key: str | None = None,
        scene: str = "",
    ) -> AgentResult:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tuple(tools),
                "effort": effort,
                "session_key": session_key,
            }
        )
        text = self._replies.pop(0) if self._replies else "有空再聊呀~"
        return AgentResult(
            content=text,
            steps=1,
            usage=TokenUsage(input_other=10, input_cached=0, output=8),
            messages=list(messages),
        )

    async def close(self) -> None:
        return None


def _make_config(tmp_path: Path, **proactive_overrides: Any) -> AppConfig:
    proactive_kwargs: dict[str, Any] = {
        "enabled": True,
        "include_owner": True,
        "target_users": ["20002"],
        "quiet_hours_start": 0,
        "quiet_hours_end": 8,
        "min_interval_minutes": 60,
        "max_interval_minutes": 60,
        "idle_before_trigger_minutes": 30,
        "max_unanswered": 3,
        "tick_interval_sec": 0.05,
    }
    proactive_kwargs.update(proactive_overrides)
    return AppConfig(
        db={"path": tmp_path / "proactive.db"},
        access={
            "owner_qq": "10001",
            "ignored_users": ["2854196310", "99999"],
        },
        napcat={"segmented_reply": {"enable": False}},
        vision={"enabled": False},
        memory={"enabled": False},
        stickers={
            "enabled": True,
            "storage_dir": tmp_path / "stickers",
            "send_probability": 1.0,
            "jev_select_enabled": False,
        },
        session={"prompts_dir": tmp_path / "prompts", "timezone": "Asia/Shanghai"},
        trace={"enabled": False},
        proactive=ProactiveConfig(**proactive_kwargs),
    )


def _ts_shanghai(hour: int, minute: int = 0, day: int = 15) -> int:
    tz = ZoneInfo("Asia/Shanghai")
    return int(datetime(2026, 6, day, hour, minute, tzinfo=tz).timestamp())


def test_is_in_quiet_hours_ranges() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    # Standard daytime/morning range 0 -> 8
    assert is_in_quiet_hours(datetime(2026, 6, 15, 0, 0, tzinfo=tz), 0, 8) is True
    assert is_in_quiet_hours(datetime(2026, 6, 15, 7, 59, tzinfo=tz), 0, 8) is True
    assert is_in_quiet_hours(datetime(2026, 6, 15, 8, 0, tzinfo=tz), 0, 8) is False
    assert is_in_quiet_hours(datetime(2026, 6, 15, 23, 30, tzinfo=tz), 0, 8) is False

    # Overnight wrap 23 -> 8
    assert is_in_quiet_hours(datetime(2026, 6, 15, 22, 59, tzinfo=tz), 23, 8) is False
    assert is_in_quiet_hours(datetime(2026, 6, 15, 23, 0, tzinfo=tz), 23, 8) is True
    assert is_in_quiet_hours(datetime(2026, 6, 15, 3, 15, tzinfo=tz), 23, 8) is True
    assert is_in_quiet_hours(datetime(2026, 6, 15, 8, 0, tzinfo=tz), 23, 8) is False

    # Disabled when start == end
    assert is_in_quiet_hours(datetime(2026, 6, 15, 3, 0, tzinfo=tz), 8, 8) is False


async def test_target_resolution_and_cold_boot_schedule(tmp_path: Path) -> None:
    cfg = _make_config(
        tmp_path,
        target_users=["10001", "20002", "99999", "30003"],
    )
    db = Database(cfg.db.path)
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        persona_store = PersonaStore(db, prompts_dir=cfg.session.prompts_dir)
        await persona_store.init()
        adapter = NapCatAdapter(cfg, msg_store)
        rpc_calls: list[tuple[str, dict[str, Any]]] = []

        async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
            rpc_calls.append((action, params))
            return {"message_id": 100 + len(rpc_calls)}

        adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
        llm = _FakeLLM()
        sched = ProactiveChatScheduler(
            db,
            cfg,
            message_store=msg_store,
            session_store=session_store,
            persona_store=persona_store,
            llm_client=llm,  # type: ignore[arg-type]
            adapter=adapter,
            rand_fn=lambda: 0.0,
        )
        await sched.init()

        # Owner + deduped targets, excluding ignored user 99999.
        assert sched.resolve_target_users() == ["10001", "20002", "30003"]

        # Seed an older user message for 10001 before cold boot.
        t_msg = _ts_shanghai(9, 0)
        await msg_store.append_message(
            group_id=None,
            user_id="10001",
            sender_name="Owner",
            role="user",
            content="早安",
            created_at=t_msg,
        )

        # Quiet hours -> returns [] and does not initialize or send.
        assert await sched.run_once(now_ts=_ts_shanghai(3, 0)) == []
        assert await sched.get_state("10001") is None

        # Cold boot outside quiet hours -> initializes schedule without firing.
        t_boot = _ts_shanghai(10, 0)
        assert await sched.run_once(now_ts=t_boot) == []
        assert llm.calls == []
        st = await sched.get_state("10001")
        assert st is not None
        assert st.last_user_msg_at == t_msg
        assert st.unanswered_count == 0
        assert st.next_trigger_at == t_boot + 3600
    finally:
        await db.close()


async def test_idle_gate_progressive_unanswered_and_cap(tmp_path: Path) -> None:
    cfg = _make_config(
        tmp_path,
        target_users=[],
        min_interval_minutes=20,
        max_interval_minutes=20,
        idle_before_trigger_minutes=30,
        max_unanswered=3,
    )
    db = Database(cfg.db.path)
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        persona_store = PersonaStore(db, prompts_dir=cfg.session.prompts_dir)
        await persona_store.init()
        adapter = NapCatAdapter(cfg, msg_store)
        rpc_calls: list[tuple[str, dict[str, Any]]] = []

        async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
            rpc_calls.append((action, params))
            return {"message_id": 200 + len(rpc_calls)}

        adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
        llm = _FakeLLM(["第一句探头", "第二句轻问", "看你还在忙，有空再聊"])
        sched = ProactiveChatScheduler(
            db,
            cfg,
            message_store=msg_store,
            session_store=session_store,
            persona_store=persona_store,
            llm_client=llm,  # type: ignore[arg-type]
            adapter=adapter,
            rand_fn=lambda: 0.0,
        )
        await sched.init()

        # User speaks at 10:00 -> next_trigger_at = 10:20, but idle gate is 30 min.
        t0 = _ts_shanghai(10, 0)
        await sched.record_user_activity("10001", now_ts=t0)
        assert await sched.run_once(now_ts=t0 + 25 * 60) == []

        # At 10:35 (>= 30 min idle and >= 10:20 trigger) -> 1st proactive (0 -> 1).
        t1 = t0 + 35 * 60
        assert await sched.run_once(now_ts=t1) == ["10001"]
        assert "0 / 3" in llm.calls[0]["messages"][-1]["content"]
        st1 = await sched.get_state("10001")
        assert st1 is not None and st1.unanswered_count == 1

        # 2nd proactive (1 -> 2)
        t2 = t1 + 25 * 60
        assert await sched.run_once(now_ts=t2) == ["10001"]
        assert "1 / 3" in llm.calls[1]["messages"][-1]["content"]
        st2 = await sched.get_state("10001")
        assert st2 is not None and st2.unanswered_count == 2

        # 3rd proactive (2 -> 3)
        t3 = t2 + 25 * 60
        assert await sched.run_once(now_ts=t3) == ["10001"]
        assert "2 / 3" in llm.calls[2]["messages"][-1]["content"]
        st3 = await sched.get_state("10001")
        assert st3 is not None and st3.unanswered_count == 3

        # 4th attempt is blocked by max_unanswered == 3.
        t4 = t3 + 60 * 60
        assert await sched.run_once(now_ts=t4) == []
        assert len(llm.calls) == 3
    finally:
        await db.close()


async def test_bot_inbound_private_resets_unanswered_and_stickers_work(
    tmp_path: Path,
) -> None:
    cfg = _make_config(
        tmp_path,
        target_users=[],
        min_interval_minutes=10,
        max_interval_minutes=10,
        idle_before_trigger_minutes=5,
        max_unanswered=2,
        tick_interval_sec=0.05,
    )
    llm = _FakeLLM(["刚忙完来看看你 &&开心抱抱&&", "收到啦~"])
    wall_now = [_ts_shanghai(11, 0)]

    async def fast_sleep(_sec: float) -> None:
        await asyncio.sleep(0.01)

    bot = SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        sleep_fn=fast_sleep,
        wall_clock_fn=lambda: float(wall_now[0]),
        rand_fn=lambda: 0.0,
    )
    await bot.start()
    try:
        assert bot.proactive_scheduler is not None
        assert bot.adapter is not None
        assert bot.sticker_store is not None

        # Install fake OneBot RPC and seed one sticker.
        rpc_calls: list[tuple[str, dict[str, Any]]] = []

        async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
            rpc_calls.append((action, params))
            return {"message_id": 300 + len(rpc_calls)}

        bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]

        # Minimal valid 1x1 PNG file in sticker store.
        png_bytes = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
            b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        await bot.sticker_store.add_sticker_bytes(
            png_bytes,
            description="开心抱抱表情包",
            emotion_tags=["开心", "抱抱"],
            usage_scenarios=["问候"],
            use_vlm=False,
        )

        # Pause background loop by closing it so we drive run_once deterministically,
        # after verifying start() spawned a live task.
        assert bot.proactive_scheduler._task is not None
        assert not bot.proactive_scheduler._task.done()
        await bot.proactive_scheduler.close()
        assert bot.proactive_scheduler._task is None

        # Cold boot + trigger with sticker query.
        t0 = _ts_shanghai(11, 0)
        assert await bot.proactive_scheduler.run_once(now_ts=t0) == []
        t1 = t0 + 15 * 60
        assert await bot.proactive_scheduler.run_once(now_ts=t1) == ["10001"]
        st = await bot.proactive_scheduler.get_state("10001")
        assert st is not None and st.unanswered_count == 1
        # Expect both text message and sticker image segment sent via send_private_msg.
        private_calls = [p for act, p in rpc_calls if act == "send_private_msg"]
        assert len(private_calls) == 2
        assert private_calls[0]["message"][0]["type"] == "text"
        assert private_calls[1]["message"][0]["type"] == "image"

        # Inbound private message via NapCatAdapter resets unanswered_count to 0.
        t2 = t1 + 120
        await bot.adapter.handle_event(
            {
                "post_type": "message",
                "message_type": "private",
                "self_id": 999999,
                "user_id": 10001,
                "message_id": 501,
                "time": t2,
                "sender": {"nickname": "Owner"},
                "message": [{"type": "text", "data": {"text": "刚开完会啦"}}],
            },
            resolve_reply=False,
        )
        st_reset = await bot.proactive_scheduler.get_state("10001")
        assert st_reset is not None
        assert st_reset.unanswered_count == 0
        assert st_reset.last_user_msg_at == t2
    finally:
        await bot.close()


async def test_scheduler_background_loop_start_and_close(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, enabled=False, tick_interval_sec=0.02)
    db = Database(cfg.db.path)
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        persona_store = PersonaStore(db, prompts_dir=cfg.session.prompts_dir)
        await persona_store.init()
        ticks = asyncio.Event()
        sleep_count = 0

        async def fake_sleep(_sec: float) -> None:
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count >= 2:
                ticks.set()
            await asyncio.sleep(0.005)

        sched = ProactiveChatScheduler(
            db,
            cfg,
            message_store=msg_store,
            session_store=session_store,
            persona_store=persona_store,
            llm_client=_FakeLLM(),  # type: ignore[arg-type]
            sleep_fn=fake_sleep,
        )
        await sched.init()
        sched.start()
        sched.start()  # idempotent
        await asyncio.wait_for(ticks.wait(), timeout=2.0)
        await sched.close()
        await sched.close()  # idempotent
        assert sched._task is None
    finally:
        await db.close()
