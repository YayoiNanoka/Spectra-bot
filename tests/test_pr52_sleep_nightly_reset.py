"""Comprehensive regression tests for PR #52: sleep window & nightly group reset."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from spectra.bot import SpectraBot
from spectra.config import (
    HOT_RELOAD_FIELDS_BY_SECTION,
    HOT_RELOAD_SLEEP_FIELDS,
    AppConfig,
    SleepConfig,
    config_change_requires_restart,
    is_time_in_window,
    parse_hhmm,
)
from spectra.db import Database
from spectra.jev import JevDecision
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundPokeEvent, NapCatAdapter
from spectra.personas import PersonaStore
from spectra.poke import PokeManager
from spectra.proactive import ProactiveChatScheduler
from spectra.sessions import ClosedEpisode, SessionStore

TZ = ZoneInfo("Asia/Shanghai")


def _ts(year: int, month: int, day: int, hour: int, minute: int) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=TZ).timestamp())


class _SpyCaptioner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def init(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def caption(self, source: str) -> str | None:
        self.calls.append(("caption", source))
        return "spy caption"

    async def caption_with_media(self, source: str) -> tuple[str | None, str, str]:
        self.calls.append(("caption_with_media", source))
        return ("spy sticker", "sha-sticker", "image/png")

    async def analyze_inbound_image_with_media(
        self, source: str
    ) -> tuple[Any, str, str]:
        self.calls.append(("analyze_inbound_image_with_media", source))
        return (None, "sha-img", "image/jpeg")


class _SpyJev:
    def __init__(self) -> None:
        self.calls: int = 0

    async def close(self) -> None:
        return None

    async def evaluate_reply_and_effort(
        self, *_args: Any, **_kwargs: Any
    ) -> JevDecision:
        self.calls += 1
        return JevDecision(
            should_reply=True,
            effort="default",
            reply_probability=0.95,
            high_effort_probability=0.1,
            model="spy-jev",
            degraded=False,
        )


class _SpyLLM:
    def __init__(self, reply: str = "早安！") -> None:
        self.reply = reply
        self.calls: int = 0

    async def close(self) -> None:
        return None

    async def run_tool_loop(
        self, messages: list[dict[str, Any]], **_kwargs: Any
    ) -> AgentResult:
        self.calls += 1
        return AgentResult(
            content=self.reply,
            model="spy-llm",
            steps=1,
            usage=TokenUsage(),
            messages=[*messages, {"role": "assistant", "content": self.reply}],
        )


class _SpyAdapter(NapCatAdapter):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.sent_messages: list[dict[str, Any]] = []
        self.sent_pokes: list[dict[str, Any]] = []

    async def send_reply(self, *args: Any, **kwargs: Any) -> str | None:
        self.sent_messages.append({"args": args, **kwargs})
        return "mid-1"

    async def send_poke(
        self,
        *,
        user_id: str,
        group_id: str | None = None,
        self_id: str | None = None,
    ) -> bool:
        self.sent_pokes.append(
            {"user_id": user_id, "group_id": group_id, "self_id": self_id}
        )
        return True


def _make_config(tmp_path: Path, **sleep_overrides: Any) -> AppConfig:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.session.prompts_dir.mkdir(parents=True, exist_ok=True)
    (cfg.session.prompts_dir / "default.md").write_text(
        "你是测试助手。", encoding="utf-8"
    )
    cfg.gate.group_debounce_sec = 0.01
    cfg.gate.private_debounce_sec = 0.01
    cfg.gate.max_batch_wait_sec = 0.05
    cfg.memory.enabled = False
    cfg.diary.enabled = False
    cfg.proactive.enabled = False
    cfg.stickers.enabled = False
    for key, val in sleep_overrides.items():
        setattr(cfg.sleep, key, val)
    return cfg


# ---------------------------------------------------------------------------
# 1. SleepConfig validation, window boundaries, and hot-reload
# ---------------------------------------------------------------------------


def test_sleep_config_hhmm_validation() -> None:
    assert parse_hhmm("00:00") == (0, 0)
    assert parse_hhmm("03:45") == (3, 45)
    assert parse_hhmm("23:59") == (23, 59)

    cfg = SleepConfig(
        start_time=" 23:30 ",
        end_time="07:30",
        nightly_context_reset_time="03:45",
    )
    assert cfg.start_time == "23:30"
    assert cfg.end_time == "07:30"
    assert cfg.nightly_context_reset_time == "03:45"

    for bad in ("24:00", "3:45", "03:60", "-01:00", "12:5", "abc", "", "12:00:00"):
        with pytest.raises(ValidationError):
            SleepConfig(start_time=bad)
        with pytest.raises(ValidationError):
            SleepConfig(end_time=bad)
        with pytest.raises(ValidationError):
            SleepConfig(nightly_context_reset_time=bad)


def test_sleep_window_same_day_and_overnight_boundaries() -> None:
    same_day = SleepConfig(enabled=True, start_time="03:45", end_time="08:00")
    assert same_day.is_in_sleep_window(datetime(2026, 5, 1, 3, 44, tzinfo=TZ)) is False
    assert same_day.is_in_sleep_window(datetime(2026, 5, 1, 3, 45, tzinfo=TZ)) is True
    assert same_day.is_in_sleep_window(datetime(2026, 5, 1, 7, 59, tzinfo=TZ)) is True
    assert same_day.is_in_sleep_window(datetime(2026, 5, 1, 8, 0, tzinfo=TZ)) is False

    overnight = SleepConfig(enabled=True, start_time="23:30", end_time="07:30")
    assert (
        overnight.is_in_sleep_window(datetime(2026, 5, 1, 23, 29, tzinfo=TZ)) is False
    )
    assert overnight.is_in_sleep_window(datetime(2026, 5, 1, 23, 30, tzinfo=TZ)) is True
    assert overnight.is_in_sleep_window(datetime(2026, 5, 2, 0, 0, tzinfo=TZ)) is True
    assert overnight.is_in_sleep_window(datetime(2026, 5, 2, 7, 29, tzinfo=TZ)) is True
    assert overnight.is_in_sleep_window(datetime(2026, 5, 2, 7, 30, tzinfo=TZ)) is False

    equal = SleepConfig(enabled=True, start_time="04:00", end_time="04:00")
    assert equal.is_in_sleep_window(datetime(2026, 5, 1, 4, 0, tzinfo=TZ)) is False
    assert (
        is_time_in_window(datetime(2026, 5, 1, 4, 0, tzinfo=TZ), "04:00", "04:00")
        is False
    )

    disabled = SleepConfig(enabled=False, start_time="03:45", end_time="08:00")
    assert disabled.is_in_sleep_window(datetime(2026, 5, 1, 4, 0, tzinfo=TZ)) is False


def test_sleep_block_private_and_owner_combinations() -> None:
    at_sleep = datetime(2026, 5, 1, 5, 0, tzinfo=TZ)

    # Default: block_private=True, allow_owner_private=False -> block everything
    cfg1 = SleepConfig(enabled=True, block_private=True, allow_owner_private=False)
    assert cfg1.should_sleep_block("group", False, at_sleep) is True
    assert cfg1.should_sleep_block("group", True, at_sleep) is True
    assert cfg1.should_sleep_block("private", False, at_sleep) is True
    assert cfg1.should_sleep_block("private", True, at_sleep) is True

    # block_private=True, allow_owner_private=True -> only owner private passes
    cfg2 = SleepConfig(enabled=True, block_private=True, allow_owner_private=True)
    assert cfg2.should_sleep_block("group", True, at_sleep) is True
    assert cfg2.should_sleep_block("private", False, at_sleep) is True
    assert cfg2.should_sleep_block("private", True, at_sleep) is False

    # block_private=False -> private always passes, group still blocked
    cfg3 = SleepConfig(enabled=True, block_private=False, allow_owner_private=False)
    assert cfg3.should_sleep_block("group", False, at_sleep) is True
    assert cfg3.should_sleep_block("private", False, at_sleep) is False
    assert cfg3.should_sleep_block("private", True, at_sleep) is False


def test_sleep_hot_reload_whitelist() -> None:
    assert HOT_RELOAD_FIELDS_BY_SECTION["sleep"] == HOT_RELOAD_SLEEP_FIELDS
    before = AppConfig()
    after = AppConfig()
    after.sleep.enabled = False
    after.sleep.start_time = "23:30"
    after.sleep.end_time = "07:00"
    after.sleep.block_private = False
    after.sleep.allow_owner_private = True
    after.sleep.nightly_context_reset_enabled = False
    after.sleep.nightly_context_reset_time = "02:30"
    assert config_change_requires_restart(before, after) is False


# ---------------------------------------------------------------------------
# 2. Zero-token sleep blocking (messages + images + poke + proactive + hot-reload)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sleep_window_blocks_group_image_zero_tokens_and_records_trace(
    tmp_path: Path,
) -> None:
    now_holder = [float(_ts(2026, 5, 1, 4, 30))]  # inside 03:45-08:00
    cfg = _make_config(tmp_path)
    cfg.access.owner_qq = "999"

    db = Database(cfg.db.path)
    await db.connect()
    msg_store = MessageStore(db)
    await msg_store.init()

    captioner = _SpyCaptioner()
    jev = _SpyJev()
    llm = _SpyLLM()
    adapter = _SpyAdapter(
        cfg,
        msg_store,
        captioner=captioner,
        wall_clock_fn=lambda: now_holder[0],
    )
    bot = SpectraBot(
        cfg,
        db=db,
        captioner=captioner,
        jev_client=jev,
        llm_client=llm,
        adapter=adapter,
        wall_clock_fn=lambda: now_holder[0],
    )
    await bot.start()
    try:
        event = {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10000,
            "group_id": 1001,
            "user_id": 2002,
            "message_id": "m-sleep-1",
            "time": int(now_holder[0]),
            "sender": {"nickname": "夜猫子"},
            "message": [
                {"type": "at", "data": {"qq": "10000"}},
                {"type": "text", "data": {"text": " 睡了吗看图 "}},
                {
                    "type": "image",
                    "data": {"url": "https://example.com/photo.jpg", "sub_type": 0},
                },
                {
                    "type": "image",
                    "data": {
                        "url": "https://example.com/sticker.gif",
                        "sub_type": 1,
                        "summary": "[猫猫晚安]",
                    },
                },
            ],
        }
        inbound = await adapter.handle_event(event, resolve_reply=False)
        assert inbound is not None

        # Wait briefly to make sure no gate debounce fires.
        await asyncio.sleep(0.08)

        # 1) Raw message archived in messages table
        rows = await msg_store.get_group_messages("1001", limit=10)
        assert len(rows) == 1
        assert "睡了吗看图" in rows[0].content
        assert "[图片]" in rows[0].content
        assert "[表情包: 猫猫晚安]" in rows[0].content

        # 2) Strictly 0 Vision, 0 Jev, 0 LLM, 0 outbound QQ sends
        assert captioner.calls == []
        assert jev.calls == 0
        assert llm.calls == 0
        assert adapter.sent_messages == []

        # 3) Trace logged with skip_reason="filtered_sleep" and reply_sent=False
        trace_lines = cfg.trace.path.read_text(encoding="utf-8").strip().splitlines()
        assert len(trace_lines) == 1
        trace_obj = json.loads(trace_lines[0])
        assert trace_obj["reason"] == "filtered_sleep"
        assert trace_obj["skip_reason"] == "filtered_sleep"
        assert trace_obj["reply_sent"] is False
        assert trace_obj["should_reply"] is False
        assert trace_obj["session_key"] == "group:1001"

        # 4) Inbound poke during sleep is silently ignored (0 reverse pokes, 0 LLM)
        poke_event = InboundPokeEvent(
            self_id="10000",
            group_id="1001",
            user_id="2002",
            target_id="10000",
            timestamp=int(now_holder[0]),
        )
        await bot._handle_poke(poke_event)
        assert adapter.sent_pokes == []
        assert llm.calls == 0

        # 5) Hot-reload allow_owner_private=True takes effect immediately
        updated = cfg.model_copy(deep=True)
        updated.sleep.allow_owner_private = True
        await bot.apply_hot_config(updated)
        assert bot.config.sleep.allow_owner_private is True

        owner_event = {
            "post_type": "message",
            "message_type": "private",
            "self_id": 10000,
            "user_id": 999,
            "message_id": "m-owner-1",
            "time": int(now_holder[0]) + 1,
            "sender": {"nickname": "主人"},
            "message": [{"type": "text", "data": {"text": "醒醒"}}],
        }
        await adapter.handle_event(owner_event, resolve_reply=False)
        await asyncio.sleep(0.1)
        assert llm.calls == 1
        assert len(adapter.sent_messages) == 1
    finally:
        await bot.close()
        await db.close()


@pytest.mark.asyncio
async def test_poke_manager_direct_sleep_guard(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = Database(cfg.db.path)
    await db.connect()
    msg_store = MessageStore(db)
    await msg_store.init()
    adapter = _SpyAdapter(cfg, msg_store)
    pm = PokeManager(
        cfg.poke,
        is_sleep_blocked=lambda _gid, _uid: True,
        rand_fn=lambda: 0.0,  # would always reverse-poke if not blocked
    )
    try:
        outcome = await pm.handle_inbound_poke(
            InboundPokeEvent(
                self_id="10000",
                group_id="1001",
                user_id="2002",
                target_id="10000",
                timestamp=_ts(2026, 5, 1, 5, 0),
            ),
            adapter=adapter,
            message_store=msg_store,
            gate=None,
        )
        assert outcome == "filtered_sleep"
        assert adapter.sent_pokes == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_proactive_scheduler_skips_during_sleep_window(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, enabled=True, start_time="03:45", end_time="08:00")
    cfg.proactive.enabled = True
    cfg.proactive.target_users = ["2002"]
    cfg.proactive.quiet_hours_start = 0
    cfg.proactive.quiet_hours_end = 0  # disable quiet_hours to isolate sleep guard
    cfg.proactive.idle_before_trigger_minutes = 1

    db = Database(cfg.db.path)
    await db.connect()
    msg_store = MessageStore(db)
    await msg_store.init()
    session_store = SessionStore(db, msg_store, cfg.session)
    await session_store.init()
    persona_store = PersonaStore(db, prompts_dir=cfg.session.prompts_dir)
    await persona_store.init()
    llm = _SpyLLM()
    adapter = _SpyAdapter(cfg, msg_store)

    sleep_ts = _ts(2026, 5, 1, 5, 0)
    scheduler = ProactiveChatScheduler(
        db,
        cfg,
        message_store=msg_store,
        session_store=session_store,
        persona_store=persona_store,
        llm_client=llm,
        adapter=adapter,
        wall_clock_fn=lambda: float(sleep_ts),
    )
    await scheduler.init()
    try:
        # Seed due state well before sleep_ts
        await db.execute(
            """
            INSERT INTO proactive_state (
                user_id, unanswered_count, last_user_msg_at,
                last_proactive_at, next_trigger_at, updated_at
            )
            VALUES ('2002', 0, ?, 0, ?, ?)
            """,
            (sleep_ts - 3600, sleep_ts - 60, sleep_ts - 3600),
        )
        triggered = await scheduler.run_once(now_ts=sleep_ts)
        assert triggered == []
        assert llm.calls == 0
    finally:
        await scheduler.close()
        await db.close()


# ---------------------------------------------------------------------------
# 3. Nightly group context reset: group-only, idempotent, consolidation, fresh wake
# ---------------------------------------------------------------------------


@dataclass
class _StubMsg:
    db_id: int
    timestamp: int
    content: str
    sender_name: str
    user_id: str
    reply_to_message_id: str | None = None


@pytest.mark.asyncio
async def test_nightly_group_reset_isolation_idempotency_and_fresh_morning_context(
    tmp_path: Path,
) -> None:
    t_evening = _ts(2026, 5, 1, 22, 0)
    t_reset = _ts(2026, 5, 2, 3, 45)
    t_morning = _ts(2026, 5, 2, 9, 0)
    now_holder = [float(t_evening)]

    cfg = _make_config(tmp_path)
    closed_received: list[ClosedEpisode] = []
    hook_calls: list[tuple[str, ClosedEpisode | None, int]] = []

    async def _on_closed(ep: ClosedEpisode) -> None:
        closed_received.append(ep)

    async def _on_group_reset(
        session_key: str, ep: ClosedEpisode | None, ts: int
    ) -> None:
        hook_calls.append((session_key, ep, ts))

    bot = SpectraBot(
        cfg,
        on_episode_closed=_on_closed,
        on_nightly_group_reset=_on_group_reset,
        wall_clock_fn=lambda: now_holder[0],
    )
    await bot.start()
    try:
        assert bot.message_store is not None
        assert bot.session_store is not None
        assert bot.db is not None

        # Seed two active group sessions and one active private session.
        g1_m1 = await bot.message_store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="昨晚群100聊了游戏",
            created_at=t_evening,
        )
        g1_m2 = await bot.message_store.append_message(
            group_id="100",
            user_id="10000",
            sender_name="Spectra",
            role="assistant",
            content="好玩吗？",
            created_at=t_evening + 5,
        )
        await bot.session_store.resolve_episode(
            session_key="group:100",
            group_id="100",
            user_id="u1",
            batch_messages=[
                _StubMsg(g1_m1, t_evening, "昨晚群100聊了游戏", "Alice", "u1")
            ],
            profile_loader=lambda: asyncio.sleep(0, result="旧群100画像"),
        )
        await bot.session_store.record_turn(
            "group:100", message_at=t_evening + 5, message_id=g1_m2
        )

        p_m1 = await bot.message_store.append_message(
            group_id=None,
            user_id="888",
            sender_name="Bob",
            role="user",
            content="昨晚私聊秘密",
            created_at=t_evening,
        )
        await bot.session_store.resolve_episode(
            session_key="private:888",
            group_id=None,
            user_id="888",
            batch_messages=[_StubMsg(p_m1, t_evening, "昨晚私聊秘密", "Bob", "888")],
            profile_loader=lambda: asyncio.sleep(0, result="私聊888画像"),
        )
        priv_before = await bot.session_store.get_or_create("private:888")

        # Outside reset window (e.g. 03:44) should NOT trigger
        assert (
            await bot.run_nightly_context_reset_once(now_ts=_ts(2026, 5, 2, 3, 44))
            is None
        )

        # At 03:45 -> triggers nightly reset
        report = await bot.run_nightly_context_reset_once(now_ts=t_reset)
        assert report is not None
        assert report.cleanup_date == "2026-05-02"
        assert report.groups_reset == 1
        assert report.episodes_closed == 1
        assert len(closed_received) == 1
        ep = closed_received[0]
        assert ep.session_key == "group:100"
        assert ep.episode_id == 1
        assert ep.start_msg_id == g1_m1
        assert ep.end_msg_id == g1_m2
        assert len(hook_calls) == 1
        assert hook_calls[0][0] == "group:100"

        # episodes table has end_reason='nightly_reset'
        eps = await bot.session_store.list_episodes_for_range("group:100", g1_m1, g1_m2)
        assert len(eps) == 1
        assert eps[0]["end_reason"] == "nightly_reset"
        assert eps[0]["end_msg_id"] == g1_m2

        # Group session reset to clean state; private session completely untouched
        g1_after = await bot.session_store.get_or_create("group:100")
        assert g1_after.episode_id == 2
        assert g1_after.episode_start_id == 0
        assert g1_after.window_start_id == g1_m2 + 1
        assert g1_after.last_message_at == 0
        assert g1_after.profile_snapshot == ""
        assert g1_after.injected_speaker_ids == ()

        priv_after = await bot.session_store.get_or_create("private:888")
        assert priv_after == priv_before

        # Messages table history preserved intact!
        g1_hist = await bot.message_store.get_group_messages("100", limit=10)
        assert [m.id for m in g1_hist] == [g1_m1, g1_m2]

        # Idempotent: calling again on the same date does nothing
        second = await bot.run_nightly_context_reset_once(now_ts=t_reset + 300)
        assert second is None
        assert len(closed_received) == 1

        # Next morning: new group message starts fresh context with new profile
        g1_m3 = await bot.message_store.append_message(
            group_id="100",
            user_id="u2",
            sender_name="Carol",
            role="user",
            content="早安各位！",
            created_at=t_morning,
        )
        resolution = await bot.session_store.resolve_episode(
            session_key="group:100",
            group_id="100",
            user_id="u2",
            batch_messages=[_StubMsg(g1_m3, t_morning, "早安各位！", "Carol", "u2")],
            profile_loader=lambda: asyncio.sleep(0, result="04:00新出炉群100画像"),
        )
        assert resolution.session.episode_id == 2
        assert resolution.session.episode_start_id == g1_m3
        assert resolution.session.window_start_id == g1_m3
        assert resolution.session.profile_snapshot == "04:00新出炉群100画像"

        ctx = await bot.session_store.build_context(
            session_key="group:100",
            group_id="100",
            user_id="u2",
            system_prompt="你是测试助手。",
            now=t_morning,
        )
        assert "04:00新出炉群100画像" in ctx[0]["content"]
        assert "旧群100画像" not in ctx[0]["content"]
        joined_body = "\n".join(str(m["content"]) for m in ctx[1:])
        assert "早安各位！" in joined_body
        assert "昨晚群100聊了游戏" not in joined_body
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_nightly_group_reset_cross_midnight_idempotency(tmp_path: Path) -> None:
    """23:45 reset -> 00:10 restart must not re-run; next 23:45 runs normally."""
    t_day1_chat = _ts(2026, 12, 8, 22, 0)
    t_day1_reset = _ts(2026, 12, 8, 23, 45)
    t_day2_0010 = _ts(2026, 12, 9, 0, 10)
    t_day2_chat = _ts(2026, 12, 9, 20, 0)
    t_day2_reset = _ts(2026, 12, 9, 23, 45)

    cfg = _make_config(
        tmp_path,
        start_time="23:45",
        end_time="07:30",
        nightly_context_reset_time="23:45",
    )
    closed_received: list[ClosedEpisode] = []

    async def _on_closed(ep: ClosedEpisode) -> None:
        closed_received.append(ep)

    now_holder = [float(t_day1_chat)]
    bot1 = SpectraBot(
        cfg,
        on_episode_closed=_on_closed,
        wall_clock_fn=lambda: now_holder[0],
    )
    await bot1.start()
    try:
        assert bot1.message_store is not None
        assert bot1.session_store is not None
        m1 = await bot1.message_store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="第一天晚上的消息",
            created_at=t_day1_chat,
        )
        await bot1.session_store.resolve_episode(
            session_key="group:100",
            group_id="100",
            user_id="u1",
            batch_messages=[
                _StubMsg(m1, t_day1_chat, "第一天晚上的消息", "Alice", "u1")
            ],
        )

        # Day 1 at 23:45 -> executes with cleanup_date="2026-12-08"
        r1 = await bot1.run_nightly_context_reset_once(now_ts=t_day1_reset)
        assert r1 is not None
        assert r1.cleanup_date == "2026-12-08"
        assert r1.groups_reset == 1
        assert len(closed_received) == 1
    finally:
        await bot1.close()

    # Simulate restart at 2026-12-09 00:10 (25 min after 23:45, still within 60m window)
    now_holder[0] = float(t_day2_0010)
    bot2 = SpectraBot(
        cfg,
        on_episode_closed=_on_closed,
        wall_clock_fn=lambda: now_holder[0],
    )
    await bot2.start()
    try:
        assert bot2.message_store is not None
        assert bot2.session_store is not None

        # Must map back to "2026-12-08" and skip (already ran), NOT consume "2026-12-09"
        r_restart = await bot2.run_nightly_context_reset_once(now_ts=t_day2_0010)
        assert r_restart is None
        assert len(closed_received) == 1
        assert await bot2.session_store.has_nightly_cleanup_run("2026-12-08") is True
        assert await bot2.session_store.has_nightly_cleanup_run("2026-12-09") is False

        # Day 2 evening chat + Day 2 23:45 reset must run normally for "2026-12-09"
        m2 = await bot2.message_store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="第二天晚上的消息",
            created_at=t_day2_chat,
        )
        await bot2.session_store.resolve_episode(
            session_key="group:100",
            group_id="100",
            user_id="u1",
            batch_messages=[
                _StubMsg(m2, t_day2_chat, "第二天晚上的消息", "Alice", "u1")
            ],
        )
        r2 = await bot2.run_nightly_context_reset_once(now_ts=t_day2_reset)
        assert r2 is not None
        assert r2.cleanup_date == "2026-12-09"
        assert r2.groups_reset == 1
        assert len(closed_received) == 2
    finally:
        await bot2.close()


async def test_nightly_cleanup_archives_active_topics_for_group_without_session_row(
    tmp_path: Path,
) -> None:
    """A new group with active topics but zero replies (no sessions row) is archived."""
    t_evening = _ts(2026, 5, 1, 22, 0)
    t_reset = _ts(2026, 5, 2, 3, 45)
    now_holder = [float(t_evening)]
    cfg = _make_config(tmp_path)
    hook_calls: list[str] = []
    bot = SpectraBot(
        cfg,
        on_nightly_group_reset=lambda sk, _ep, _ts: hook_calls.append(sk),
        wall_clock_fn=lambda: now_holder[0],
    )
    await bot.start()
    try:
        assert bot.db is not None
        assert bot.message_store is not None
        assert bot.topic_store is not None

        # Create an active topic for group:9001 without ever creating a sessions row.
        msg_id = await bot.message_store.append_message(
            group_id="9001",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="新群第一次讨论新番",
            created_at=t_evening,
        )
        topic = await bot.topic_store.promote_topic(
            session_key="group:9001",
            seed_msg_ids=[msg_id],
            title="新番讨论",
            summary="讨论新番剧情",
            current_seq=1,
            min_messages=1,
            now=t_evening,
        )
        assert topic is not None
        assert (
            await bot.db.fetchone(
                "SELECT 1 FROM sessions WHERE session_key = 'group:9001'"
            )
            is None
        )

        report = await bot.run_nightly_context_reset_once(now_ts=t_reset)
        assert report is not None
        assert report.groups_reset == 1
        assert hook_calls == ["group:9001"]
        assert await bot.topic_store.list_active_topics("group:9001") == []
        archived = await bot.topic_store.list_recent_archived_topics(
            "group:9001", limit=5
        )
        assert len(archived) == 1
        assert archived[0].id == topic.id
        assert archived[0].end_reason == "nightly_reset"
    finally:
        await bot.close()
