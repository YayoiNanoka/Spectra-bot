"""Regression tests for PR #66: natural bedtime goodnight for active groups."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from spectra.bot import BEDTIME_GOODNIGHT_ACTIVE_WINDOW_SEC, SpectraBot
from spectra.config import (
    HOT_RELOAD_SLEEP_FIELDS,
    AppConfig,
    SleepConfig,
    config_change_requires_restart,
)
from spectra.llm import LLMResponse, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, NapCatAdapter

TZ = ZoneInfo("Asia/Shanghai")


def _ts(year: int, month: int, day: int, hour: int, minute: int, sec: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, sec, tzinfo=TZ).timestamp())


class _SpyLLM:
    def __init__(self, reply: str = "困啦，大家早点睡呀，晚安~") -> None:
        self.reply = reply
        self.complete_calls: list[dict[str, Any]] = []
        self.tool_loop_calls: int = 0

    async def close(self) -> None:
        return None

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        effort: str = "default",
        tools: Any = (),
        session_key: str | None = None,
        scene: str = "",
        role_label: str = "",
    ) -> LLMResponse:
        self.complete_calls.append(
            dict(
                messages=list(messages),
                effort=effort,
                tools=tuple(tools),
                session_key=session_key,
                scene=scene,
                role_label=role_label,
            )
        )
        return LLMResponse(
            content=self.reply,
            model="spy-llm",
            usage=TokenUsage(input_other=120, input_cached=0, output=18),
        )

    async def run_tool_loop(self, *_args: Any, **_kwargs: Any) -> Any:
        self.tool_loop_calls += 1
        raise AssertionError("run_tool_loop should not run during sleep/goodnight")


class _SpyAdapter(NapCatAdapter):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.ws_actions: list[tuple[str, dict[str, Any]]] = []
        self.muted_groups: set[str] = set()

    def is_group_muted(self, group_id: str | None) -> bool:
        return group_id is not None and str(group_id) in self.muted_groups

    async def _call_action(
        self,
        action: str,
        *,
        group_id: str | None = None,
        self_id: str | None = None,
        **params: Any,
    ) -> Any:
        self.ws_actions.append((action, {"group_id": group_id, **params}))
        return {"message_id": 99001}


def _make_config(tmp_path: Path, **sleep_overrides: Any) -> AppConfig:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.session.prompts_dir.mkdir(parents=True, exist_ok=True)
    (cfg.session.prompts_dir / "default.md").write_text(
        "你是温柔俏皮的小鲸鱼。", encoding="utf-8"
    )
    cfg.sleep.enabled = cfg.sleep.goodnight_enabled = True
    cfg.sleep.start_time, cfg.sleep.end_time = "03:45", "08:00"
    cfg.sleep.goodnight_lead_minutes = 3
    cfg.sleep.nightly_context_reset_enabled = False
    cfg.napcat.segmented_reply.enable = False
    cfg.memory.enabled = cfg.diary.enabled = False
    cfg.proactive.enabled = cfg.stickers.enabled = False
    for key, val in sleep_overrides.items():
        setattr(cfg.sleep, key, val)
    return cfg


async def _seed_pair(
    store: MessageStore, group_id: str, user_ts: int, bot_ts: int
) -> None:
    await store.append_message(
        group_id=group_id,
        user_id=f"u-{group_id}",
        sender_name="群友",
        role="user",
        content="还在聊",
        created_at=user_ts,
    )
    await store.append_message(
        group_id=group_id,
        user_id="bot",
        sender_name="小鲸鱼",
        role="assistant",
        content="哈哈确实",
        created_at=bot_ts,
    )


def _read_traces(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text("utf-8").splitlines() if s.strip()]


def test_goodnight_config_validation_and_hot_reload() -> None:
    cfg = SleepConfig()
    assert cfg.goodnight_enabled is True
    assert cfg.goodnight_lead_minutes == 3
    assert {"goodnight_enabled", "goodnight_lead_minutes"} <= HOT_RELOAD_SLEEP_FIELDS

    with pytest.raises(ValidationError):
        SleepConfig(goodnight_lead_minutes=0)
    with pytest.raises(ValidationError):
        SleepConfig(goodnight_lead_minutes=16)

    before, after = AppConfig(), AppConfig()
    after.sleep.goodnight_enabled = False
    after.sleep.goodnight_lead_minutes = 10
    assert config_change_requires_restart(before, after) is False

    example_path = Path(__file__).resolve().parents[1] / "config.example.json"
    raw = json.loads(example_path.read_text(encoding="utf-8"))
    assert raw["sleep"]["goodnight_enabled"] is True
    assert raw["sleep"]["goodnight_lead_minutes"] == 3


def test_cross_midnight_goodnight_sleep_date_consistency() -> None:
    cfg = SleepConfig(
        enabled=True,
        start_time="00:02",
        end_time="08:00",
        goodnight_enabled=True,
        goodnight_lead_minutes=5,
    )
    assert cfg.goodnight_sleep_date(datetime(2026, 4, 19, 23, 56, tzinfo=TZ)) is None
    for dt in (
        datetime(2026, 4, 19, 23, 57, tzinfo=TZ),
        datetime(2026, 4, 19, 23, 59, 59, tzinfo=TZ),
        datetime(2026, 4, 20, 0, 0, 1, tzinfo=TZ),
        datetime(2026, 4, 20, 0, 1, 59, tzinfo=TZ),
    ):
        assert cfg.goodnight_sleep_date(dt) == "2026-04-20"
    at_start = datetime(2026, 4, 20, 0, 2, tzinfo=TZ)
    assert cfg.is_in_sleep_window(at_start) is True
    assert cfg.goodnight_sleep_date(at_start) is None

    same = SleepConfig(enabled=True, start_time="03:00", end_time="03:00")
    assert same.goodnight_sleep_date(datetime(2026, 4, 20, 2, 58, tzinfo=TZ)) is None
    assert (
        same.seconds_until_next_goodnight(datetime(2026, 4, 20, 2, 50, tzinfo=TZ))
        is None
    )


@pytest.mark.asyncio
async def test_active_group_goodnight_and_immediate_early_sleep(tmp_path: Path) -> None:
    now_box = [_ts(2026, 4, 20, 3, 40, 0)]
    cfg = _make_config(tmp_path)
    cfg.access.group_mode = "blacklist"
    cfg.access.group_blacklist = ["50005"]
    spy_llm = _SpyLLM()
    bot = SpectraBot(
        cfg,
        llm_client=spy_llm,  # type: ignore[arg-type]
        wall_clock_fn=lambda: float(now_box[0]),
    )
    await bot.start()
    try:
        assert bot._message_store is not None and bot._session_store is not None
        spy_adapter = _SpyAdapter(
            cfg,
            bot._message_store,
            on_message=bot._handle_inbound_message,
            wall_clock_fn=lambda: float(now_box[0]),
        )
        spy_adapter.muted_groups.add("40004")
        bot._adapter = spy_adapter

        now = _ts(2026, 4, 20, 3, 42, 10)
        # 10001: dual-active within 30m (15 user msgs + 1 bot msg) -> SHOULD SEND
        for i in range(15):
            await bot._message_store.append_message(
                group_id="10001",
                user_id="u1",
                sender_name="小明",
                role="user",
                content=f"消息 {i}",
                created_at=now - 300 + i,
            )
        await bot._message_store.append_message(
            group_id="10001",
            user_id="bot",
            sender_name="小鲸鱼",
            role="assistant",
            content="哈哈确实",
            created_at=now - 240,
        )
        # 20002: dead (>30m); 30003: lurking; 40004: muted; 50005: blacklisted
        old = now - BEDTIME_GOODNIGHT_ACTIVE_WINDOW_SEC - 120
        await _seed_pair(bot._message_store, "20002", old, old + 60)
        await _seed_pair(bot._message_store, "30003", now - 120, now - 2700)
        await _seed_pair(bot._message_store, "40004", now - 100, now - 90)
        await _seed_pair(bot._message_store, "50005", now - 100, now - 90)

        now_box[0] = now
        report = await bot.run_bedtime_goodnight_once(now_ts=now)
        assert report is not None
        assert report.sleep_date == "2026-04-20"
        assert report.sent_groups == ("10001",)
        assert {"40004", "50005"} <= set(report.skipped_groups)
        assert "20002" not in report.sent_groups and "30003" not in report.sent_groups

        assert len(spy_llm.complete_calls) == 1
        call = spy_llm.complete_calls[0]
        assert call["scene"] == "bedtime_goodnight" and call["tools"] == ()
        assert call["session_key"] == "group:10001"
        assert "消息 0" not in call["messages"][-1]["content"]
        assert "消息 14" in call["messages"][-1]["content"]

        assert len(spy_adapter.ws_actions) == 1
        assert spy_adapter.ws_actions[0][0] == "send_group_msg"
        assert str(spy_adapter.ws_actions[0][1]["group_id"]) == "10001"
        assert await bot._session_store.has_goodnight_sent("2026-04-20", "10001")
        assert not await bot._session_store.has_goodnight_sent("2026-04-20", "20002")

        traces = _read_traces(cfg.trace.path)
        gn_trace = next(
            (
                t
                for t in traces
                if t["reason"] == "bedtime_goodnight"
                and t["group_id"] == "10001"
                and t["reply_sent"] is True
                and t["dry_run"] is False
            ),
            None,
        )
        assert gn_trace is not None
        assert bot._trace_payload_store is not None
        saved = await bot._trace_payload_store.get_payload(gn_trace["trace_id"])
        assert saved is not None
        payload = saved["payload"]
        assert payload["llm"]["reply_text"] == spy_llm.reply
        assert payload["llm"]["raw_reply"] == spy_llm.reply
        assert payload["delivery"]["dry_run"] is False
        assert payload["delivery"]["reply_db_id"] == gn_trace["reply_db_id"]
        assert payload["delivery"]["error"] is None

        # 2m later (03:44:10): user replies "晚安妈妈" -> filtered_sleep, no wakeup
        now_box[0] = _ts(2026, 4, 20, 3, 44, 10)
        assert bot._is_sleep_blocked("10001", "u1") is True
        assert bot._is_sleep_blocked("20002", "u2") is False
        db_id = await bot._message_store.append_message(
            group_id="10001",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="晚安妈妈",
            created_at=now_box[0],
        )
        await bot._handle_inbound_message(
            InboundMessage(
                db_id=db_id,
                group_id="10001",
                user_id="u1",
                sender_name="小明",
                content="晚安妈妈",
                timestamp=now_box[0],
                message_id="m-gn-reply",
                self_id="bot",
                is_mentioned_bot=True,
                starts_with_at_other=False,
            )
        )
        assert spy_llm.tool_loop_calls == 0
        assert any(
            t["reason"] == "filtered_sleep" and t["group_id"] == "10001"
            for t in _read_traces(cfg.trace.path)
        )

        # After waking up (08:00:00), early sleep expires naturally
        now_box[0] = _ts(2026, 4, 20, 8, 0, 0)
        assert bot._is_sleep_blocked("10001", "u1") is False
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_restart_idempotency_and_cross_midnight_cycle(tmp_path: Path) -> None:
    t_seed = _ts(2026, 4, 19, 23, 55, 0)
    t_before = _ts(2026, 4, 19, 23, 57, 30)
    t_after = _ts(2026, 4, 20, 0, 0, 30)
    now1 = [t_seed]

    cfg1 = _make_config(
        tmp_path, start_time="00:02", end_time="08:00", goodnight_lead_minutes=5
    )
    llm1 = _SpyLLM()
    bot1 = SpectraBot(
        cfg1,
        llm_client=llm1,  # type: ignore[arg-type]
        wall_clock_fn=lambda: float(now1[0]),
    )
    await bot1.start()
    try:
        assert bot1._message_store is not None
        bot1._adapter = _SpyAdapter(
            cfg1,
            bot1._message_store,
            on_message=bot1._handle_inbound_message,
            wall_clock_fn=lambda: float(now1[0]),
        )
        await _seed_pair(bot1._message_store, "77777", t_before - 120, t_before - 60)
        now1[0] = t_before
        rep1 = await bot1.run_bedtime_goodnight_once(now_ts=t_before)
        assert rep1 is not None and rep1.sleep_date == "2026-04-20"
        assert rep1.sent_groups == ("77777",) and len(llm1.complete_calls) == 1
    finally:
        await bot1.close()

    # Restart after midnight (00:00:30, same cycle): hydrated early sleep + no re-send
    cfg2 = _make_config(
        tmp_path, start_time="00:02", end_time="08:00", goodnight_lead_minutes=5
    )
    llm2 = _SpyLLM()
    bot2 = SpectraBot(
        cfg2,
        llm_client=llm2,  # type: ignore[arg-type]
        wall_clock_fn=lambda: float(t_after),
    )
    await bot2.start()
    try:
        assert bot2._message_store is not None
        spy_adapter2 = _SpyAdapter(
            cfg2,
            bot2._message_store,
            on_message=bot2._handle_inbound_message,
            wall_clock_fn=lambda: float(t_after),
        )
        bot2._adapter = spy_adapter2
        assert bot2._is_sleep_blocked("77777", "u1") is True
        rep2 = await bot2.run_bedtime_goodnight_once(now_ts=t_after)
        assert rep2 is not None and rep2.sleep_date == "2026-04-20"
        assert rep2.sent_groups == () and "77777" in rep2.skipped_groups
        assert len(llm2.complete_calls) == 0 and spy_adapter2.ws_actions == []
    finally:
        await bot2.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["global", "per_group"])
async def test_goodnight_respects_global_and_per_group_dry_run(
    tmp_path: Path, mode: str
) -> None:
    now_box = [_ts(2026, 4, 20, 3, 40, 0)]
    now = _ts(2026, 4, 20, 3, 42, 30)
    cfg = _make_config(tmp_path)
    if mode == "global":
        cfg.napcat.dry_run = True
    else:
        cfg.napcat.dry_run = False
        cfg.napcat.dry_run_groups = ["88888"]

    bot = SpectraBot(
        cfg,
        llm_client=_SpyLLM("晚安啦各位~"),  # type: ignore[arg-type]
        wall_clock_fn=lambda: float(now_box[0]),
    )
    await bot.start()
    try:
        assert bot._message_store is not None
        spy_adapter = _SpyAdapter(
            cfg,
            bot._message_store,
            on_message=bot._handle_inbound_message,
            wall_clock_fn=lambda: float(now_box[0]),
        )
        bot._adapter = spy_adapter
        await _seed_pair(bot._message_store, "88888", now - 100, now - 50)

        now_box[0] = now
        report = await bot.run_bedtime_goodnight_once(now_ts=now)
        assert report is not None and report.sent_groups == ("88888",)
        assert spy_adapter.ws_actions == []

        row = await bot._db.fetchone(
            "SELECT dry_run FROM goodnight_log WHERE sleep_date = ? AND group_id = ?",
            ("2026-04-20", "88888"),
        )
        assert row is not None and int(row["dry_run"]) == 1
        assert any(
            t["reason"] == "bedtime_goodnight"
            and t["group_id"] == "88888"
            and t["dry_run"] is True
            for t in _read_traces(cfg.trace.path)
        )
        # PR #81: dry-run goodnight does NOT lock out live replies in memory.
        assert bot._is_sleep_blocked("88888", "u1") is False
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_hot_reload_wakes_nightly_scheduler_on_goodnight_change(
    tmp_path: Path,
) -> None:
    now = _ts(2026, 4, 20, 3, 30, 0)
    bot = SpectraBot(
        _make_config(tmp_path),
        llm_client=_SpyLLM(),  # type: ignore[arg-type]
        wall_clock_fn=lambda: float(now),
    )
    assert bot._seconds_until_next_goodnight(float(now)) == pytest.approx(720.0)
    bot._nightly_config_changed.clear()
    await bot.apply_hot_config(_make_config(tmp_path, goodnight_lead_minutes=10))
    assert bot._nightly_config_changed.is_set() is True
    assert bot._seconds_until_next_goodnight(float(now)) == pytest.approx(300.0)
