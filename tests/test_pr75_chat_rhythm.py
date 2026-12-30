"""Tests for PR #75: group chat rhythm, reply budget, and tail trimming."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from spectra.bot import SpectraBot, trim_initiation_tail_bubbles
from spectra.config import (
    DEFAULT_DIRECTOR_PERSONA_CARD,
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    AppConfig,
    SegmentedReplyConfig,
)
from spectra.db import Database
from spectra.director import (
    DirectorDecision,
    DirectorResult,
    ReplyBrief,
    _parse_reply_brief,
    parse_director_response,
)
from spectra.gate import EntryGate
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, split_reply_text
from spectra.sessions import format_director_dynamic_reminder


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)
        await asyncio.sleep(0)


@dataclass
class _FakeUsage:
    input_other: int = 10
    input_cached: int = 5
    output: int = 12


@dataclass
class _FakeLLMResult:
    content: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 1
    usage: _FakeUsage = field(default_factory=_FakeUsage)


class _FakeLLM:
    def __init__(self, replies: list[str] | str = "收到啦。") -> None:
        self._replies = [replies] if isinstance(replies, str) else list(replies)
        self.calls: list[list[dict[str, Any]]] = []
        self.on_call: Any = None

    async def run_tool_loop(
        self, messages: list[dict[str, Any]], **kw: Any
    ) -> _FakeLLMResult:
        self.calls.append(list(messages))
        if callable(self.on_call):
            res = self.on_call(len(self.calls), messages)
            if asyncio.iscoroutine(res):
                await res
        text = self._replies[min(len(self.calls) - 1, len(self._replies) - 1)]
        return _FakeLLMResult(content=text, messages=list(messages))

    async def shutdown(self) -> None:
        return None

    async def close(self) -> None:
        return None


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._ms: MessageStore | None = None
        self.wall_ts = 1_700_000_100

    def is_group_muted(self, group_id: str) -> bool:
        return False

    def consume_unmute_anchor(self, group_id: str) -> Any:
        return None

    async def send_reply(self, text: str, **kw: Any) -> int | None:
        self.sent.append({"text": text, **kw})
        if self._ms is not None and kw.get("group_id") is not None:
            return await self._ms.append_message(
                group_id=kw["group_id"],
                user_id=kw.get("self_id") or "bot1",
                sender_name="Bot",
                role="assistant",
                content=text,
                created_at=self.wall_ts,
            )
        return None

    async def start(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    async def close(self) -> None:
        return None


class _FakeDir:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.calls: list[dict[str, Any]] = []
        self.is_configured = True

    async def evaluate(self, **kw: Any) -> DirectorResult:
        self.calls.append(kw)
        return self._fn(kw)

    async def shutdown(self) -> None:
        return None

    async def close(self) -> None:
        return None


def _msg(
    db_id: int,
    group_id: str = "g_rhythm",
    user_id: str = "u1",
    content: str = "你好",
    *,
    mentioned: bool = False,
    msg_id: str | None = None,
    ts: int = 1_700_000_100,
    reply_to: str | None = None,
) -> InboundMessage:
    return InboundMessage(
        db_id=db_id,
        message_id=msg_id or f"pm_{db_id}",
        self_id="bot1",
        group_id=group_id,
        user_id=user_id,
        sender_name=f"User_{user_id}",
        content=content,
        is_mentioned_bot=mentioned,
        starts_with_at_other=False,
        timestamp=ts,
        reply_to_message_id=reply_to,
    )


async def _make_bot(
    tmp_path: Path,
    dir_fn: Any,
    replies: list[str] | str = "收到啦。",
    *,
    gate_overrides: dict[str, Any] | None = None,
    dry_run: bool = False,
    stickers_enabled: bool = False,
    clock: _FakeClock | None = None,
    wall_ts: list[float] | None = None,
) -> tuple[SpectraBot, _FakeLLM, _FakeAdapter, _FakeClock, list[float]]:
    clk = clock or _FakeClock(start=1000.0)
    wts = wall_ts or [1_700_000_100.0]
    gate_cfg: dict[str, Any] = {
        "proactive_mode": "on",
        "density_limit_enabled": True,
        "proactive_cooldown_sec": 90.0,
        "proactive_max_per_hour": 5,
        "density_max_replies": 4,
    }
    if gate_overrides:
        gate_cfg.update(gate_overrides)
    cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        napcat={"dry_run": dry_run, "bot_name": "Bot"},
        gate=gate_cfg,
        director={
            "natural_batch_debounce_sec": 0.0,
            "low_signal_skip_enabled": False,
        },
        sleep={"enabled": False},
        memory={"enabled": False},
        stickers={"enabled": stickers_enabled},
        trace={
            "enabled": True,
            "path": tmp_path / "traces.jsonl",
            "capture_payloads": True,
        },
    )
    llm = _FakeLLM(replies)
    adapter = _FakeAdapter()
    adapter.wall_ts = int(wts[0])
    bot = SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        adapter=adapter,  # type: ignore[arg-type]
        director_client=_FakeDir(dir_fn),  # type: ignore[arg-type]
        clock_fn=clk,
        sleep_fn=clk.sleep,
        wall_clock_fn=lambda: wts[0],
        rand_fn=lambda: 0.0,
    )
    return bot, llm, adapter, clk, wts


@pytest.mark.asyncio
async def test_reply_kind_continuation_and_last_replied_users_lifecycle(
    tmp_path: Path,
) -> None:
    clock = _FakeClock(start=500.0)
    async with Database(tmp_path / "bot.db") as db:
        store = MessageStore(db)
        await store.init()
        async with EntryGate(
            AppConfig(), store, clock_fn=clock, sleep_fn=clock.sleep
        ) as gate:
            # Restart fail-closed: no in-memory anchor -> initiation even if to_self.
            assert (
                gate.classify_group_reply_kind(
                    "g1",
                    batch_mentioned=False,
                    is_to_self=True,
                    target_user_id="u1",
                    intervening_other_messages=0,
                )
                == "initiation"
            )
            assert (
                gate.classify_group_reply_kind(
                    "g1",
                    batch_mentioned=True,
                    is_to_self=False,
                    target_user_id="u1",
                )
                == "mentioned"
            )

            # @ mention reply records u1 in last_replied_users.
            gate.record_group_reply(
                "g1", reply_kind="mentioned", target_user_id="u1", reply_db_id=10
            )
            assert gate.get_last_replied_users("g1") == ("u1",)

            # Regular u1 within 120s and < 2 intervening -> continuation.
            clock.now += 100.0
            assert (
                gate.classify_group_reply_kind(
                    "g1",
                    batch_mentioned=False,
                    is_to_self=True,
                    target_user_id="u1",
                    intervening_other_messages=1,
                )
                == "continuation"
            )
            # 2 intervening -> initiation.
            assert (
                gate.classify_group_reply_kind(
                    "g1",
                    batch_mentioned=False,
                    is_to_self=True,
                    target_user_id="u1",
                    intervening_other_messages=2,
                )
                == "initiation"
            )
            # Bystander u2 at 100s (> 60s) -> initiation.
            assert (
                gate.classify_group_reply_kind(
                    "g1",
                    batch_mentioned=False,
                    is_to_self=True,
                    target_user_id="u2",
                    intervening_other_messages=0,
                )
                == "initiation"
            )

            # Expired (> 120s) clears last_replied_users.
            clock.now += 25.0
            assert gate.get_last_replied_users("g1") == ()
            assert (
                gate.classify_group_reply_kind(
                    "g1",
                    batch_mentioned=False,
                    is_to_self=True,
                    target_user_id="u1",
                    intervening_other_messages=0,
                )
                == "initiation"
            )

            # Bystander slot within 60s with 0 intervening merges into MRU (max 2).
            gate.record_group_reply(
                "g1", reply_kind="mentioned", target_user_id="u1", reply_db_id=20
            )
            clock.now += 30.0
            assert (
                gate.classify_group_reply_kind(
                    "g1",
                    batch_mentioned=False,
                    is_to_self=True,
                    target_user_id="u2",
                    intervening_other_messages=0,
                )
                == "continuation"
            )
            # Bystander with 1 intervening -> initiation.
            assert (
                gate.classify_group_reply_kind(
                    "g1",
                    batch_mentioned=False,
                    is_to_self=True,
                    target_user_id="u2",
                    intervening_other_messages=1,
                )
                == "initiation"
            )
            gate.record_group_reply(
                "g1", reply_kind="continuation", target_user_id="u2", reply_db_id=22
            )
            assert gate.get_last_replied_users("g1") == ("u1", "u2")
            gate.record_group_reply(
                "g1", reply_kind="continuation", target_user_id="u3", reply_db_id=24
            )
            assert gate.get_last_replied_users("g1") == ("u2", "u3")

            # New initiation resets last_replied_users to only the new target.
            gate.record_group_reply(
                "g1", reply_kind="initiation", target_user_id="u4", reply_db_id=30
            )
            assert gate.get_last_replied_users("g1") == ("u4",)

            # Idle reset clears continuation state completely.
            gate.clear_group_continuation("g1")
            assert gate.get_last_replied_users("g1") == ()
            assert gate.get_last_bot_reply_db_id("g1") is None


@pytest.mark.asyncio
async def test_four_hard_brakes_and_slow_group_15min_unfreeze(tmp_path: Path) -> None:
    clock = _FakeClock(start=2000.0)
    async with Database(tmp_path / "bot.db") as db:
        store = MessageStore(db)
        await store.init()
        cfg = AppConfig()
        assert cfg.gate.proactive_cooldown_sec == 90.0
        assert cfg.gate.proactive_max_per_hour == 5
        assert cfg.gate.density_max_replies == 4
        assert cfg.jev.still_fits_enabled is False
        assert cfg.jev.low_value_check_enabled is False

        cfg_no_backoff = cfg.model_copy(deep=True)
        cfg_no_backoff.gate.unanswered_backoff_threshold = 0
        async with EntryGate(
            cfg_no_backoff, store, clock_fn=clock, sleep_fn=clock.sleep
        ) as gate:
            batch = (_msg(1, "g1", "u1", "hi"),)
            # 1. proactive_cooldown_sec (90s): only initiation triggers & is blocked.
            gate.record_group_reply("g1", reply_kind="mentioned", target_user_id="u1")
            assert (
                gate.check_director_guardrails(
                    "g1",
                    batch,
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                    reply_kind="initiation",
                )
                is None
            )
            gate.record_group_reply("g1", reply_kind="initiation", target_user_id="u1")
            clock.now += 89.0
            assert (
                gate.check_director_guardrails(
                    "g1",
                    batch,
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                    reply_kind="initiation",
                )
                == "filtered_proactive_cooldown"
            )
            # continuation is exempt from cooldown!
            assert (
                gate.check_director_guardrails(
                    "g1",
                    batch,
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                    reply_kind="continuation",
                )
                is None
            )
            clock.now += 1.0
            assert (
                gate.check_director_guardrails(
                    "g1",
                    batch,
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                    reply_kind="initiation",
                )
                is None
            )

            # 2. Recent share (AND: last 10 msgs AND <= 900s).
            t0 = 1_700_000_000
            await store.append_message(
                group_id="g_share",
                user_id="bot1",
                sender_name="Bot",
                role="assistant",
                content="hi",
                created_at=t0,
            )
            await store.append_message(
                group_id="g_share",
                user_id="u1",
                sender_name="U1",
                role="user",
                content="ok",
                created_at=t0 + 10,
            )
            assert await gate.has_recent_bot_share("g_share", now_ts=t0 + 900) is True
            assert (
                gate.check_director_guardrails(
                    "g_share",
                    batch,
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                    reply_kind="initiation",
                    recent_share_hit=True,
                )
                == "filtered_recent_share"
            )
            # Slow group: 15 min passed (> 900s) -> unfrozen even with < 10 msgs!
            assert await gate.has_recent_bot_share("g_share", now_ts=t0 + 901) is False
            # Fast group: 10 user msgs push bot out of window even within 900s.
            for i in range(10):
                await store.append_message(
                    group_id="g_share",
                    user_id="u2",
                    sender_name="U2",
                    role="user",
                    content=f"m{i}",
                    created_at=t0 + 20 + i,
                )
            assert await gate.has_recent_bot_share("g_share", now_ts=t0 + 100) is False

            # 3. density_max_replies = 4 counts ALL replies, blocks ONLY initiation.
            for kind in ("mentioned", "continuation", "mentioned", "continuation"):
                gate.record_group_reply("g_den", reply_kind=kind, target_user_id="u1")  # type: ignore[arg-type]
            assert (
                gate.check_director_guardrails(
                    "g_den",
                    batch,
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                    reply_kind="initiation",
                )
                == "filtered_density_cap"
            )
            assert (
                gate.check_director_guardrails(
                    "g_den",
                    batch,
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                    reply_kind="continuation",
                )
                is None
            )

            # 4. proactive_max_per_hour = 5 counts ONLY initiation.
            for _ in range(5):
                gate.record_group_reply(
                    "g_hr", reply_kind="initiation", target_user_id="u1"
                )
                clock.now += 400.0  # clear 300s density & 90s cooldown
            assert (
                gate.check_director_guardrails(
                    "g_hr",
                    batch,
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                    reply_kind="initiation",
                )
                == "filtered_hourly_cap"
            )
            assert (
                gate.check_director_guardrails(
                    "g_hr",
                    batch,
                    batch_mentioned=False,
                    target_user_id="u1",
                    affinity=None,
                    reply_kind="continuation",
                )
                is None
            )


@pytest.mark.asyncio
async def test_guardrail_order_wait_ignore_and_dry_run_would_backoff(
    tmp_path: Path,
) -> None:
    action_box = ["wait"]

    def _dir(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        if action_box[0] == "reply":
            return DirectorResult(
                [],
                DirectorDecision(
                    action="reply",
                    target_msg_id=int(last["id"]),
                    addressee="open_to_group",
                    reply_brief=ReplyBrief(intent="react", direction="附和一下"),
                ),
            )
        return DirectorResult([], DirectorDecision(action=action_box[0]))  # type: ignore[arg-type]

    bot, llm, adapter, clock, wts = await _make_bot(
        tmp_path,
        _dir,
        gate_overrides={
            "proactive_cooldown_sec": 0.0,
            "unanswered_backoff_threshold": 2,
            "density_limit_enabled": False,
        },
        dry_run=True,
    )
    async with bot:
        assert bot.gate and bot.message_store and bot.trace_payload_store
        adapter._ms = bot.message_store

        # Trigger dry-run shadow backoff (2 unanswered initiations).
        bot.gate.record_group_reply("g_dry", reply_kind="initiation", dry_run=True)
        bot.gate.record_group_reply("g_dry", reply_kind="initiation", dry_run=True)
        # PR #81: dry-run snapshot reads _dry_run_backoff_until; live stays False.
        assert (
            bot.gate.get_group_rate_snapshot("g_dry", dry_run=True)[
                "in_unanswered_backoff"
            ]
            is True
        )
        assert (
            bot.gate.get_group_rate_snapshot("g_dry", dry_run=False)[
                "in_unanswered_backoff"
            ]
            is False
        )

        # wait does NOT run guardrails even when backoff/cooldown would apply.
        m1_id = await bot.message_store.append_message(
            group_id="g_dry",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="等等",
            created_at=int(wts[0]),
        )
        action_box[0] = "wait"
        held = await bot._process_director_batch_body(
            "g_dry", (_msg(m1_id, "g_dry", "u1", "等等"),), trace_id="tr_wait"
        )
        assert held is True
        assert len(llm.calls) == 0

        # ignore does NOT hit guardrails.
        m2_id = await bot.message_store.append_message(
            group_id="g_dry",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="无事",
            created_at=int(wts[0]) + 1,
        )
        action_box[0] = "ignore"
        await bot._process_director_batch_body(
            "g_dry", (_msg(m2_id, "g_dry", "u1", "无事"),), trace_id="tr_ign"
        )
        assert len(llm.calls) == 0

        # dry-run reply is NOT blocked; trace records would_backoff=True.
        m3_id = await bot.message_store.append_message(
            group_id="g_dry",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="聊聊这个",
            created_at=int(wts[0]) + 2,
        )
        action_box[0] = "reply"
        await bot._process_director_batch_body(
            "g_dry", (_msg(m3_id, "g_dry", "u1", "聊聊这个"),), trace_id="tr_dry_reply"
        )
        assert len(llm.calls) == 1
        saved = await bot.trace_payload_store.get_payload("tr_dry_reply")
        assert saved is not None
        assert saved["payload"]["gate"]["reply_kind"] == "initiation"
        assert saved["payload"]["gate"]["would_backoff"] is True
        assert saved["payload"]["director"]["would_backoff"] is True


@pytest.mark.asyncio
async def test_bystander_debounce_burst_continuation_e2e(tmp_path: Path) -> None:
    def _dir(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        return DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(last["id"]),
                addressee="to_self",
                reply_brief=ReplyBrief(intent="react", direction="接一下"),
            ),
        )

    bot, llm, adapter, clock, wts = await _make_bot(tmp_path, _dir, replies="对的。")
    async with bot:
        assert bot.gate and bot.message_store and bot.trace_payload_store
        adapter._ms = bot.message_store

        # Bot previously replied to u1.
        bot_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="bot1",
            sender_name="Bot",
            role="assistant",
            content="先回答u1",
            created_at=int(wts[0]),
        )
        bot.gate.record_group_reply(
            "g1", reply_kind="initiation", target_user_id="u1", reply_db_id=bot_id
        )

        # Bystander u2 sends 2 rapid messages (single-person debounce burst) 15s later.
        clock.now += 15.0
        wts[0] += 15.0
        adapter.wall_ts = int(wts[0])
        b1 = await bot.message_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="等下",
            created_at=int(wts[0]),
        )
        b2 = await bot.message_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="你是说这个吗",
            created_at=int(wts[0]) + 1,
        )
        await bot._process_director_batch_body(
            "g1",
            (_msg(b1, "g1", "u2", "等下"), _msg(b2, "g1", "u2", "你是说这个吗")),
            trace_id="tr_burst",
        )
        assert len(adapter.sent) == 1
        assert bot.gate.get_last_replied_users("g1") == ("u1", "u2")
        saved = await bot.trace_payload_store.get_payload("tr_burst")
        assert saved is not None
        assert saved["payload"]["gate"]["reply_kind"] == "continuation"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "expected_cancelled", "expected_reason"),
    [
        ("new_assistant", True, "new_assistant_reply"),
        ("three_other_users", True, "other_users_moved_on"),
        ("two_other_users", False, None),
        ("three_same_user", False, None),
        ("other_replied_target", True, "other_user_replied_to_target"),
        ("self_replied_target", False, None),
    ],
)
async def test_deterministic_stale_gate_conditions(
    tmp_path: Path,
    scenario: str,
    expected_cancelled: bool,
    expected_reason: str | None,
) -> None:
    def _dir(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        return DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(last["id"]),
                addressee="open_to_group",
                reply_brief=ReplyBrief(intent="react", direction="接一句"),
            ),
        )

    bot, llm, adapter, clock, wts = await _make_bot(tmp_path, _dir, replies="不错。")
    async with bot:
        assert bot.message_store and bot.trace_payload_store
        adapter._ms = bot.message_store

        t_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="今天好热",
            created_at=int(wts[0]),
            platform_message_id="pm_target",
        )

        async def _inject(_call_idx: int, _msgs: Any) -> None:
            assert bot.message_store is not None
            if scenario == "new_assistant":
                await bot.message_store.append_message(
                    group_id="g1",
                    user_id="bot1",
                    sender_name="Bot",
                    role="assistant",
                    content="刚发过",
                    created_at=int(wts[0]) + 1,
                )
            elif scenario == "three_other_users":
                for i in range(3):
                    await bot.message_store.append_message(
                        group_id="g1",
                        user_id=f"u{i + 2}",
                        sender_name=f"U{i + 2}",
                        role="user",
                        content=f"新消息{i}",
                        created_at=int(wts[0]) + 1 + i,
                    )
            elif scenario == "two_other_users":
                for i in range(2):
                    await bot.message_store.append_message(
                        group_id="g1",
                        user_id=f"u{i + 2}",
                        sender_name=f"U{i + 2}",
                        role="user",
                        content=f"新消息{i}",
                        created_at=int(wts[0]) + 1 + i,
                    )
            elif scenario == "three_same_user":
                for i in range(3):
                    await bot.message_store.append_message(
                        group_id="g1",
                        user_id="u1",
                        sender_name="Alice",
                        role="user",
                        content=f"补充{i}",
                        created_at=int(wts[0]) + 1 + i,
                    )
            elif scenario == "other_replied_target":
                await bot.message_store.append_message(
                    group_id="g1",
                    user_id="u2",
                    sender_name="Bob",
                    role="user",
                    content="确实热",
                    created_at=int(wts[0]) + 1,
                    reply_to_message_id="pm_target",
                )
            elif scenario == "self_replied_target":
                await bot.message_store.append_message(
                    group_id="g1",
                    user_id="u1",
                    sender_name="Alice",
                    role="user",
                    content="我再补充",
                    created_at=int(wts[0]) + 1,
                    reply_to_message_id="pm_target",
                )

        llm.on_call = _inject
        await bot._process_director_batch_body(
            "g1",
            (_msg(t_id, "g1", "u1", "今天好热", msg_id="pm_target"),),
            trace_id=f"tr_{scenario}",
        )
        assert (len(adapter.sent) == 0) is expected_cancelled
        saved = await bot.trace_payload_store.get_payload(f"tr_{scenario}")
        assert saved is not None
        if expected_cancelled:
            assert (
                saved["payload"]["delivery"]["skip_reason"]
                == "cancelled_stale_deterministic"
            )
            assert (
                saved["payload"]["delivery"]["stale_check"]["deterministic_reason"]
                == expected_reason
            )
        else:
            assert saved["payload"]["delivery"]["skip_reason"] is None


@pytest.mark.asyncio
async def test_deterministic_stale_gate_covers_pure_sticker(tmp_path: Path) -> None:
    def _dir(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        return DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(last["id"]),
                addressee="open_to_group",
                reply_brief=ReplyBrief(intent="react", direction="丢个表情"),
            ),
        )

    bot, llm, adapter, clock, wts = await _make_bot(
        tmp_path, _dir, replies="&&开心拍手&&", stickers_enabled=True
    )
    async with bot:
        assert bot.message_store and bot.trace_payload_store
        t_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="好耶",
            created_at=int(wts[0]),
            platform_message_id="pm_stk",
        )

        async def _inject(_idx: int, _msgs: Any) -> None:
            assert bot.message_store is not None
            await bot.message_store.append_message(
                group_id="g1",
                user_id="bot1",
                sender_name="Bot",
                role="assistant",
                content="早回过了",
                created_at=int(wts[0]) + 1,
            )

        llm.on_call = _inject
        await bot._process_director_batch_body(
            "g1",
            (_msg(t_id, "g1", "u1", "好耶", msg_id="pm_stk"),),
            trace_id="tr_pure_sticker",
        )
        assert len(adapter.sent) == 0
        saved = await bot.trace_payload_store.get_payload("tr_pure_sticker")
        assert saved is not None
        assert (
            saved["payload"]["delivery"]["skip_reason"]
            == "cancelled_stale_deterministic"
        )


def test_director_react_rename_prompts_and_speaker_budget() -> None:
    # Alias & unknown fallback.
    assert _parse_reply_brief(
        {"intent": "engage", "direction": "hi"}, ()
    ) == ReplyBrief(intent="react", direction="hi", avoid="")
    assert _parse_reply_brief({"intent": "engage"}, ()) == ReplyBrief(
        intent="react", direction="", avoid=""
    )
    assert _parse_reply_brief({"intent": "weird", "direction": "hi"}, ()) == ReplyBrief(
        intent="react", direction="hi", avoid=""
    )
    assert _parse_reply_brief(None, ("点1", "点2")) == ReplyBrief(
        intent="react", direction="点1；点2", avoid=""
    )
    parsed = parse_director_response(
        {
            "message_updates": [],
            "decision": {
                "action": "reply",
                "target_msg_id": 1,
                "reply_brief": {"intent": "engage", "direction": "接一句"},
            },
        }
    )
    assert parsed is not None and parsed[1].reply_brief == ReplyBrief(
        intent="react", direction="接一句", avoid=""
    )

    # Prompt updates.
    assert "严重熬夜" not in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "冲我来" in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "最低优先级" in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "尚未有他人回应" in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "help|humor|care|react" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "严禁代写台词或句式" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "默认留空字符串" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "随口接一句（react）" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    assert "严重熬夜" not in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    assert "不请自来时只给 1–2 句" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT

    # Speaker dynamic reminder budget matrix.
    tz = ZoneInfo("Asia/Shanghai")
    for kind in ("mentioned", "continuation"):
        r_help = format_director_dynamic_reminder(
            timestamp=1_700_000_000,
            tz=tz,
            reply_brief=ReplyBrief(intent="help", direction="排查超时"),
            reply_kind=kind,
        )
        assert "最多 1 个必要澄清问句" in r_help
        assert "[NO_REPLY]" not in r_help

    # Unsolicited open_to_group + help is tightened and gets [NO_REPLY] exit!
    r_init_help = format_director_dynamic_reminder(
        timestamp=1_700_000_000,
        tz=tz,
        reply_brief=ReplyBrief(intent="help", direction="排查超时"),
        reply_kind="initiation",
    )
    assert (
        "保持你当前人设的自然口吻，通常 1 条气泡为主，轻斗嘴或连击时最多 3 条，"
        "长度服从表达；"
        "说完就停，不提问、不以问句收尾。" in r_init_help
    )
    assert "[NO_REPLY]" in r_init_help

    # Solicited non-help is tightened, no [NO_REPLY].
    r_men_react = format_director_dynamic_reminder(
        timestamp=1_700_000_000,
        tz=tz,
        reply_brief={"intent": "engage", "direction": "吐槽"},
        reply_kind="mentioned",
    )
    assert "随口接一句" in r_men_react
    assert "(react)" not in r_men_react
    assert (
        "保持你当前人设的自然口吻，通常 1 条气泡为主，轻斗嘴或连击时最多 3 条"
        in r_men_react
    )
    assert "[NO_REPLY]" not in r_men_react


def test_narrow_tail_bubble_trimmer_and_shadow_question() -> None:
    seg = SegmentedReplyConfig()

    # Never deletes first bubble even when matching.
    out, trimmed, shadow = trim_initiation_tail_bubbles(
        "要不要喝奶茶？", intent="react", seg_cfg=seg
    )
    assert out == "要不要喝奶茶？"
    assert trimmed == []
    assert shadow is True

    # Strips multiple matching tail bubbles, stops at first non-matching.
    out, trimmed, shadow = trim_initiation_tail_bubbles(
        "这确实挺离谱的。需要我帮你查一下吗？要不我再讲讲细节？",
        intent="react",
        seg_cfg=seg,
    )
    assert out == "这确实挺离谱的。"
    assert trimmed == ["需要我帮你查一下吗？", "要不我再讲讲细节？"]
    assert shadow is False

    # Stops at non-matching tail even if earlier bubble matches.
    out, trimmed, shadow = trim_initiation_tail_bubbles(
        "第一句。要不要看看？哈哈算了没事。",
        intent="react",
        seg_cfg=seg,
    )
    assert trimmed == []
    assert out == "第一句。要不要看看？哈哈算了没事。"
    assert shadow is False

    # Negative lookahead: 要不然 is NOT trimmed.
    out, trimmed, shadow = trim_initiation_tail_bubbles(
        "今天太累了。要不然明天再说吧。",
        intent="react",
        seg_cfg=seg,
    )
    assert trimmed == []

    # Either-or trimmed for non-humor, preserved for humor!
    out_r, trim_r, _ = trim_initiation_tail_bubbles(
        "报错看着像环境问题。你是用Linux还是macOS？",
        intent="help",
        seg_cfg=seg,
    )
    assert trim_r == ["你是用Linux还是macOS？"]
    assert out_r == "报错看着像环境问题。"

    # PR #109: Natural rhetorical banter with 你/吗 is allowed, while explicit
    # solicitation / follow-up questions are still trimmed.
    out_h, trim_h, shadow_h = trim_initiation_tail_bubbles(
        "笑死我了。你准备什么时候去？",
        intent="humor",
        seg_cfg=seg,
    )
    assert trim_h == ["你准备什么时候去？"]
    assert out_h == "笑死我了。"
    assert shadow_h is False

    out_ok, trim_ok, shadow_ok = trim_initiation_tail_bubbles(
        "笑死我了。这也能赢？",
        intent="humor",
        seg_cfg=seg,
    )
    assert trim_ok == []
    assert out_ok == "笑死我了。这也能赢？"
    assert shadow_ok is True


@pytest.mark.asyncio
async def test_initiation_sticker_budget_and_trace_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _dir(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        return DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(last["id"]),
                addressee="open_to_group",
                reply_brief=ReplyBrief(intent="react", direction="接一句"),
            ),
        )

    bot, llm, adapter, clock, wts = await _make_bot(
        tmp_path,
        _dir,
        replies=[
            "第一句。第二句。\n&&开心&&",
            "只有一句。需要我帮你查吗？\n&&开心&&",
        ],
        stickers_enabled=True,
    )

    @dataclass
    class _FakeSticker:
        id: int = 1
        description: str = "开心"
        category: str = "mood"

    class _FakeStickerStore:
        def __init__(self) -> None:
            self.resolved_calls = 0

        async def has_enabled_stickers(self, **kw: Any) -> bool:
            return True

        async def resolve_stickers_for_queries(
            self, queries: list[str], **kw: Any
        ) -> list[_FakeSticker]:
            self.resolved_calls += 1
            return [_FakeSticker()]

        async def record_used(self, ids: list[int]) -> None:
            return None

    import spectra.bot as bot_mod

    monkeypatch.setattr(
        bot_mod, "load_sticker_base64_uri", lambda rec, storage_dir: "base64://AAA"
    )

    async with bot:
        assert bot.message_store and bot.trace_payload_store
        fake_ss = _FakeStickerStore()
        bot._sticker_store = fake_ss  # type: ignore[assignment]
        adapter._ms = bot.message_store

        # Turn 1: 2 text bubbles -> PR #117 no longer suppresses sticker for
        # initiation_bubble_budget; sticker is preserved and trace keeps queries.
        m1 = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="消息1",
            created_at=int(wts[0]),
        )
        await bot._process_director_batch_body(
            "g1", (_msg(m1, "g1", "u1", "消息1"),), trace_id="tr_stk_2"
        )
        assert fake_ss.resolved_calls == 1
        assert len(adapter.sent[0]["stickers"]) == 1
        saved1 = await bot.trace_payload_store.get_payload("tr_stk_2")
        assert saved1 is not None
        assert saved1["payload"]["delivery"]["sticker_queries"] == ["开心"]

        # Turn 2: advance past 15min & 90s; 2nd bubble trimmed -> keep sticker.
        clock.now += 1000.0
        wts[0] += 1000.0
        adapter.wall_ts = int(wts[0])
        m2 = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="消息2",
            created_at=int(wts[0]),
        )
        await bot._process_director_batch_body(
            "g1", (_msg(m2, "g1", "u1", "消息2"),), trace_id="tr_stk_1"
        )
        assert fake_ss.resolved_calls == 2
        assert len(adapter.sent[1]["stickers"]) == 1
        assert adapter.sent[1]["text"] == "只有一句。"
        saved = await bot.trace_payload_store.get_payload("tr_stk_1")
        assert saved is not None
        assert saved["payload"]["delivery"]["trimmed_tail"] == ["需要我帮你查吗？"]
        assert saved["payload"]["delivery"]["shadow_tail_question"] is False


def test_trim_initiation_preserves_words_mode_and_cleanup_rule() -> None:
    """P1-1: raw pieces are preserved so re-splitting and shadow checks stay exact."""
    seg_words = SegmentedReplyConfig(split_mode="words")
    out_q, trim_q, shadow_q = trim_initiation_tail_bubbles(
        "要不要喝奶茶？", intent="react", seg_cfg=seg_words
    )
    assert out_q == "要不要喝奶茶？"
    assert trim_q == []
    assert shadow_q is True

    out_w, trim_w, shadow_w = trim_initiation_tail_bubbles(
        "第一句。第二句。需要我帮你查一下吗？", intent="react", seg_cfg=seg_words
    )
    assert trim_w == ["需要我帮你查一下吗"]
    assert out_w == "第一句。第二句。"
    assert shadow_w is False
    assert split_reply_text(out_w, seg_words) == ["第一句", "第二句"]

    seg_clean = SegmentedReplyConfig(content_cleanup_rule=r"。$")
    out_c, trim_c, shadow_c = trim_initiation_tail_bubbles(
        "第一句。第二句。需要我帮你查一下吗？", intent="react", seg_cfg=seg_clean
    )
    assert trim_c == ["需要我帮你查一下吗？"]
    assert out_c == "第一句。第二句。"
    assert shadow_c is False
    assert split_reply_text(out_c, seg_clean) == ["第一句", "第二句"]


@pytest.mark.asyncio
async def test_hot_window_refusal_recorded_when_director_ignores(
    tmp_path: Path,
) -> None:
    """P1-2: refusal keywords in hot window set cooldown even on Director ignore."""
    decisions: list[DirectorDecision] = []

    def _dir(kw: dict[str, Any]) -> DirectorResult:
        return DirectorResult([], decisions.pop(0))

    bot, llm, adapter, clock, wts = await _make_bot(
        tmp_path,
        _dir,
        gate_overrides={
            "proactive_cooldown_sec": 0.0,
            "hot_window_sec": 60.0,
            "refusal_cooldown_sec": 600.0,
            "unanswered_backoff_threshold": 0,
            "density_limit_enabled": False,
        },
    )
    async with bot:
        assert bot.gate and bot.message_store and bot.trace_payload_store
        adapter._ms = bot.message_store

        bot.gate.record_group_reply(
            "g1", reply_kind="mentioned", target_user_id="u1", reply_db_id=1
        )
        # 1. pair_private with refusal keyword must NOT trigger cooldown.
        clock.now += 5.0
        m_priv = await bot.message_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="行了闭嘴吧",
            created_at=int(wts[0]) + 5,
        )
        decisions.append(DirectorDecision(action="ignore", addressee="pair_private"))
        await bot._process_director_batch_body(
            "g1", (_msg(m_priv, "g1", "u2", "行了闭嘴吧"),), trace_id="tr_priv_ref"
        )
        assert (
            bot.gate.check_director_guardrails(
                "g1",
                (_msg(m_priv + 1, "g1", "u3", "普通消息"),),
                batch_mentioned=False,
                target_user_id="u3",
                affinity=None,
                reply_kind="initiation",
            )
            is None
        )

        # 2. open_to_group with action="ignore" sets refusal cooldown cleanly.
        m_ref = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="行了闭嘴吧",
            created_at=int(wts[0]) + 10,
        )
        decisions.append(DirectorDecision(action="ignore", addressee="open_to_group"))
        await bot._process_director_batch_body(
            "g1", (_msg(m_ref, "g1", "u1", "行了闭嘴吧"),), trace_id="tr_ign_ref"
        )
        saved_ign = await bot.trace_payload_store.get_payload("tr_ign_ref")
        assert saved_ign is not None
        assert saved_ign["payload"]["gate"]["reason"] == "director_ignore"

        # 3. Subsequent initiation is blocked by filtered_refusal_cooldown.
        m_next = await bot.message_store.append_message(
            group_id="g1",
            user_id="u3",
            sender_name="Carol",
            role="user",
            content="大家吃啥",
            created_at=int(wts[0]) + 20,
        )
        decisions.append(
            DirectorDecision(
                action="reply",
                target_msg_id=m_next,
                addressee="open_to_group",
                reply_brief=ReplyBrief(intent="react", direction="接一句"),
            )
        )
        await bot._process_director_batch_body(
            "g1", (_msg(m_next, "g1", "u3", "大家吃啥"),), trace_id="tr_after_ref"
        )
        assert len(adapter.sent) == 0
        saved_after = await bot.trace_payload_store.get_payload("tr_after_ref")
        assert saved_after is not None
        assert saved_after["payload"]["gate"]["reason"] == "filtered_refusal_cooldown"


@pytest.mark.asyncio
async def test_continuation_expiry_and_nightly_reset_clear_anchor(
    tmp_path: Path,
) -> None:
    """P2-1 & P2-2: 120s expiry and nightly reset clear continuation anchor/db_id."""
    clock = _FakeClock(start=1000.0)
    wts = [1_700_000_000.0]

    def _dir(kw: dict[str, Any]) -> DirectorResult:
        return DirectorResult([], DirectorDecision(action="ignore"))

    bot, _llm, _adapter, _clk, _wts = await _make_bot(
        tmp_path, _dir, clock=clock, wall_ts=wts
    )
    async with bot:
        assert bot.gate and bot.session_store
        bot.gate.record_group_reply(
            "g1", reply_kind="mentioned", target_user_id="u1", reply_db_id=42
        )
        assert bot.gate.get_last_bot_reply_db_id("g1") == 42

        # Expire > 120s -> get_last_bot_reply_db_id returns None & clears state.
        clock.now += 121.0
        assert bot.gate.get_last_bot_reply_db_id("g1") is None
        assert bot.gate.get_last_replied_users("g1") == ()

        # Nightly context reset clears continuation anchor/users for the group.
        await bot.session_store.get_or_create("group:g2", now=int(wts[0]))
        await bot.session_store.record_turn(
            "group:g2", message_at=int(wts[0]), message_id=99
        )
        bot.gate.record_group_reply(
            "g2", reply_kind="mentioned", target_user_id="u1", reply_db_id=99
        )
        assert bot.gate.get_last_bot_reply_db_id("g2") == 99
        await bot.run_nightly_context_reset_once(force=True, now_ts=int(wts[0]) + 10)
        assert bot.gate.get_last_bot_reply_db_id("g2") is None
        assert bot.gate.get_last_replied_users("g2") == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["mentioned", "continuation"])
async def test_deterministic_stale_gate_exempts_mentioned_and_continuation(
    tmp_path: Path,
    kind: str,
) -> None:
    """P2-4: deterministic stale gate never cancels mentioned or continuation turns."""

    def _dir(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        return DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(last["id"]),
                addressee="to_self",
                reply_brief=ReplyBrief(intent="react", direction="接一句"),
            ),
        )

    bot, llm, adapter, clock, wts = await _make_bot(tmp_path, _dir, replies="收到。")
    async with bot:
        assert bot.gate and bot.message_store and bot.trace_payload_store
        adapter._ms = bot.message_store

        if kind == "continuation":
            bot_id = await bot.message_store.append_message(
                group_id="g1",
                user_id="bot1",
                sender_name="Bot",
                role="assistant",
                content="上一句",
                created_at=int(wts[0]),
            )
            bot.gate.record_group_reply(
                "g1", reply_kind="mentioned", target_user_id="u1", reply_db_id=bot_id
            )
            clock.now += 10.0
            wts[0] += 10.0
            adapter.wall_ts = int(wts[0])

        t_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="再确认一下",
            created_at=int(wts[0]),
            platform_message_id=f"pm_{kind}",
        )

        async def _inject_all(_idx: int, _msgs: Any) -> None:
            assert bot.message_store is not None
            await bot.message_store.append_message(
                group_id="g1",
                user_id="bot1",
                sender_name="Bot",
                role="assistant",
                content="并行回复",
                created_at=int(wts[0]) + 1,
            )
            for i in range(3):
                await bot.message_store.append_message(
                    group_id="g1",
                    user_id=f"u{i + 2}",
                    sender_name=f"U{i + 2}",
                    role="user",
                    content=f"刷屏{i}",
                    created_at=int(wts[0]) + 2 + i,
                )
            await bot.message_store.append_message(
                group_id="g1",
                user_id="u9",
                sender_name="U9",
                role="user",
                content="我来答",
                created_at=int(wts[0]) + 5,
                reply_to_message_id=f"pm_{kind}",
            )

        llm.on_call = _inject_all
        await bot._process_director_batch_body(
            "g1",
            (
                _msg(
                    t_id,
                    "g1",
                    "u1",
                    "再确认一下",
                    mentioned=(kind == "mentioned"),
                    msg_id=f"pm_{kind}",
                ),
            ),
            trace_id=f"tr_exempt_{kind}",
        )
        assert len(adapter.sent) == 1
        saved = await bot.trace_payload_store.get_payload(f"tr_exempt_{kind}")
        assert saved is not None
        assert saved["payload"]["gate"]["reply_kind"] == kind
        assert saved["payload"]["delivery"]["skip_reason"] is None
