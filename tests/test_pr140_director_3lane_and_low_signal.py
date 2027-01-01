"""Comprehensive tests for PR #140: 3-lane wakeable debounce, cold-lane recall skip,
low-signal immediate zero-LLM skip, unassigned filter, and DES parity.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest

from spectra.bot import SpectraBot
from spectra.config import (
    HOT_RELOAD_DIRECTOR_FIELDS,
    AppConfig,
    config_change_requires_restart,
    save_config,
)
from spectra.db import Database
from spectra.director import DirectorDecision, DirectorResult
from spectra.director_batch import (
    advance_director_deadline,
    classify_director_lane,
    is_low_signal_message,
    message_mentions_bot_name,
)
from spectra.eval_replay import (
    BatchExecutionResult,
    DatasetEvent,
    GroupDESState,
    LatencyModel,
    run_group_des_simulation,
)
from spectra.gate import EntryGate
from spectra.kb import KBRecallResult
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage
from spectra.trace import TRACE_REASON_LABELS


class _ManualClock:
    """Deterministic virtual clock and sleep scheduler for wakeable debounce tests."""

    def __init__(self, start: float = 100.0) -> None:
        self.now: float = start
        self._waiters: list[tuple[float, asyncio.Future[None]]] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0.0:
            await asyncio.sleep(0)
            return
        wake_at = self.now + seconds
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append((wake_at, fut))
        try:
            await fut
        finally:
            self._waiters = [
                (t, f) for (t, f) in self._waiters if f is not fut and not f.done()
            ]

    async def advance(self, seconds: float) -> None:
        target = self.now + seconds
        while True:
            due = [
                (t, f)
                for (t, f) in self._waiters
                if t <= target + 1e-9 and not f.done()
            ]
            if not due:
                break
            due.sort(key=lambda item: item[0])
            wake_at, fut = due[0]
            self.now = max(self.now, wake_at)
            if not fut.done():
                fut.set_result(None)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        self.now = max(self.now, target)
        await asyncio.sleep(0)
        await asyncio.sleep(0)


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._ms: Any = None
        self._ts = 1_700_000_000

    async def send_reply(
        self, text: str, *, group_id: str | None, user_id: str, **kw: Any
    ) -> int:
        self.sent.append({"group_id": group_id, "text": text, **kw})
        self._ts += 1
        if self._ms is not None:
            uid = kw.get("self_id", "bot1") if group_id is not None else user_id
            return await self._ms.append_message(
                group_id=group_id,
                user_id=uid,
                sender_name="小鲸鱼",
                role="assistant",
                content=text,
                created_at=self._ts,
            )
        return len(self.sent)

    async def shutdown(self) -> None:
        return None


class _FakeLLM:
    def __init__(self, reply: str = "收到啦") -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    async def run_tool_loop(self, messages: Any, **kw: Any) -> AgentResult:
        self.calls.append({"messages": list(messages), **kw})
        return AgentResult(
            content=self.reply,
            messages=list(messages),
            steps=1,
            usage=TokenUsage(input_other=10, output=5),
        )

    async def close(self) -> None:
        return None


class _FakeDirector:
    def __init__(self, decide_fn: Any = None) -> None:
        self._decide_fn = decide_fn or (
            lambda kw: DirectorResult([], DirectorDecision("ignore"), model="fake-dir")
        )
        self.calls: list[dict[str, Any]] = []

    async def evaluate(self, **kw: Any) -> DirectorResult:
        self.calls.append(dict(kw))
        return self._decide_fn(kw)

    async def close(self) -> None:
        return None


def _make_msg(
    db_id: int,
    content: str,
    *,
    group_id: str = "g1",
    user_id: str = "u1",
    sender_name: str = "小明",
    mentioned: bool = False,
    starts_with_at_other: bool = False,
    is_pure_sticker: bool = False,
    ts: int = 1_700_000_000,
) -> InboundMessage:
    return InboundMessage(
        db_id=db_id,
        message_id=f"m{db_id}",
        self_id="bot1",
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        content=content,
        is_mentioned_bot=mentioned,
        starts_with_at_other=starts_with_at_other,
        timestamp=ts,
        is_pure_sticker=is_pure_sticker,
    )


def _make_cfg(
    tmp_path: Path,
    *,
    natural_batch_debounce_sec: float = 0.3,
    low_signal_skip_enabled: bool = True,
    memory_enabled: bool = False,
    kb_enabled: bool = False,
    gate_overrides: dict[str, Any] | None = None,
    director_overrides: dict[str, Any] | None = None,
) -> AppConfig:
    gate_cfg: dict[str, Any] = {
        "private_debounce_sec": 0.0,
        "group_debounce_sec": 2.5,
        "max_batch_wait_sec": 6.0,
        "proactive_cooldown_sec": 90.0,
        "density_limit_enabled": False,
        "unanswered_backoff_threshold": 2,
        "unanswered_backoff_minutes": 30,
    }
    if gate_overrides:
        gate_cfg.update(gate_overrides)
    dir_cfg: dict[str, Any] = {
        "natural_batch_debounce_sec": natural_batch_debounce_sec,
        "slow_debounce_sec": 12.0,
        "slow_max_wait_sec": 30.0,
        "cold_debounce_sec": 30.0,
        "cold_max_wait_sec": 90.0,
        "max_batch_messages": 16,
        "post_reply_fast_messages": 6,
        "low_signal_skip_enabled": low_signal_skip_enabled,
        "low_signal_max_chars": 4,
        "recall_top_k": 3 if memory_enabled else 0,
    }
    if director_overrides:
        dir_cfg.update(director_overrides)
    return AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "bot.db")},
            "trace": {
                "enabled": True,
                "path": str(tmp_path / "traces.jsonl"),
                "capture_payloads": True,
            },
            "napcat": {"bot_name": "小鲸鱼", "bot_aliases": ["鲸鱼"]},
            "gate": gate_cfg,
            "director": dir_cfg,
            "jev": {
                "still_fits_enabled": False,
                "low_value_check_enabled": False,
            },
            "embedding": {
                "api_key": "k" if memory_enabled else "",
                "base_url": "https://example.invalid/v1" if memory_enabled else "",
                "model": "text-embedding-3-small",
            },
            "memory": {"enabled": memory_enabled, "profile_synthesis_enabled": False},
            "kb": {"enabled": kb_enabled},
            "stickers": {"enabled": False},
            "sleep": {"enabled": False},
        }
    )


async def _push(
    bot: SpectraBot,
    gid: str,
    uid: str,
    name: str,
    text: str,
    ts: int,
    mid: str,
    *,
    mentioned: bool = False,
    is_pure_sticker: bool = False,
) -> InboundMessage:
    assert bot.message_store is not None
    db_id = await bot.message_store.append_message(
        group_id=gid,
        user_id=uid,
        sender_name=name,
        role="user",
        content=text,
        created_at=ts,
        platform_message_id=mid,
    )
    msg = InboundMessage(
        db_id,
        mid,
        "bot1",
        gid,
        uid,
        name,
        text,
        mentioned,
        False,
        ts,
        is_pure_sticker=is_pure_sticker,
    )
    await bot._handle_inbound_message(msg)
    return msg


def _read_traces(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "traces.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text("utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# 1. Pure advance_director_deadline & 3-lane matrix
# ---------------------------------------------------------------------------


def test_advance_director_deadline_3lane_matrix() -> None:
    fast = (2.5, 6.0)
    slow = (12.0, 30.0)
    cold = (30.0, 90.0)

    # Fast lane: 2.5 / 6.0
    lane, fa, dl, mdl = advance_director_deadline(
        arr_ts=100.0,
        incoming_lane="fast",
        cold_block_end=None,
        pending_count_after_append=1,
        cur_lane=None,
        cur_first_arrival=None,
        cur_deadline=None,
        cur_max_deadline=None,
        cfg_fast=fast,
        cfg_slow=slow,
        cfg_cold=cold,
        max_batch_messages=16,
        debounce_enabled=True,
    )
    assert (lane, fa, dl, mdl) == ("fast", 100.0, 102.5, 106.0)

    # Slow lane: 12.0 / 30.0
    lane, fa, dl, mdl = advance_director_deadline(
        arr_ts=100.0,
        incoming_lane="slow",
        cold_block_end=None,
        pending_count_after_append=1,
        cur_lane=None,
        cur_first_arrival=None,
        cur_deadline=None,
        cur_max_deadline=None,
        cfg_fast=fast,
        cfg_slow=slow,
        cfg_cold=cold,
        max_batch_messages=16,
        debounce_enabled=True,
    )
    assert (lane, fa, dl, mdl) == ("slow", 100.0, 112.0, 130.0)

    # Escalation slow -> fast at t=101 shortens deadline to 103.5 and max to 107.0
    lane, fa, dl, mdl = advance_director_deadline(
        arr_ts=101.0,
        incoming_lane="fast",
        cold_block_end=None,
        pending_count_after_append=2,
        cur_lane=lane,
        cur_first_arrival=fa,
        cur_deadline=dl,
        cur_max_deadline=mdl,
        cfg_fast=fast,
        cfg_slow=slow,
        cfg_cold=cold,
        max_batch_messages=16,
        debounce_enabled=True,
    )
    assert (lane, fa, dl, mdl) == ("fast", 100.0, 103.5, 107.0)

    # Never de-escalates when a slow message follows fast
    lane, fa, dl, mdl = advance_director_deadline(
        arr_ts=102.0,
        incoming_lane="slow",
        cold_block_end=None,
        pending_count_after_append=3,
        cur_lane=lane,
        cur_first_arrival=fa,
        cur_deadline=dl,
        cur_max_deadline=mdl,
        cfg_fast=fast,
        cfg_slow=slow,
        cfg_cold=cold,
        max_batch_messages=16,
        debounce_enabled=True,
    )
    assert (lane, fa, dl, mdl) == ("fast", 100.0, 104.5, 107.0)

    # Cold lane clamps max_deadline to cold_block_end when finite & earlier
    lane, fa, dl, mdl = advance_director_deadline(
        arr_ts=200.0,
        incoming_lane="cold",
        cold_block_end=215.0,
        pending_count_after_append=1,
        cur_lane=None,
        cur_first_arrival=None,
        cur_deadline=None,
        cur_max_deadline=None,
        cfg_fast=fast,
        cfg_slow=slow,
        cfg_cold=cold,
        max_batch_messages=16,
        debounce_enabled=True,
    )
    assert (lane, fa, dl, mdl) == ("cold", 200.0, 215.0, 215.0)

    # Cold lane with inf block_end uses 30/90 window, then escalates cold -> fast
    lane, fa, dl, mdl = advance_director_deadline(
        arr_ts=300.0,
        incoming_lane="cold",
        cold_block_end=float("inf"),
        pending_count_after_append=1,
        cur_lane=None,
        cur_first_arrival=None,
        cur_deadline=None,
        cur_max_deadline=None,
        cfg_fast=fast,
        cfg_slow=slow,
        cfg_cold=cold,
        max_batch_messages=16,
        debounce_enabled=True,
    )
    assert (lane, fa, dl, mdl) == ("cold", 300.0, 330.0, 390.0)
    lane, fa, dl, mdl = advance_director_deadline(
        arr_ts=301.0,
        incoming_lane="fast",
        cold_block_end=None,
        pending_count_after_append=2,
        cur_lane=lane,
        cur_first_arrival=fa,
        cur_deadline=dl,
        cur_max_deadline=mdl,
        cfg_fast=fast,
        cfg_slow=slow,
        cfg_cold=cold,
        max_batch_messages=16,
        debounce_enabled=True,
    )
    assert (lane, fa, dl, mdl) == ("fast", 300.0, 303.5, 307.0)

    # Batch size flush guard: pending_count >= max_batch_messages flushes immediately
    lane, fa, dl, mdl = advance_director_deadline(
        arr_ts=302.0,
        incoming_lane="slow",
        cold_block_end=None,
        pending_count_after_append=16,
        cur_lane="slow",
        cur_first_arrival=300.0,
        cur_deadline=314.0,
        cur_max_deadline=330.0,
        cfg_fast=fast,
        cfg_slow=slow,
        cfg_cold=cold,
        max_batch_messages=16,
        debounce_enabled=True,
    )
    assert dl == 302.0

    # natural_batch_debounce_sec <= 0.0 -> zero wait override
    lane, fa, dl, mdl = advance_director_deadline(
        arr_ts=400.0,
        incoming_lane="cold",
        cold_block_end=500.0,
        pending_count_after_append=1,
        cur_lane=None,
        cur_first_arrival=None,
        cur_deadline=None,
        cur_max_deadline=None,
        cfg_fast=fast,
        cfg_slow=slow,
        cfg_cold=cold,
        max_batch_messages=16,
        debounce_enabled=False,
    )
    assert (dl, mdl) == (400.0, 400.0)


# ---------------------------------------------------------------------------
# 2. Wakeable worker sleep test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wakeable_worker_wakes_immediately_on_mention_escalation(
    tmp_path: Path,
) -> None:
    """Cold message sleeping 30s -> @mention at t+1.0s wakes & dispatches at t+3.5s."""
    mc = _ManualClock(start=500.0)
    cfg = _make_cfg(tmp_path)
    fire_times: list[float] = []

    llm = _FakeLLM("我来啦")
    adapter = _FakeAdapter()
    director = _FakeDirector(
        lambda kw: (
            fire_times.append(mc.now)
            or DirectorResult([], DirectorDecision("ignore"), model="fake-dir")
        )
    )
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=llm,
        director_client=director,
        clock_fn=mc.clock,
        sleep_fn=mc.sleep,
    )
    async with bot:
        adapter._ms = bot.message_store
        assert bot._gate is not None
        # Put g1 in proactive cooldown so msg 1 enters cold lane (30s debounce).
        bot._gate._last_proactive_at["g1"] = 490.0

        await _push(
            bot, "g1", "u1", "小明", "大家今天晚上吃什么呀", 1_700_000_000, "m1"
        )
        # Advance 1.0s -> worker is sleeping on 30s cold deadline (530.0).
        await mc.advance(1.0)
        assert len(adapter.sent) == 0
        assert len(director.calls) == 0

        # @mention at t=501.0 escalates to fast (deadline=503.5) and wakes worker!
        await _push(
            bot,
            "g1",
            "u2",
            "小红",
            "@小鲸鱼 帮我看看这个问题",
            1_700_000_001,
            "m2",
            mentioned=True,
        )
        # At t=503.0 (2.0s after @mention): still waiting for 2.5s fast silence.
        await mc.advance(2.0)
        assert len(adapter.sent) == 0

        # At t=503.5 (2.5s after @mention, NOT 12s or 30s!): dispatched via bypass!
        await mc.advance(0.5)
        await bot.wait_director_idle("g1")
        assert len(adapter.sent) == 1
        assert mc.now == pytest.approx(503.5)


# ---------------------------------------------------------------------------
# 3. Post-reply fast window (6 messages fast + no low-signal skip; 7th slow)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_reply_fast_window_6_messages_then_7th_slow(tmp_path: Path) -> None:
    mc = _ManualClock(start=1000.0)
    cfg = _make_cfg(
        tmp_path,
        gate_overrides={"proactive_cooldown_sec": 0.0},
    )
    dispatch_times: list[tuple[str, float]] = []

    def _decide(kw: dict[str, Any]) -> DirectorResult:
        txt = kw["pending_messages"][-1]["content"]
        dispatch_times.append((txt, mc.now))
        return DirectorResult([], DirectorDecision("ignore"), model="fake-dir")

    director = _FakeDirector(_decide)
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM(),
        director_client=director,
        clock_fn=mc.clock,
        sleep_fn=mc.sleep,
    )
    async with bot:
        adapter._ms = bot.message_store
        assert bot._gate is not None
        # Bot replied at t=1000.0; advance to t=1150.0 (>120s anchor, <=300s window)
        bot._gate.record_group_reply("g1", reply_kind="mentioned", now=1000.0)
        mc.now = 1150.0

        # Messages 1..6: short "6" -> MUST use fast lane (2.5s) AND NOT be skipped!
        for i in range(1, 7):
            t0 = mc.now
            await _push(bot, "g1", f"u{i}", f"友{i}", "6", 1_700_000_000 + i, f"p{i}")
            await mc.advance(2.5)
            await bot.wait_director_idle("g1")
            assert len(director.calls) == i
            assert dispatch_times[-1][1] == pytest.approx(t0 + 2.5)

        # Message 7: post_reply_fast_messages=6 exhausted -> enters slow lane (12s)
        # AND when dispatched at +12s, IS skipped as low-signal!
        t7 = mc.now
        await _push(bot, "g1", "u7", "友7", "6", 1_700_000_010, "p7")
        await mc.advance(3.0)
        assert len(director.calls) == 6
        assert not any(
            t.get("skip_reason") == "skipped_low_signal" for t in _read_traces(tmp_path)
        )
        await mc.advance(9.0)  # total +12.0s from t7
        await bot.wait_director_idle("g1")
        assert mc.now == pytest.approx(t7 + 12.0)
        assert len(director.calls) == 6  # skipped_low_signal -> 0 Director call!
        traces = _read_traces(tmp_path)
        assert traces[-1]["skip_reason"] == "skipped_low_signal"


# ---------------------------------------------------------------------------
# 4. Side-effect-free gate.initiation_block_until
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gate_initiation_block_until_all_conditions_and_side_effect_free(
    tmp_path: Path,
) -> None:
    now_box = [1000.0]
    muted_groups: set[str] = set()
    cfg = AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "gate.db")},
            "gate": {
                "proactive_mode": "on",
                "proactive_cooldown_sec": 90.0,
                "proactive_max_per_hour": 2,
                "density_limit_enabled": True,
                "density_window_sec": 300.0,
                "density_max_replies": 3,
                "unanswered_backoff_threshold": 2,
                "unanswered_backoff_minutes": 10,
            },
        }
    )
    async with Database(tmp_path / "gate.db") as db:
        ms = MessageStore(db)
        await ms.init()
        async with EntryGate(
            cfg,
            ms,
            is_group_muted=lambda g: g in muted_groups,
            clock_fn=lambda: now_box[0],
        ) as gate:
            # No blocks initially; calling on unseen group must NOT mutate dicts!
            assert gate.initiation_block_until("g_unseen", now=1000.0) is None
            assert "g_unseen" not in gate._proactive_timestamps
            assert "g_unseen" not in gate._bot_reply_timestamps

            # 1) Group muted -> inf
            muted_groups.add("g1")
            assert math.isinf(gate.initiation_block_until("g1", now=1000.0) or 0.0)
            muted_groups.discard("g1")

            # 2) proactive_mode == "off" -> inf
            cfg.gate.proactive_mode = "off"
            assert math.isinf(gate.initiation_block_until("g1", now=1000.0) or 0.0)
            cfg.gate.proactive_mode = "on"

            # 3) whitelist miss -> inf
            cfg.gate.active_reply.whitelist = ["g_allowed"]
            assert math.isinf(gate.initiation_block_until("g1", now=1000.0) or 0.0)
            cfg.gate.active_reply.whitelist = []

            # 4) hourly cap == 0 -> inf
            cfg.gate.group_hourly_cap_overrides = {"g1": 0}
            assert math.isinf(gate.initiation_block_until("g1", now=1000.0) or 0.0)
            cfg.gate.group_hourly_cap_overrides = {}

            # 5) Refusal cooldown
            gate._refusal_until["g1"] = 1200.0
            assert gate.initiation_block_until("g1", now=1000.0) == pytest.approx(
                1200.0
            )
            assert gate.initiation_block_until("g1", now=1200.0) is None
            assert "g1" in gate._refusal_until  # NOT popped!
            gate._refusal_until.clear()

            # 6) Density cap (3 replies in 300s; expired ts MUST NOT be popped)
            gate._bot_reply_timestamps["g1"].extend([500.0, 910.0, 950.0, 990.0])
            assert gate.initiation_block_until("g1", now=1000.0) == pytest.approx(
                910.0 + 300.0
            )
            assert list(gate._bot_reply_timestamps["g1"]) == [
                500.0,
                910.0,
                950.0,
                990.0,
            ]
            gate._bot_reply_timestamps["g1"].clear()

            # 7) Live vs dry-run shadow backoff
            gate._backoff_until["g1"] = 1600.0
            gate._dry_run_backoff_until["g1"] = 1800.0
            assert gate.initiation_block_until(
                "g1", now=1000.0, dry_run=False
            ) == pytest.approx(1600.0)
            assert gate.initiation_block_until(
                "g1", now=1000.0, dry_run=True
            ) == pytest.approx(1800.0)
            gate._backoff_until.clear()
            gate._dry_run_backoff_until.clear()

            # 8) Hourly cap (2 proactive in 3600s, plus 1 expired timestamp not mutated)
            gate._proactive_timestamps["g1"].extend([100.0, 3800.0, 3900.0])
            assert gate.initiation_block_until("g1", now=4000.0) == pytest.approx(
                3800.0 + 3600.0
            )
            assert list(gate._proactive_timestamps["g1"]) == [100.0, 3800.0, 3900.0]

            # 9) Proactive cooldown + max(block_ends) across multiple active blocks
            gate._last_proactive_at["g1"] = 3980.0  # cooldown ends at 4070.0
            gate._refusal_until["g1"] = (
                8000.0  # refusal ends later than hourly (7400.0)
            )
            assert gate.initiation_block_until("g1", now=4000.0) == pytest.approx(
                8000.0
            )
            # Clear hourly + refusal -> cooldown 4070.0 remains
            gate._proactive_timestamps["g1"].clear()
            gate._refusal_until.clear()
            assert gate.initiation_block_until("g1", now=4000.0) == pytest.approx(
                4070.0
            )


# ---------------------------------------------------------------------------
# 5. Cold-lane recall skip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cold_lane_skips_embedding_and_kb_recall_but_runs_director_crud(
    tmp_path: Path,
) -> None:
    now_box = [2000.0]
    cfg = _make_cfg(
        tmp_path,
        natural_batch_debounce_sec=0.0,
        memory_enabled=True,
        kb_enabled=True,
    )
    director = _FakeDirector()
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM(),
        director_client=director,
        clock_fn=lambda: now_box[0],
    )

    embed_calls = 0
    kb_calls = 0

    class _FakeKB:
        async def recall(self, *args: Any, **kwargs: Any) -> KBRecallResult:
            nonlocal kb_calls
            kb_calls += 1
            return KBRecallResult()

    async with bot:
        adapter._ms = bot.message_store
        assert bot._memory_store is not None
        assert bot._gate is not None
        assert bot.trace_payload_store is not None
        bot._kb = _FakeKB()  # type: ignore[assignment]

        async def _fake_embed(
            queries: list[str], *, scene: str = "embedding_memory"
        ) -> list[Any]:
            nonlocal embed_calls
            embed_calls += 1
            return [None for _ in queries]

        bot._memory_store.embed_query_texts = _fake_embed  # type: ignore[method-assign]

        # Active proactive cooldown -> cold lane
        bot._gate._last_proactive_at["g1"] = 1990.0
        await _push(
            bot,
            "g1",
            "u1",
            "小明",
            "今晚大家准备去打什么副本呀",
            1_700_000_000,
            "c1",
        )
        await bot.wait_director_idle("g1")

        # Director STILL ran for Topic CRUD, while embedding & KB recall were skipped!
        assert len(director.calls) == 1
        assert embed_calls == 0
        assert kb_calls == 0
        traces = _read_traces(tmp_path)
        saved = await bot.trace_payload_store.get_payload(traces[-1]["trace_id"])
        assert saved is not None
        assert saved["payload"]["director"].get("cold_lane_skip_recall") is True

        # Advance past 90s cooldown -> normal recall runs!
        now_box[0] = 2100.0
        await _push(
            bot,
            "g1",
            "u2",
            "小红",
            "我也想跟着大家一起打副本",
            1_700_000_100,
            "c2",
        )
        await bot.wait_director_idle("g1")
        assert len(director.calls) == 2
        assert embed_calls == 1
        assert kb_calls == 1
        traces = _read_traces(tmp_path)
        saved2 = await bot.trace_payload_store.get_payload(traces[-1]["trace_id"])
        assert saved2 is not None
        assert "cold_lane_skip_recall" not in saved2["payload"]["director"]


# ---------------------------------------------------------------------------
# 6. Low-signal skip & exclusions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_low_signal_skip_and_all_exclusions(tmp_path: Path) -> None:
    # Unit checks on predicate
    assert is_low_signal_message("[表情包: 笑死]") is True
    assert is_low_signal_message("6") is True
    assert is_low_signal_message("确实") is True
    assert is_low_signal_message("👍") is True
    assert is_low_signal_message("??") is True
    assert is_low_signal_message("好耶!!!") is True
    assert is_low_signal_message("[图片: 一只可爱的小猫]") is False
    assert is_low_signal_message("[梗图: 熊猫头]") is False
    assert is_low_signal_message("[视频]") is False
    assert is_low_signal_message("[语音]") is False
    assert is_low_signal_message("[分享卡片: B站]") is False
    assert is_low_signal_message("[合并转发: 聊天记录]") is False
    assert is_low_signal_message("你们今天晚上准备吃啥呀") is False

    now_box = [3000.0]
    cfg = _make_cfg(
        tmp_path,
        natural_batch_debounce_sec=0.0,
        memory_enabled=True,
    )
    director = _FakeDirector()
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM("好嘞"),
        director_client=director,
        clock_fn=lambda: now_box[0],
    )
    embed_calls = 0

    async with bot:
        adapter._ms = bot.message_store
        assert bot._memory_store is not None
        assert bot._gate is not None

        async def _fake_embed(
            queries: list[str], *, scene: str = "embedding_memory"
        ) -> list[Any]:
            nonlocal embed_calls
            embed_calls += 1
            return [None for _ in queries]

        bot._memory_store.embed_query_texts = _fake_embed  # type: ignore[method-assign]

        # Pure sticker, "6", "确实", "👍" -> all skipped with 0 Director & 0 embed calls
        for idx, text in enumerate(("[表情包: 笑死]", "6", "确实", "👍"), 1):
            await _push(
                bot,
                "g1",
                "u1",
                "小明",
                text,
                1_700_000_000 + idx,
                f"ls{idx}",
                is_pure_sticker=(idx == 1),
            )
            await bot.wait_director_idle("g1")

        assert len(director.calls) == 0
        assert embed_calls == 0
        traces = _read_traces(tmp_path)
        assert len(traces) == 4
        assert all(t["skip_reason"] == "skipped_low_signal" for t in traces)

        # Exclusion 1: Refusal keyword "闭嘴" (2 chars!) MUST NOT be skipped
        await _push(bot, "g1", "u1", "小明", "闭嘴", 1_700_000_010, "ex_ref")
        await bot.wait_director_idle("g1")
        assert len(director.calls) == 1

        # Exclusion 2: @bot "6" MUST NOT be skipped (mention bypass -> Speaker)
        await _push(
            bot, "g1", "u1", "小明", "6", 1_700_000_011, "ex_at", mentioned=True
        )
        await bot.wait_director_idle("g1")
        assert len(adapter.sent) == 1

        # Reset post-reply continuation so next checks test their own exclusions cleanly
        bot._gate.clear_group_continuation("g1")
        bot._gate._last_bot_reply_at.pop("g1", None)

        # Exclusion 3: bot name substring "小鲸鱼 6" MUST NOT be skipped
        await _push(bot, "g1", "u1", "小明", "小鲸鱼 6", 1_700_000_012, "ex_name")
        await bot.wait_director_idle("g1")
        assert len(director.calls) == 2

        # Exclusion 4: [图片: ...] and [梗图: ...] MUST NOT be skipped
        await _push(
            bot, "g1", "u1", "小明", "[图片: 猫咪打哈欠]", 1_700_000_013, "ex_img"
        )
        await bot.wait_director_idle("g1")
        assert len(director.calls) == 3

        await _push(bot, "g1", "u1", "小明", "[梗图: 笑死]", 1_700_000_014, "ex_meme")
        await bot.wait_director_idle("g1")
        assert len(director.calls) == 4

        # Exclusion 5: wait_context="resumed" MUST NOT be skipped even if content is "6"
        resumed_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="6",
            created_at=1_700_000_015,
            platform_message_id="ex_resumed",
        )
        await bot.process_director_batch(
            "g1",
            (_make_msg(resumed_id, "6", ts=1_700_000_015),),
            wait_context="resumed",
        )
        assert len(director.calls) == 5

        # Exclusion 6: post-reply hot message "6" MUST NOT be skipped
        bot._gate.record_group_reply("g1", reply_kind="mentioned", now=now_box[0])
        await _push(bot, "g1", "u2", "小红", "6", 1_700_000_016, "ex_hot")
        await bot.wait_director_idle("g1")
        assert len(director.calls) == 6


# ---------------------------------------------------------------------------
# 7. unassigned_messages 3x over-fetch & low-signal filter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unassigned_messages_overfetch_filters_low_signal_stickers(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(
        tmp_path,
        natural_batch_debounce_sec=0.0,
        director_overrides={"unassigned_window_messages": 10},
    )
    director = _FakeDirector()
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM(),
        director_client=director,
    )
    async with bot:
        adapter._ms = bot.message_store
        assert bot.message_store is not None
        gid = "g_unass"
        ts = 1_700_000_000

        # Insert 5 real older unassigned messages before stickers & newer chatter.
        real_ids: list[int] = []
        for i in range(5):
            mid = await bot.message_store.append_message(
                group_id=gid,
                user_id="u1",
                sender_name="小明",
                role="user",
                content=f"这是一条正经的未归属讨论消息第{i}条",
                created_at=ts + i,
            )
            real_ids.append(mid)

        # Insert 15 pure stickers AFTER those 5 real messages.
        for i in range(15):
            await bot.message_store.append_message(
                group_id=gid,
                user_id="u2",
                sender_name="小红",
                role="user",
                content=f"[表情包: 笑死{i}]",
                created_at=ts + 10 + i,
                media=[{"kind": "sticker", "category": "sticker"}],
            )

        # Insert 10 more real messages so the 5 oldest fall outside 20-msg history.
        for i in range(10):
            await bot.message_store.append_message(
                group_id=gid,
                user_id="u3",
                sender_name="小蓝",
                role="user",
                content=f"中间插入的新消息用来挤出历史窗口第{i}条",
                created_at=ts + 30 + i,
            )

        # Now send a triggering real message
        await _push(
            bot,
            gid,
            "u1",
            "小明",
            "我们继续刚才那个正经话题吧",
            ts + 100,
            "trig1",
        )
        await bot.wait_director_idle(gid)
        assert len(director.calls) == 1
        call = director.calls[0]
        # None of the 15 stickers should appear in unassigned_messages.
        unass_contents = [m["content"] for m in call["unassigned_messages"]]
        assert not any("[表情包" in c for c in unass_contents)
        # Dedicated group with 5 real + 15 stickers: all 5 real survive!
        gid2 = "g_unass_2"
        real_ids_2: list[int] = []
        for i in range(5):
            mid = await bot.message_store.append_message(
                group_id=gid2,
                user_id="u1",
                sender_name="小明",
                role="user",
                content=f"正经讨论消息编号{i}号内容",
                created_at=ts + i,
            )
            real_ids_2.append(mid)
        for i in range(15):
            await bot.message_store.append_message(
                group_id=gid2,
                user_id="u2",
                sender_name="小红",
                role="user",
                content=f"[表情包: 刷屏{i}]",
                created_at=ts + 10 + i,
                media=[{"kind": "sticker", "category": "sticker"}],
            )
        await _push(
            bot,
            gid2,
            "u1",
            "小明",
            "现在来触发一次场控看看未归属列表",
            ts + 50,
            "trig2",
        )
        await bot.wait_director_idle(gid2)
        call2 = director.calls[-1]
        assert set(real_ids_2).issubset(set(call2["unassigned_msg_ids"]))
        assert len(call2["unassigned_msg_ids"]) == 5


# ---------------------------------------------------------------------------
# 8. eval_replay DES parity test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_eval_replay_des_3lane_escalation_parity(tmp_path: Path) -> None:
    """DES loop shares advance_director_deadline & shortens cold wait on @mention."""
    events = [
        DatasetEvent(
            orig_msg_id=1,
            group_id="g1",
            user_id="u1",
            sender_name="小明",
            content="大家晚上去不去吃火锅呀",
            created_at=1000,
            platform_message_id="e1",
            reply_to_message_id=None,
            media_json="",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            is_pure_sticker=False,
        ),
        DatasetEvent(
            orig_msg_id=2,
            group_id="g1",
            user_id="u2",
            sender_name="小红",
            content="@小鲸鱼 你觉得呢",
            created_at=1001,
            platform_message_id="e2",
            reply_to_message_id=None,
            media_json="",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            is_pure_sticker=False,
        ),
    ]
    state = GroupDESState(group_id="g1", events=events)
    dispatched: list[tuple[float, tuple[int, ...]]] = []

    async def _ingest(ev: DatasetEvent) -> InboundMessage:
        idx = 1 if ev.platform_message_id == "e1" else 2
        return _make_msg(
            idx,
            ev.content,
            mentioned=ev.is_mentioned_bot,
            ts=ev.created_at,
        )

    async def _exec(
        gid: str,
        batch: tuple[InboundMessage, ...],
        wait_context: str | None,
        exec_ts: float,
    ) -> BatchExecutionResult:
        dispatched.append((exec_ts, tuple(m.db_id for m in batch)))
        return BatchExecutionResult(should_hold=False)

    async with Database(tmp_path / "des.db") as db:
        ms = MessageStore(db)
        await ms.init()
        cfg = _make_cfg(tmp_path)
        async with EntryGate(cfg, ms, clock_fn=lambda: 1000.0) as gate:
            gate._last_proactive_at["g1"] = 990.0  # cold lane for e1!
            count = await run_group_des_simulation(
                state,
                debounce_sec=2.5,
                max_wait_sec=6.0,
                slow_debounce_sec=12.0,
                slow_max_wait_sec=30.0,
                cold_debounce_sec=30.0,
                cold_max_wait_sec=90.0,
                max_batch_messages=16,
                classify_lane_fn=lambda m, ts: classify_director_lane(
                    m,
                    gate=gate,
                    group_id="g1",
                    now=ts,
                    bot_name="小鲸鱼",
                    bot_aliases=("鲸鱼",),
                ),
                on_inbound_fn=gate.note_group_inbound,
                latency_model=LatencyModel(
                    vision_sec=0.0, director_sec=0.0, speaker_sec=0.0
                ),
                ingest_fn=_ingest,
                execute_batch_fn=_exec,
            )

    assert count == 1
    # e1 at 1000 (cold -> 1030), e2 @mention at 1001 -> fast -> 1003.5!
    assert dispatched == [(1003.5, (1, 2))]


# ---------------------------------------------------------------------------
# 9. config.example.json sync, HOT_RELOAD_DIRECTOR_FIELDS, & trace label
# ---------------------------------------------------------------------------


def test_config_example_sync_hot_reload_and_trace_label(tmp_path: Path) -> None:
    expected_fields = {
        "slow_debounce_sec",
        "slow_max_wait_sec",
        "cold_debounce_sec",
        "cold_max_wait_sec",
        "max_batch_messages",
        "post_reply_fast_messages",
        "low_signal_skip_enabled",
        "low_signal_max_chars",
    }
    assert expected_fields <= HOT_RELOAD_DIRECTOR_FIELDS

    before = AppConfig()
    after = AppConfig()
    after.director.slow_debounce_sec = 15.0
    after.director.slow_max_wait_sec = 40.0
    after.director.cold_debounce_sec = 45.0
    after.director.cold_max_wait_sec = 120.0
    after.director.max_batch_messages = 20
    after.director.post_reply_fast_messages = 8
    after.director.low_signal_skip_enabled = False
    after.director.low_signal_max_chars = 6
    assert config_change_requires_restart(before, after) is False

    # config.example.json matches save_config(AppConfig())
    repo_example = Path(__file__).resolve().parent.parent / "config.example.json"
    tmp_example = tmp_path / "config.example.json"
    save_config(AppConfig(), tmp_example)
    assert repo_example.read_text("utf-8") == tmp_example.read_text("utf-8")

    # Trace label registered
    assert TRACE_REASON_LABELS.get("skipped_low_signal") == "低信号直跳"


# ---------------------------------------------------------------------------
# 10. Review regression tests (P1-1, P1-2, P1-3, P2-5)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shadow_backoff_does_not_skip_recall_in_dry_run_or_replay(
    tmp_path: Path,
) -> None:
    """P1-1 Path A: shadow backoff in dry_run / shadow_backoff_only keeps recall."""
    now_box = [2000.0]
    cfg = _make_cfg(
        tmp_path,
        natural_batch_debounce_sec=0.0,
        memory_enabled=True,
        kb_enabled=True,
        gate_overrides={"proactive_cooldown_sec": 0.0},
    )
    cfg.napcat.dry_run = True
    director = _FakeDirector()
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM(),
        director_client=director,
        clock_fn=lambda: now_box[0],
        gate_shadow_backoff_only=True,
    )
    embed_calls = 0
    kb_calls = 0

    class _FakeKB:
        async def recall(self, *args: Any, **kwargs: Any) -> KBRecallResult:
            nonlocal kb_calls
            kb_calls += 1
            return KBRecallResult()

    async with bot:
        adapter._ms = bot.message_store
        assert bot._memory_store is not None
        assert bot._gate is not None
        assert bot.trace_payload_store is not None
        bot._kb = _FakeKB()  # type: ignore[assignment]

        async def _fake_embed(
            queries: list[str], *, scene: str = "embedding_memory"
        ) -> list[Any]:
            nonlocal embed_calls
            embed_calls += 1
            return [None for _ in queries]

        bot._memory_store.embed_query_texts = _fake_embed  # type: ignore[method-assign]

        # Trigger dry-run shadow backoff (30 min into future), no live cooldown.
        bot._gate._dry_run_backoff_until["g1"] = 3800.0
        assert (
            bot._gate.initiation_block_until(
                "g1", now=2000.0, dry_run=True, include_shadow_backoff=True
            )
            == 3800.0
        )
        assert (
            bot._gate.initiation_block_until(
                "g1", now=2000.0, dry_run=True, include_shadow_backoff=False
            )
            is None
        )

        await _push(
            bot,
            "g1",
            "u1",
            "小明",
            "今晚一起去打副本吗大家都在等",
            1_700_000_000,
            "sh1",
        )
        await bot.wait_director_idle("g1")

        assert len(director.calls) == 1
        assert embed_calls == 1
        assert kb_calls == 1
        traces = _read_traces(tmp_path)
        saved = await bot.trace_payload_store.get_payload(traces[-1]["trace_id"])
        assert saved is not None
        assert "cold_lane_skip_recall" not in saved["payload"]["director"]


@pytest.mark.asyncio
async def test_cold_lane_cooldown_expiring_during_director_llm_still_blocks_speaker(
    tmp_path: Path,
) -> None:
    """P1-1 Path B: block active at batch start cannot slip past guardrail after LLM."""
    now_box = [178.0]
    cfg = _make_cfg(
        tmp_path,
        natural_batch_debounce_sec=0.0,
        memory_enabled=True,
        gate_overrides={"proactive_cooldown_sec": 180.0},
    )

    def _decide(kw: dict[str, Any]) -> DirectorResult:
        # Simulate Director LLM taking 3s so cooldown (ending at 180.0) expires!
        now_box[0] = 181.0
        last = kw["pending_messages"][-1]
        return DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(last["id"]),
                addressee="open_to_group",
                reason="try reply",
            ),
            model="fake-dir",
        )

    director = _FakeDirector(_decide)
    llm = _FakeLLM("盲回消息")
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=llm,
        director_client=director,
        clock_fn=lambda: now_box[0],
    )
    embed_calls = 0

    async with bot:
        adapter._ms = bot.message_store
        assert bot._memory_store is not None
        assert bot._gate is not None

        async def _fake_embed(
            queries: list[str], *, scene: str = "embedding_memory"
        ) -> list[Any]:
            nonlocal embed_calls
            embed_calls += 1
            return [None for _ in queries]

        bot._memory_store.embed_query_texts = _fake_embed  # type: ignore[method-assign]
        # Proactive cooldown started at t=0.0 -> active until t=180.0.
        bot._gate._last_proactive_at["g1"] = 0.0

        await _push(
            bot,
            "g1",
            "u1",
            "小明",
            "大家觉得这个方案靠谱吗说说看",
            1_700_000_000,
            "toctou1",
        )
        await bot.wait_director_idle("g1")

        # Recall was skipped at t=178.0, and guardrail MUST still block at t=181.0!
        assert embed_calls == 0
        assert len(director.calls) == 1
        assert len(llm.calls) == 0
        assert len(adapter.sent) == 0
        traces = _read_traces(tmp_path)
        assert traces[-1]["skip_reason"] == "filtered_proactive_cooldown"


@pytest.mark.asyncio
async def test_post_reply_fast_snapshot_survives_concurrent_enqueue_and_recall(
    tmp_path: Path,
) -> None:
    """P1-2: 6th message keeps fast protection despite concurrent 7th enqueue/recall."""
    mc = _ManualClock(start=1000.0)
    cfg = _make_cfg(
        tmp_path,
        natural_batch_debounce_sec=0.3,
        gate_overrides={"proactive_cooldown_sec": 0.0},
    )
    first_call_done = asyncio.Event()

    def _on_dir(kw: dict[str, Any]) -> DirectorResult:
        first_call_done.set()
        return DirectorResult([], DirectorDecision("ignore"), model="fake-dir")

    director = _FakeDirector(_on_dir)
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM(),
        director_client=director,
        clock_fn=mc.clock,
        sleep_fn=mc.sleep,
    )
    async with bot:
        adapter._ms = bot.message_store
        assert bot._gate is not None
        assert bot.message_store is not None

        # Case 1: Concurrent 7th message enqueued while 6th is awaiting vision refresh.
        bot._gate.record_group_reply("g1", reply_kind="mentioned", now=1000.0)
        mc.now = 1150.0  # >120s anchor, <=300s post-reply window
        bot._gate._post_reply_inbound_count["g1"] = 5

        orig_refresh = bot._wait_and_refresh_batch_vision
        injected_7th = False

        async def _refresh_with_concurrent_7th(
            session_key: str, batch: tuple[InboundMessage, ...]
        ) -> tuple[InboundMessage, ...]:
            nonlocal injected_7th
            if not injected_7th and session_key == "group:g1":
                injected_7th = True
                # 7th message arrives while 6th is in-flight, bumping count 6 -> 7!
                await _push(bot, "g1", "u7", "友7", "6", 1_700_000_007, "c7")
            return await orig_refresh(session_key, batch)

        bot._wait_and_refresh_batch_vision = _refresh_with_concurrent_7th  # type: ignore[method-assign]

        await _push(bot, "g1", "u6", "友6", "哈哈", 1_700_000_006, "c6")
        await mc.advance(2.5)
        await asyncio.wait_for(first_call_done.wait(), timeout=2.0)
        # 6th message MUST reach Director (NOT skipped_low_signal)!
        assert len(director.calls) == 1
        assert director.calls[0]["pending_messages"][0]["content"] == "哈哈"
        # Drain 7th (slow lane 12s -> skipped_low_signal)
        await mc.advance(12.0)
        await bot.wait_director_idle("g1")
        assert len(director.calls) == 1
        assert _read_traces(tmp_path)[-1]["skip_reason"] == "skipped_low_signal"

        # Case 2: 6th + 7th batched together, then 7th recalled before processing.
        bot._wait_and_refresh_batch_vision = orig_refresh  # type: ignore[method-assign]
        bot._gate.record_group_reply("g2", reply_kind="mentioned", now=mc.now)
        mc.now += 150.0
        bot._gate._post_reply_inbound_count["g2"] = 5

        await _push(bot, "g2", "u6", "友6", "哈哈", 1_700_000_016, "r6")
        await mc.advance(1.0)
        m7 = await _push(bot, "g2", "u7", "友7", "6", 1_700_000_017, "r7")
        # Recall m7 before dispatch!
        await bot.message_store.mark_message_recalled(
            group_id="g2", platform_message_id="r7"
        )
        assert m7.db_id > 0
        await mc.advance(2.5)
        await bot.wait_director_idle("g2")
        # Remaining m6 MUST reach Director (NOT skipped_low_signal)!
        assert len(director.calls) == 2
        assert director.calls[1]["pending_messages"][0]["content"] == "哈哈"


def test_low_signal_protects_markdown_cards_and_short_urls() -> None:
    """PR #140/#148: Markdown cards & captioned URLs pass; bare URLs are low-signal."""
    assert is_low_signal_message("[卡片消息]") is False
    assert is_low_signal_message("[卡片消息: 每日简报]") is False
    assert is_low_signal_message("[卡片图片]") is False
    assert is_low_signal_message("[卡片消息]\n好", max_chars=10) is False
    assert is_low_signal_message("https://t.co/ab", max_chars=12) is True
    assert is_low_signal_message("http://x.cn", max_chars=8) is True
    assert is_low_signal_message("www.x.cn", max_chars=8) is True
    assert is_low_signal_message("看这个 https://t.co/ab", max_chars=12) is False
    assert is_low_signal_message("【杀戮尖塔2 MOD】新版本 https://b23.tv/abc") is False


def test_message_mentions_bot_name_strips_reply_at_other_and_word_boundaries() -> None:
    """P2-5: No false hits on reply quotes, @other(qq), or Latin substrings."""
    assert (
        message_mentions_bot_name(
            "[回复 小明: 问了小鲸鱼] 哈哈",
            bot_name="小鲸鱼",
            bot_aliases=("鲸鱼",),
        )
        is False
    )
    assert (
        message_mentions_bot_name(
            "哈哈 @小鲸鱼二号(99999)",
            bot_name="小鲸鱼",
            bot_aliases=("鲸鱼",),
        )
        is False
    )
    assert (
        message_mentions_bot_name(
            "小@小明(12345)鲸鱼",
            bot_name="小鲸鱼",
            bot_aliases=(),
        )
        is False
    )
    assert (
        message_mentions_bot_name("both", bot_name="Bot", bot_aliases=("ai",)) is False
    )
    assert (
        message_mentions_bot_name("robot", bot_name="Bot", bot_aliases=("ai",)) is False
    )
    assert (
        message_mentions_bot_name("main", bot_name="Bot", bot_aliases=("ai",)) is False
    )
    # True positives remain intact
    assert (
        message_mentions_bot_name("小鲸鱼 6", bot_name="小鲸鱼", bot_aliases=("鲸鱼",))
        is True
    )
    assert (
        message_mentions_bot_name("hey bot!", bot_name="Bot", bot_aliases=("ai",))
        is True
    )
    assert (
        message_mentions_bot_name("问下ai吧", bot_name="Bot", bot_aliases=("ai",))
        is True
    )


@pytest.mark.asyncio
async def test_pre_reply_enqueued_batch_still_runs_recall_when_continuation_opens(
    tmp_path: Path,
) -> None:
    """Round 2 P1: m1 enqueued before proactive reply finishes must keep recall."""
    now_box = [55.0]
    cfg = _make_cfg(
        tmp_path,
        natural_batch_debounce_sec=0.0,
        memory_enabled=True,
        kb_enabled=True,
        gate_overrides={"proactive_cooldown_sec": 90.0},
    )
    director = _FakeDirector()
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=_FakeLLM(),
        director_client=director,
        clock_fn=lambda: now_box[0],
    )
    embed_calls = 0
    kb_calls = 0

    class _FakeKB:
        async def recall(self, *args: Any, **kwargs: Any) -> KBRecallResult:
            nonlocal kb_calls
            kb_calls += 1
            return KBRecallResult()

    async with bot:
        adapter._ms = bot.message_store
        assert bot._memory_store is not None
        assert bot._gate is not None
        assert bot.message_store is not None
        assert bot.trace_payload_store is not None
        bot._kb = _FakeKB()  # type: ignore[assignment]

        async def _fake_embed(
            queries: list[str], *, scene: str = "embedding_memory"
        ) -> list[Any]:
            nonlocal embed_calls
            embed_calls += 1
            return [None for _ in queries]

        bot._memory_store.embed_query_texts = _fake_embed  # type: ignore[method-assign]

        # Simulate: m1 arrived at t=50 (enqueued_fast_cont=False), then at t=52
        # bot finished a proactive reply (activating both proactive_cooldown AND
        # the 60s bystander continuation anchor). At t=55, [m1] dispatches!
        bot._gate.record_group_reply("g1", reply_kind="initiation", now=52.0)
        db_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="大家刚才聊的那个游戏叫啥来着",
            created_at=1_700_000_050,
            platform_message_id="pre1",
        )
        m1 = _make_msg(db_id, "大家刚才聊的那个游戏叫啥来着", ts=1_700_000_050)
        await bot.process_director_batch(
            "g1",
            (m1,),
            enqueued_fast_cont=False,
        )

        # Because 55 - 52 = 3s <= 60s continuation window, recall MUST NOT be skipped!
        assert len(director.calls) == 1
        assert embed_calls == 1
        assert kb_calls == 1
        traces = _read_traces(tmp_path)
        saved = await bot.trace_payload_store.get_payload(traces[-1]["trace_id"])
        assert saved is not None
        assert "cold_lane_skip_recall" not in saved["payload"]["director"]
