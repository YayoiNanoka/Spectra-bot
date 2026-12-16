"""Unit and integration tests for spectra.gate."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from spectra.affinity import AffinitySnapshot
from spectra.config import AppConfig
from spectra.db import Database
from spectra.gate import EntryGate, GateDecision
from spectra.jev import JevClient
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage


class FakeClock:
    """Deterministic monotonic clock + async sleep driver for debounce tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now: float = start
        self._waiters: list[tuple[float, asyncio.Future[None]]] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        if delay <= 0.0:
            await asyncio.sleep(0)
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._waiters.append((self.now + delay, fut))
        await fut

    async def advance(self, dt: float) -> None:
        target = self.now + dt
        while True:
            await asyncio.sleep(0)
            ready = [
                (wake, fut)
                for wake, fut in self._waiters
                if wake <= target and not fut.done()
            ]
            if not ready:
                break
            next_wake = min(wake for wake, _ in ready)
            self.now = max(self.now, next_wake)
            still_waiting: list[tuple[float, asyncio.Future[None]]] = []
            for wake, fut in self._waiters:
                if fut.done():
                    continue
                if wake <= self.now:
                    fut.set_result(None)
                else:
                    still_waiting.append((wake, fut))
            self._waiters = still_waiting
            await asyncio.sleep(0)
        self.now = target
        await asyncio.sleep(0)

    async def settle(self, turns: int = 8) -> None:
        for _ in range(turns):
            await asyncio.sleep(0)


class DecisionRecorder:
    """Thread/task-safe decision recorder with deterministic async waiting."""

    def __init__(self) -> None:
        self.items: list[GateDecision] = []
        self._event = asyncio.Event()

    def __call__(self, decision: GateDecision) -> None:
        self.items.append(decision)
        self._event.set()

    async def wait_count(self, count: int) -> GateDecision:
        async with asyncio.timeout(2.0):
            while len(self.items) < count:
                self._event.clear()
                if len(self.items) >= count:
                    break
                await self._event.wait()
            return self.items[count - 1]


@pytest.fixture
async def message_store(tmp_path: Path) -> MessageStore:
    db = Database(tmp_path / "gate.db")
    await db.connect()
    store = MessageStore(db)
    await store.init()
    try:
        yield store
    finally:
        await db.close()


async def _persist_inbound(
    store: MessageStore,
    *,
    group_id: str | None,
    user_id: str,
    sender_name: str,
    content: str,
    message_id: str,
    self_id: str = "999999",
    is_mentioned_bot: bool = False,
    starts_with_at_other: bool = False,
    timestamp: int = 1700000000,
) -> InboundMessage:
    db_id = await store.append_message(
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        role="user",
        content=content,
        created_at=timestamp,
    )
    return InboundMessage(
        db_id=db_id,
        message_id=message_id,
        self_id=self_id,
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        content=content,
        is_mentioned_bot=is_mentioned_bot,
        starts_with_at_other=starts_with_at_other,
        timestamp=timestamp,
    )


def _make_jev_client(
    cfg: AppConfig,
    handler: Any,
) -> tuple[httpx.AsyncClient, JevClient]:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return http, JevClient(cfg.jev, http_client=http)


async def test_private_debounce_and_jev_state_building(
    message_store: MessageStore,
) -> None:
    clock = FakeClock()
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14",
                "usage": {"input_tokens": 99},
                "answers": {
                    "effort": {
                        "probabilities": {"default": 0.2, "high": 0.8},
                    }
                },
            },
        )

    cfg = AppConfig(
        napcat={"bot_name": "Spectra"},
        jev={"api_key": "sk-jev", "model": "jev-1.14"},
        gate={"private_debounce_sec": 1.5, "state_message_limit": 2},
    )
    # Seed 3 prior messages (2 user + 1 assistant); limit=2 should keep last 2 only.
    await message_store.append_message(
        group_id=None,
        user_id="1001",
        sender_name="Alice",
        role="user",
        content="很早以前的消息",
    )
    await message_store.append_message(
        group_id=None,
        user_id="1001",
        sender_name="Alice",
        role="user",
        content="上一句",
    )
    await message_store.append_message(
        group_id=None,
        user_id="1001",
        sender_name="Spectra",
        role="assistant",
        content="我收到了",
    )

    decisions = DecisionRecorder()
    triggered: list[GateDecision] = []
    trigger_done = asyncio.Event()

    async def on_trigger(dec: GateDecision) -> bool:
        triggered.append(dec)
        trigger_done.set()
        return True

    http, jev_client = _make_jev_client(cfg, handler)
    async with (
        http,
        EntryGate(
            cfg,
            message_store,
            jev_client=jev_client,
            on_trigger=on_trigger,
            on_decision=decisions,
            clock_fn=clock,
            sleep_fn=clock.sleep,
        ) as gate,
    ):
        m1 = await _persist_inbound(
            message_store,
            group_id=None,
            user_id="1001",
            sender_name="Alice",
            content="帮我看个报错",
            message_id="pm1",
        )
        await gate.submit(m1)
        await clock.advance(0.8)
        assert not triggered

        m2 = await _persist_inbound(
            message_store,
            group_id=None,
            user_id="1001",
            sender_name="Alice",
            content="TypeError: NoneType is not iterable",
            message_id="pm2",
        )
        await gate.submit(m2)
        await clock.advance(1.4)
        assert not triggered

        await clock.advance(0.1)
        await asyncio.wait_for(trigger_done.wait(), timeout=2.0)
        assert len(triggered) == 1
        assert len(decisions.items) == 1

    dec = triggered[0]
    assert dec.session_key == "private:1001"
    assert dec.group_id is None
    assert dec.user_id == "1001"
    assert dec.reply_to_msg_id == "pm2"
    assert [m.message_id for m in dec.messages] == ["pm1", "pm2"]
    assert dec.should_reply is True
    assert dec.shadow is False
    assert dec.effort == "high"
    assert dec.reason == "private"
    assert dec.jev is not None and dec.jev.degraded is False

    assert len(captured_payloads) == 1
    assert list(captured_payloads[0]["questions"].keys()) == ["effort"]
    state = captured_payloads[0]["state"]
    assert state["bot_name"] == "Spectra"
    assert state["recent_messages"] == [
        "[Alice]: 上一句",
        "[Spectra(你)]: 我收到了",
    ]
    assert state["latest_batch"] == [
        "[Alice]: 帮我看个报错",
        "[Alice]: TypeError: NoneType is not iterable",
    ]


async def test_private_debounce_max_batch_wait_anti_starvation(
    message_store: MessageStore,
) -> None:
    clock = FakeClock()
    cfg = AppConfig(gate={"private_debounce_sec": 2.5, "max_batch_wait_sec": 6.0})
    triggered: list[GateDecision] = []

    async def on_trigger(dec: GateDecision) -> None:
        triggered.append(dec)

    async with EntryGate(
        cfg,
        message_store,
        on_trigger=on_trigger,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as gate:
        for idx in range(5):
            msg = await _persist_inbound(
                message_store,
                group_id=None,
                user_id="u1",
                sender_name="Alice",
                content=f"msg-{idx}",
                message_id=f"dm{idx}",
            )
            await gate.submit(msg)
            if idx < 4:
                await clock.advance(1.5)
                if idx < 3:
                    assert not triggered

        await clock.settle()
        assert len(triggered) == 1
        assert [m.message_id for m in triggered[0].messages] == [
            "dm0",
            "dm1",
            "dm2",
            "dm3",
        ]
        await clock.advance(2.5)
        assert len(triggered) == 2
        assert [m.message_id for m in triggered[1].messages] == ["dm4"]


async def test_busy_private_session_queues_dms(
    message_store: MessageStore,
) -> None:
    clock = FakeClock()
    cfg = AppConfig(gate={"private_debounce_sec": 1.0})
    dm_first_started = asyncio.Event()
    dm_release = asyncio.Event()
    dm_triggers: list[GateDecision] = []

    async def on_dm_trigger(dec: GateDecision) -> None:
        dm_triggers.append(dec)
        if len(dm_triggers) == 1:
            dm_first_started.set()
            await dm_release.wait()

    async with EntryGate(
        cfg,
        message_store,
        on_trigger=on_dm_trigger,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as gate:
        d1 = await _persist_inbound(
            message_store,
            group_id=None,
            user_id="u9",
            sender_name="DM",
            content="first",
            message_id="d1",
        )
        await gate.submit(d1)
        await clock.advance(1.0)
        await dm_first_started.wait()

        d2 = await _persist_inbound(
            message_store,
            group_id=None,
            user_id="u9",
            sender_name="DM",
            content="second",
            message_id="d2",
        )
        d3 = await _persist_inbound(
            message_store,
            group_id=None,
            user_id="u9",
            sender_name="DM",
            content="third",
            message_id="d3",
        )
        await gate.submit(d2)
        await clock.advance(1.0)
        await gate.submit(d3)
        assert len(dm_triggers) == 1

        dm_release.set()
        await clock.settle()
        assert len(dm_triggers) == 1
        await clock.advance(1.0)
        assert len(dm_triggers) == 2
        assert [m.message_id for m in dm_triggers[1].messages] == ["d2", "d3"]


async def test_on_trigger_false_or_exception_does_not_corrupt_lock(
    message_store: MessageStore,
) -> None:
    clock = FakeClock()
    cfg = AppConfig(gate={"private_debounce_sec": 0.0})
    behaviors = iter(["false", "raise", "ok"])
    decisions: list[GateDecision] = []
    calls = 0

    async def on_trigger(_: GateDecision) -> bool:
        nonlocal calls
        calls += 1
        mode = next(behaviors)
        if mode == "false":
            return False
        if mode == "raise":
            raise RuntimeError("boom in trigger")
        return True

    async with EntryGate(
        cfg,
        message_store,
        on_trigger=on_trigger,
        on_decision=decisions.append,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as gate:
        for mid in ("t1", "t2", "t3"):
            m = await _persist_inbound(
                message_store,
                group_id=None,
                user_id="u1",
                sender_name="A",
                content=mid,
                message_id=mid,
            )
            await gate.submit(m)
            await clock.settle()

    assert calls == 3
    assert [d.reason for d in decisions] == ["private", "private", "private"]


async def test_close_cancels_pending_and_inflight_tasks_cleanly(
    message_store: MessageStore,
) -> None:
    clock = FakeClock()
    cfg = AppConfig(gate={"private_debounce_sec": 10.0})
    in_trigger = asyncio.Event()
    cancelled = False

    async def on_trigger(_: GateDecision) -> None:
        nonlocal cancelled
        in_trigger.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled = True
            raise

    gate = EntryGate(
        cfg,
        message_store,
        on_trigger=on_trigger,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    )
    m_pending = await _persist_inbound(
        message_store,
        group_id=None,
        user_id="u1",
        sender_name="A",
        content="pending",
        message_id="p1",
    )
    await gate.submit(m_pending)

    m_running = await _persist_inbound(
        message_store,
        group_id=None,
        user_id="u2",
        sender_name="B",
        content="running",
        message_id="r1",
    )
    await gate.submit(m_running)
    await clock.advance(10.0)
    await in_trigger.wait()

    await gate.close()
    await gate.close()  # idempotent
    assert cancelled is True
    assert not gate._tasks
    assert not gate._sessions

    await gate.submit(m_pending)
    assert not gate._tasks


async def test_submit_ignores_group_messages_with_warning(
    message_store: MessageStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = FakeClock()
    decisions: list[GateDecision] = []
    triggers: list[GateDecision] = []

    async def on_trigger(dec: GateDecision) -> None:
        triggers.append(dec)

    async with EntryGate(
        AppConfig(gate={"private_debounce_sec": 0.0}),
        message_store,
        on_trigger=on_trigger,
        on_decision=decisions.append,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as gate:
        msg = await _persist_inbound(
            message_store,
            group_id="g-legacy",
            user_id="u1",
            sender_name="A",
            content="@Bot hello",
            message_id="gm1",
            is_mentioned_bot=True,
        )
        with caplog.at_level("WARNING", logger="spectra.gate"):
            await gate.submit(msg)
        await clock.settle()
        assert not gate._tasks
        assert not gate._sessions
        assert decisions == []
        assert triggers == []
        assert any("g-legacy" in rec.message for rec in caplog.records)


async def test_check_director_guardrails_and_density_factor(
    message_store: MessageStore,
) -> None:
    clock = FakeClock(start=2000.0)
    muted_groups: set[str] = {"g-muted"}
    rand_vals = iter([0.1, 0.9])
    cfg = AppConfig(
        access={"owner_qq": "99999"},
        affinity={"enabled": True, "estranged_avoid_direct_prob": 0.5},
        gate={
            "proactive_mode": "on",
            "hot_window_sec": 30.0,
            "refusal_cooldown_sec": 300.0,
            "refusal_keywords": ["闭嘴"],
            "density_limit_enabled": True,
            "density_window_sec": 600.0,
            "density_max_replies": 4,
            "density_soft_ratio": 0.5,
            "proactive_max_per_hour": 2,
            "unanswered_backoff_threshold": 0,
            "active_reply": {"whitelist": ["g1", "g-muted"]},
        },
    )

    def _msg(
        mid: str,
        uid: str,
        content: str,
        *,
        mentioned: bool = False,
        sticker: bool = False,
    ) -> InboundMessage:
        return InboundMessage(
            db_id=1,
            message_id=mid,
            self_id="10000",
            group_id="g1",
            user_id=uid,
            sender_name=uid,
            content=content,
            is_mentioned_bot=mentioned,
            starts_with_at_other=False,
            timestamp=int(clock.now),
            is_pure_sticker=sticker,
        )

    est = AffinitySnapshot("u_est", 0, "estranged", "疏离", False)
    owner_est = AffinitySnapshot("99999", 0, "estranged", "疏离", True)
    close = AffinitySnapshot("u_ok", 80, "close", "亲近", False)

    async with EntryGate(
        cfg,
        message_store,
        is_group_muted=lambda gid: gid in muted_groups,
        affinity_resolver=lambda u: {"u_est": est, "99999": owner_est}.get(u, close),
        clock_fn=clock,
        sleep_fn=clock.sleep,
        rand_fn=lambda: next(rand_vals, 0.9),
    ) as gate:
        # 1. Muted group short-circuits even direct mentions.
        assert (
            gate.check_director_guardrails(
                "g-muted",
                (_msg("m0", "u_ok", "@Bot hi", mentioned=True),),
                batch_mentioned=True,
                target_user_id="u_ok",
                affinity=close,
            )
            == "filtered_group_muted"
        )

        # 2. Whitelist blocks non-whitelisted unmentioned group, allows mention.
        assert (
            gate.check_director_guardrails(
                "g-other",
                (_msg("m1", "u_ok", "hello"),),
                batch_mentioned=False,
                target_user_id="u_ok",
                affinity=close,
            )
            == "filtered_whitelist"
        )
        assert (
            gate.check_director_guardrails(
                "g-other",
                (_msg("m2", "u_ok", "@Bot hi", mentioned=True),),
                batch_mentioned=True,
                target_user_id="u_ok",
                affinity=close,
            )
            is None
        )

        # 3. Estranged avoidance (unmentioned blocked; direct mention probabilistic;
        #    locked owner exempt).
        assert (
            gate.check_director_guardrails(
                "g1",
                (_msg("m3", "u_est", "hi"),),
                batch_mentioned=False,
                target_user_id="u_est",
                affinity=est,
            )
            == "filtered_affinity_avoid"
        )
        assert (
            gate.check_director_guardrails(
                "g1",
                (_msg("m4", "u_est", "@Bot", mentioned=True),),
                batch_mentioned=True,
                target_user_id="u_est",
                affinity=est,
            )
            == "filtered_affinity_avoid"
        )
        assert (
            gate.check_director_guardrails(
                "g1",
                (_msg("m5", "u_est", "@Bot", mentioned=True),),
                batch_mentioned=True,
                target_user_id="u_est",
                affinity=est,
            )
            is None
        )
        assert (
            gate.check_director_guardrails(
                "g1",
                (_msg("m6", "99999", "hi"),),
                batch_mentioned=False,
                target_user_id="99999",
                affinity=owner_est,
            )
            is None
        )

        # 4. Refusal cooldown in hot window + negation + direct-mention clear.
        gate.record_group_reply("g1", is_proactive=False, now=clock.now)
        clock.now += 5.0
        assert (
            gate.check_director_guardrails(
                "g1",
                (_msg("m7", "u_ok", "你不要闭嘴"),),
                batch_mentioned=False,
                target_user_id="u_ok",
                affinity=close,
            )
            is None
        )
        assert (
            gate.check_director_guardrails(
                "g1",
                (_msg("m8", "u_ok", "闭嘴吧"),),
                batch_mentioned=False,
                target_user_id="u_ok",
                affinity=close,
            )
            == "filtered_refusal_cooldown"
        )
        clock.now += 10.0
        assert (
            gate.check_director_guardrails(
                "g1",
                (_msg("m9", "u_ok", "普通消息"),),
                batch_mentioned=False,
                target_user_id="u_ok",
                affinity=close,
            )
            == "filtered_refusal_cooldown"
        )
        assert (
            gate.check_director_guardrails(
                "g1",
                (_msg("m10", "u_ok", "@Bot 回来", mentioned=True),),
                batch_mentioned=True,
                target_user_id="u_ok",
                affinity=close,
            )
            is None
        )
        assert (
            gate.check_director_guardrails(
                "g1",
                (_msg("m11", "u_ok", "恢复啦"),),
                batch_mentioned=False,
                target_user_id="u_ok",
                affinity=close,
            )
            is None
        )

        # 5. Density soft decay + hard cap + hourly proactive cap.
        gate.record_group_reply("g1", is_proactive=True, now=clock.now)
        gate.record_group_reply("g1", is_proactive=True, now=clock.now)
        f_mid, cnt_mid = gate.density_factor("g1", clock.now)
        assert cnt_mid == 3 and 0.1 <= f_mid < 1.0
        assert (
            gate.check_director_guardrails(
                "g1",
                (_msg("m12", "u_ok", "hourly cap"),),
                batch_mentioned=False,
                target_user_id="u_ok",
                affinity=close,
            )
            == "filtered_hourly_cap"
        )
        gate.record_group_reply("g1", is_proactive=False, now=clock.now)
        f_cap, cnt_cap = gate.density_factor("g1", clock.now)
        assert cnt_cap == 4 and f_cap == 0.0
        assert (
            gate.check_director_guardrails(
                "g1",
                (_msg("m13", "u_ok", "density cap"),),
                batch_mentioned=False,
                target_user_id="u_ok",
                affinity=close,
            )
            == "filtered_density_cap"
        )

        # 6. Target selection picks latest mentioning sender & avoids estranged/sticker.
        target, _ = await gate._select_target_and_affinity(
            "g1",
            (
                _msg("s1", "u_ok", "@Bot first", mentioned=True),
                _msg("s2", "u_ok", "@Bot second", mentioned=True),
                _msg("s3", "u_est", "[贴纸]", sticker=True),
            ),
            True,
        )
        assert target.message_id == "s2"

    # 7. proactive_mode = off blocks unmentioned, allows direct mention.
    async with EntryGate(
        AppConfig(gate={"proactive_mode": "off"}),
        message_store,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as gate_off:
        assert (
            gate_off.check_director_guardrails(
                "g1",
                (_msg("o1", "u_ok", "hi"),),
                batch_mentioned=False,
                target_user_id="u_ok",
                affinity=None,
            )
            == "filtered_proactive_off"
        )
        assert (
            gate_off.check_director_guardrails(
                "g1",
                (_msg("o2", "u_ok", "@Bot", mentioned=True),),
                batch_mentioned=True,
                target_user_id="u_ok",
                affinity=None,
            )
            is None
        )


async def test_dm_out_of_order_jev_preserves_fifo_order(
    message_store: MessageStore,
) -> None:
    clock = FakeClock()
    first_in_jev = asyncio.Event()
    release_first_jev = asyncio.Event()
    call_num = 0

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            first_in_jev.set()
            await release_first_jev.wait()
        return httpx.Response(
            200,
            json={"answers": {"effort": {"probabilities": {"high": 0.2}}}},
        )

    cfg = AppConfig(
        jev={"api_key": "sk-jev"},
        gate={"private_debounce_sec": 0.5},
    )
    order: list[str] = []
    done = asyncio.Event()

    async def on_trigger(dec: GateDecision) -> bool:
        order.append(dec.reply_to_msg_id)
        if len(order) == 2:
            done.set()
        return True

    http, jev = _make_jev_client(cfg, handler)
    async with (
        http,
        EntryGate(
            cfg,
            message_store,
            jev_client=jev,
            on_trigger=on_trigger,
            clock_fn=clock,
            sleep_fn=clock.sleep,
        ) as gate,
    ):
        dm1 = await _persist_inbound(
            message_store,
            group_id=None,
            user_id="u1",
            sender_name="A",
            content="first",
            message_id="dm1",
        )
        await gate.submit(dm1)
        await clock.advance(0.5)
        await asyncio.wait_for(first_in_jev.wait(), timeout=2.0)

        dm2 = await _persist_inbound(
            message_store,
            group_id=None,
            user_id="u1",
            sender_name="A",
            content="second",
            message_id="dm2",
        )
        await gate.submit(dm2)
        await clock.advance(0.5)
        await clock.settle()
        assert order == []  # dm2 cannot overtake dm1

        release_first_jev.set()
        await asyncio.wait_for(done.wait(), timeout=2.0)
        assert order == ["dm1", "dm2"]


async def test_max_batch_wait_expiring_during_on_trigger_has_zero_busy_spin(
    message_store: MessageStore,
) -> None:
    clock = FakeClock(start=1000.0)
    sleep_delays: list[float] = []

    async def tracked_sleep(delay: float) -> None:
        sleep_delays.append(delay)
        await clock.sleep(delay)

    cfg = AppConfig(
        gate={
            "private_debounce_sec": 1.0,
            "max_batch_wait_sec": 3.0,
        }
    )
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    triggers: list[GateDecision] = []
    second_done = asyncio.Event()

    async def on_trigger(dec: GateDecision) -> None:
        triggers.append(dec)
        if len(triggers) == 1:
            first_started.set()
            await release_first.wait()
        elif len(triggers) == 2:
            second_done.set()

    async with EntryGate(
        cfg,
        message_store,
        on_trigger=on_trigger,
        clock_fn=clock,
        sleep_fn=tracked_sleep,
    ) as gate:
        m1 = await _persist_inbound(
            message_store,
            group_id=None,
            user_id="u1",
            sender_name="A",
            content="first",
            message_id="m1",
        )
        await gate.submit(m1)
        await clock.advance(1.0)
        await first_started.wait()

        # Queue m2 at t=1001.0 (max_deadline=1004.0); m3 arrives at t=1004.5 (> max).
        m2 = await _persist_inbound(
            message_store,
            group_id=None,
            user_id="u1",
            sender_name="A",
            content="second",
            message_id="m2",
        )
        await gate.submit(m2)
        await clock.advance(3.5)  # t=1004.5, past max_deadline=1004.0

        m3 = await _persist_inbound(
            message_store,
            group_id=None,
            user_id="u1",
            sender_name="A",
            content="third",
            message_id="m3",
        )
        await gate.submit(m3)
        await clock.advance(1.0)  # t=1005.5, still busy

        release_first.set()
        await asyncio.wait_for(second_done.wait(), timeout=2.0)

    assert [m.message_id for m in triggers[1].messages] == ["m2", "m3"]
    assert all(d > 0.0 for d in sleep_delays)
    assert len(sleep_delays) == 2  # one for m1 (1.0s), one for m2 (1.0s), zero spin!


async def test_on_decision_exceptions_and_self_close_from_callback(
    message_store: MessageStore,
) -> None:
    clock = FakeClock()
    cfg = AppConfig(gate={"private_debounce_sec": 0.0})

    # 1. Sync & async on_decision exceptions do not break on_trigger or _generating.
    for is_async in (False, True):
        triggers: list[GateDecision] = []

        def sync_bad(_: GateDecision) -> None:
            raise ValueError("sync observer boom")

        async def async_bad(_: GateDecision) -> None:
            raise ValueError("async observer boom")

        async def on_trigger(
            dec: GateDecision,
            sink: list[GateDecision] = triggers,
        ) -> None:
            sink.append(dec)

        async with EntryGate(
            cfg,
            message_store,
            on_trigger=on_trigger,
            on_decision=async_bad if is_async else sync_bad,
            clock_fn=clock,
            sleep_fn=clock.sleep,
        ) as gate:
            for mid in ("e1", "e2"):
                m = await _persist_inbound(
                    message_store,
                    group_id=None,
                    user_id="u1",
                    sender_name="A",
                    content=mid,
                    message_id=mid,
                )
                await gate.submit(m)
                await clock.settle()
        assert [t.reply_to_msg_id for t in triggers] == ["e1", "e2"]

    # 2. Calling gate.close() from inside on_trigger closes owned JevClient cleanly.
    cfg_jev = AppConfig(
        jev={"enabled": False},
        gate={"private_debounce_sec": 0.0},
    )
    gate_ref: list[EntryGate] = []
    closed_ok = asyncio.Event()

    async def on_trigger_close(_: GateDecision) -> None:
        await gate_ref[0].close()
        closed_ok.set()

    gate = EntryGate(
        cfg_jev,
        message_store,
        on_trigger=on_trigger_close,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    )
    gate_ref.append(gate)
    owned_http = gate._jev_client._get_http_client()
    assert owned_http.is_closed is False

    m = await _persist_inbound(
        message_store,
        group_id=None,
        user_id="u2",
        sender_name="B",
        content="trigger close",
        message_id="c1",
    )
    await gate.submit(m)
    await asyncio.wait_for(closed_ok.wait(), timeout=2.0)
    assert owned_http.is_closed is True
