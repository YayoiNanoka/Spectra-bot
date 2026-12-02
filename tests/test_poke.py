"""Unit tests for spectra.poke and hallucinated poke stripping."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from spectra.config import AppConfig, PokeConfig
from spectra.db import Database
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, InboundPokeEvent, NapCatAdapter
from spectra.poke import (
    POKE_INBOUND_ACTION_TEXT,
    POKE_REVERSE_ACTION_TEXT,
    PokeManager,
    build_send_poke_tool,
)


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _FakeGate:
    def __init__(self) -> None:
        self.submitted: list[InboundMessage] = []

    async def submit(self, msg: InboundMessage) -> None:
        self.submitted.append(msg)


@pytest.fixture
async def poke_env(
    tmp_path: Path,
) -> tuple[MessageStore, NapCatAdapter, list[tuple[str, dict[str, Any]]]]:
    db = Database(tmp_path / "poke.db")
    await db.connect()
    store = MessageStore(db)
    await store.init()
    adapter = NapCatAdapter(AppConfig(), store)
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        rpc_calls.append((action, params))
        return {"message_id": 100 + len(rpc_calls)}

    adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
    try:
        yield store, adapter, rpc_calls
    finally:
        await db.close()


async def test_poke_reverse_vs_llm_gate_dispatch(
    poke_env: tuple[MessageStore, NapCatAdapter, list[tuple[str, dict[str, Any]]]],
) -> None:
    store, adapter, rpc_calls = poke_env
    adapter._cache_member_name("g1", "u1", "Alice")
    clock = _FakeClock()
    rolls = iter([0.10, 0.50])  # <0.25 -> reversed; >=0.25 -> dispatched_to_gate
    gate = _FakeGate()
    mgr = PokeManager(
        PokeConfig(reverse_poke_probability=0.25, inbound_cooldown_sec=10.0),
        bot_name="Spectra",
        clock_fn=clock,
        rand_fn=lambda: next(rolls),
    )

    ev1 = InboundPokeEvent(
        self_id="999",
        group_id="g1",
        user_id="u1",
        target_id="999",
        timestamp=1700000001,
    )
    res1 = await mgr.handle_inbound_poke(
        ev1,
        adapter=adapter,
        message_store=store,
        gate=gate,  # type: ignore[arg-type]
    )
    assert res1 == "reversed"
    assert len(rpc_calls) == 1
    assert rpc_calls[0][0] == "send_poke"
    assert rpc_calls[0][1]["user_id"] == "u1"
    assert rpc_calls[0][1]["group_id"] == "g1"
    assert gate.submitted == []

    rows = await store.get_group_messages("g1", limit=10)
    assert [(r.role, r.sender_name, r.content) for r in rows] == [
        ("user", "Alice", POKE_INBOUND_ACTION_TEXT),
        ("assistant", "Spectra", POKE_REVERSE_ACTION_TEXT),
    ]

    # Advance past inbound cooldown; next roll >= 0.25 dispatches to gate.
    clock.now += 15.0
    ev2 = InboundPokeEvent(
        self_id="999",
        group_id="g1",
        user_id="u1",
        target_id="999",
        timestamp=1700000020,
    )
    res2 = await mgr.handle_inbound_poke(
        ev2,
        adapter=adapter,
        message_store=store,
        gate=gate,  # type: ignore[arg-type]
    )
    assert res2 == "dispatched_to_gate"
    assert len(rpc_calls) == 1
    assert len(gate.submitted) == 1
    assert gate.submitted[0].is_mentioned_bot is True
    assert gate.submitted[0].sender_name == "Alice"
    assert gate.submitted[0].content == POKE_INBOUND_ACTION_TEXT


async def test_poke_cooldown_and_mutual_loop_guard(
    poke_env: tuple[MessageStore, NapCatAdapter, list[tuple[str, dict[str, Any]]]],
) -> None:
    store, adapter, rpc_calls = poke_env
    clock = _FakeClock(start=200.0)
    gate = _FakeGate()
    mgr = PokeManager(
        PokeConfig(
            reverse_poke_probability=1.0,
            inbound_cooldown_sec=5.0,
            trace_ttl_sec=30.0,
            max_mutual_pokes=2,
        ),
        clock_fn=clock,
        rand_fn=lambda: 0.0,
    )

    ev = InboundPokeEvent(
        self_id="999",
        group_id="g2",
        user_id="bot2",
        target_id="999",
        timestamp=1700000100,
    )
    assert (
        await mgr.handle_inbound_poke(
            ev,
            adapter=adapter,
            message_store=store,
            gate=gate,  # type: ignore[arg-type]
        )
        == "reversed"
    )
    # Within 5s cooldown -> blocked by cooldown.
    clock.now += 2.0
    assert (
        await mgr.handle_inbound_poke(
            ev,
            adapter=adapter,
            message_store=store,
            gate=gate,  # type: ignore[arg-type]
        )
        == "cooldown"
    )
    # After cooldown -> 2nd reverse poke succeeds (reaches max_mutual_pokes=2).
    clock.now += 5.0
    assert (
        await mgr.handle_inbound_poke(
            ev,
            adapter=adapter,
            message_store=store,
            gate=gate,  # type: ignore[arg-type]
        )
        == "reversed"
    )
    # After cooldown again, still inside trace_ttl_sec -> loop_guarded!
    clock.now += 6.0
    assert (
        await mgr.handle_inbound_poke(
            ev,
            adapter=adapter,
            message_store=store,
            gate=gate,  # type: ignore[arg-type]
        )
        == "loop_guarded"
    )
    assert len(rpc_calls) == 2

    # Once trace_ttl_sec expires, pokes are allowed again.
    clock.now += 35.0
    assert (
        await mgr.handle_inbound_poke(
            ev,
            adapter=adapter,
            message_store=store,
            gate=gate,  # type: ignore[arg-type]
        )
        == "reversed"
    )
    assert len(rpc_calls) == 3


async def test_poke_disabled_not_bot_and_ignored(
    poke_env: tuple[MessageStore, NapCatAdapter, list[tuple[str, dict[str, Any]]]],
) -> None:
    store, adapter, _ = poke_env
    gate = _FakeGate()

    disabled = PokeManager(PokeConfig(enabled=False))
    ev_bot = InboundPokeEvent("999", "g1", "u1", "999", 1700000000)
    assert (
        await disabled.handle_inbound_poke(
            ev_bot,
            adapter=adapter,
            message_store=store,
            gate=gate,  # type: ignore[arg-type]
        )
        == "disabled"
    )

    enabled = PokeManager(
        PokeConfig(reverse_poke_probability=0.0, llm_reply_on_poke=False)
    )
    ev_other = InboundPokeEvent("999", "g1", "u1", "u2", 1700000000)
    assert (
        await enabled.handle_inbound_poke(
            ev_other,
            adapter=adapter,
            message_store=store,
            gate=gate,  # type: ignore[arg-type]
        )
        == "not_bot"
    )
    assert (
        await enabled.handle_inbound_poke(
            ev_bot,
            adapter=adapter,
            message_store=store,
            gate=gate,  # type: ignore[arg-type]
        )
        == "ignored"
    )


async def test_send_poke_tool_one_per_turn_and_hallucination_strip(
    poke_env: tuple[MessageStore, NapCatAdapter, list[tuple[str, dict[str, Any]]]],
) -> None:
    store, adapter, rpc_calls = poke_env
    clock = _FakeClock(start=500.0)
    mgr = PokeManager(
        PokeConfig(max_mutual_pokes=1, trace_ttl_sec=30.0),
        clock_fn=clock,
    )
    tool = build_send_poke_tool(
        mgr, adapter=adapter, group_id="g9", user_id="u7", self_id="999"
    )

    out1 = json.loads(await tool.handler())
    assert out1 == {"ok": True, "target_user_id": "u7"}
    assert rpc_calls[-1][0] == "send_poke"
    assert rpc_calls[-1][1]["user_id"] == "u7"

    # Second call in the same turn is rejected by 1/turn cap.
    out2 = json.loads(await tool.handler(user_id="u8"))
    assert out2["ok"] is False

    # Outbound poke was recorded in poke_trace, so immediate inbound poke is guarded.
    ev = InboundPokeEvent("999", "g9", "u7", "999", 1700000500)
    assert (
        await mgr.handle_inbound_poke(
            ev, adapter=adapter, message_store=store, gate=None
        )
        == "loop_guarded"
    )

    # Hallucinated poke / action tags are stripped before sending to QQ.
    await adapter.send_reply(
        "[拍了拍 Alice] 嘿嘿 [动作: 顺手回拍了一下] 你好呀",
        group_id="g9",
        user_id="u7",
        self_id="999",
        segmented=False,
    )
    sent_text = rpc_calls[-1][1]["message"][0]["data"]["text"]
    assert "拍了拍" not in sent_text
    assert "动作:" not in sent_text
    assert "嘿嘿" in sent_text and "你好呀" in sent_text
