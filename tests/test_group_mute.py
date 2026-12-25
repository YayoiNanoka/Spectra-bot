"""Unit and integration tests for group mute awareness and short-circuiting."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from aiocqhttp import ActionFailed
from helpers_director import FakeDirectorClient
from openai import AsyncOpenAI
from pydantic import ValidationError
from tenacity import wait_none

from spectra.bot import SpectraBot
from spectra.config import (
    AppConfig,
    DatabaseConfig,
    GateConfig,
    JevConfig,
    LLMConfig,
    NapCatConfig,
    PokeConfig,
    SegmentedReplyConfig,
    SessionConfig,
    TraceConfig,
)
from spectra.db import Database
from spectra.gate import EntryGate, GateDecision
from spectra.jev import JevClient
from spectra.llm import LLMClient
from spectra.messages import MessageStore
from spectra.napcat import (
    GroupMutedError,
    InboundMessage,
    NapCatAdapter,
    OutboundSticker,
    _is_mute_action_error,
)


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _ActionRecorder:
    def __init__(self, responses: dict[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._responses = responses or {}

    async def __call__(self, action: str, **params: Any) -> Any:
        self.calls.append((action, params))
        handler = self._responses.get(action)
        if callable(handler):
            return handler(params)
        if isinstance(handler, Exception):
            raise handler
        return handler


@pytest.fixture
async def store() -> MessageStore:
    db = Database(":memory:")
    await db.connect()
    msg_store = MessageStore(db)
    await msg_store.init()
    try:
        yield msg_store
    finally:
        await db.close()


def _make_adapter(
    store: MessageStore,
    *,
    config: AppConfig | None = None,
    wall_clock: _FakeClock | None = None,
    action_responses: dict[str, Any] | None = None,
) -> tuple[NapCatAdapter, _ActionRecorder, _FakeClock]:
    clock = wall_clock or _FakeClock()

    async def fake_sleep(_sec: float) -> None:
        return None

    adapter = NapCatAdapter(
        config=config or AppConfig(),
        message_store=store,
        sleep_fn=fake_sleep,
        wall_clock_fn=clock,
    )
    recorder = _ActionRecorder(action_responses)
    adapter.bot.call_action = recorder  # type: ignore[method-assign]
    return adapter, recorder, clock


def _make_llm_client(
    captured_payloads: list[dict[str, Any]],
    reply_text: str = "好耶，我回来啦！",
) -> tuple[LLMClient, AsyncOpenAI]:
    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-mute-test",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 12,
                    "total_tokens": 62,
                },
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    openai_client = AsyncOpenAI(
        base_url="https://llm.test/v1",
        api_key="test-key",
        http_client=http_client,
        max_retries=0,
    )
    return (
        LLMClient(
            LLMConfig(
                base_url="https://llm.test/v1",
                api_key="test-key",
                model="gpt-4o",
            ),
            openai_client=openai_client,
            retry_wait=wait_none(),
        ),
        openai_client,
    )


def _make_jev_client(calls: list[dict[str, Any]]) -> JevClient:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "results": [
                    {"decision": True, "probability": 0.9},
                    {"decision": "default", "probability": 0.2},
                ]
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return JevClient(
        JevConfig(
            enabled=True,
            base_url="https://jev.test/v1/decisions",
            api_key="jev-key",
            model="typesafe/jev-1.14",
        ),
        http_client=http_client,
    )


def test_napcat_mute_config_defaults_and_validation() -> None:
    cfg = NapCatConfig()
    assert cfg.mute_fallback_cooldown_sec == 600
    assert cfg.unmute_anchor_ttl_sec == 1800

    schema = NapCatConfig.model_json_schema()
    props = schema["properties"]
    assert props["mute_fallback_cooldown_sec"]["title"] == "禁言未知时长兜底冷却（秒）"
    assert props["unmute_anchor_ttl_sec"]["title"] == "解禁状态提示有效时长（秒）"

    with pytest.raises(ValidationError):
        NapCatConfig(mute_fallback_cooldown_sec=10)
    with pytest.raises(ValidationError):
        NapCatConfig(unmute_anchor_ttl_sec=-1)
    assert NapCatConfig(unmute_anchor_ttl_sec=0).unmute_anchor_ttl_sec == 0


def test_is_mute_action_error_detection() -> None:
    assert _is_mute_action_error(
        ActionFailed(
            {
                "retcode": 1200,
                "message": '发送群消息失败: {"result":120,"errMsg":"muted"}',
            }
        )
    )
    assert _is_mute_action_error(
        ActionFailed({"retcode": 1200, "wording": '{"result": 120}'})
    )
    assert _is_mute_action_error(ActionFailed({"retcode": 120}))
    assert _is_mute_action_error(
        ActionFailed({"retcode": 1200, "wording": "当前账号已被禁言"})
    )
    assert not _is_mute_action_error(
        ActionFailed({"retcode": 1200, "message": "network timeout"})
    )
    assert not _is_mute_action_error(RuntimeError("unrelated error"))


async def test_group_ban_self_whole_and_ignore_others(store: MessageStore) -> None:
    adapter, _recorder, clock = _make_adapter(
        store,
        action_responses={
            "get_group_member_info": {"card": "群主大大", "nickname": "Alice"}
        },
    )

    # 1. Other member banned -> ignored
    res_other = await adapter.handle_group_ban_event(
        {
            "post_type": "notice",
            "notice_type": "group_ban",
            "sub_type": "ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 22222,
            "operator_id": 11111,
            "duration": 300,
        }
    )
    assert res_other is None
    assert adapter.is_group_muted("10001") is False

    # 2. Bot self-ban -> muted + operator resolved
    res_self = await adapter.handle_group_ban_event(
        {
            "post_type": "notice",
            "notice_type": "group_ban",
            "sub_type": "ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 99999,
            "operator_id": 11111,
            "duration": 300,
        }
    )
    assert res_self is not None
    assert res_self.kind == "self"
    assert res_self.operator_name == "群主大大"
    assert res_self.duration_sec == 300
    assert res_self.muted_until == pytest.approx(clock.now + 300)
    assert adapter.is_group_muted("10001") is True
    assert "10001" in adapter.get_muted_groups()

    # 3. Bot self-lift -> unmuted + one-shot UnmuteAnchor
    await adapter.handle_group_ban_event(
        {
            "post_type": "notice",
            "notice_type": "group_ban",
            "sub_type": "lift_ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 99999,
            "operator_id": 11111,
            "duration": 0,
        }
    )
    assert adapter.is_group_muted("10001") is False
    anchor = adapter.consume_unmute_anchor("10001")
    assert anchor is not None
    assert anchor.operator_name == "群主大大"
    assert anchor.duration_sec == 300
    assert adapter.consume_unmute_anchor("10001") is None

    # 4. Whole-group ban clears pending anchor, whole-lift produces NO anchor
    await adapter.handle_group_ban_event(
        {
            "sub_type": "ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 99999,
            "operator_id": 11111,
            "duration": 60,
        }
    )
    await adapter.handle_group_ban_event(
        {
            "sub_type": "lift_ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 99999,
            "operator_id": 11111,
        }
    )
    # Pending anchor exists now; whole-group ban should clear it
    whole_state = await adapter.handle_group_ban_event(
        {
            "sub_type": "ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 0,
            "operator_id": 11111,
            "duration": 0,
        }
    )
    assert whole_state is not None
    assert whole_state.kind == "whole"
    assert whole_state.muted_until is None
    assert adapter.is_group_muted("10001") is True

    await adapter.handle_group_ban_event(
        {
            "sub_type": "whole_lift_ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 0,
            "operator_id": 11111,
        }
    )
    assert adapter.is_group_muted("10001") is False
    assert adapter.consume_unmute_anchor("10001") is None


async def test_self_ban_natural_expiry_creates_one_shot_anchor(
    store: MessageStore,
) -> None:
    cfg = AppConfig(napcat=NapCatConfig(unmute_anchor_ttl_sec=120))
    adapter, _recorder, clock = _make_adapter(
        store,
        config=cfg,
        action_responses={"get_group_member_info": {"nickname": "管理员小王"}},
    )
    await adapter.handle_group_ban_event(
        {
            "sub_type": "ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 99999,
            "operator_id": 55555,
            "duration": 60,
        }
    )
    assert adapter.is_group_muted("10001") is True

    clock.advance(60.0)
    assert adapter.is_group_muted("10001") is False
    assert adapter.get_muted_groups() == {}

    # Anchor is valid within TTL
    clock.advance(30.0)
    anchor = adapter.consume_unmute_anchor("10001")
    assert anchor is not None
    assert anchor.operator_name == "管理员小王"
    assert anchor.duration_sec == 60
    assert adapter.consume_unmute_anchor("10001") is None

    # Expired anchor returns None
    await adapter.handle_group_ban_event(
        {
            "sub_type": "ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 99999,
            "operator_id": 55555,
            "duration": 60,
        }
    )
    clock.advance(60.0)
    assert adapter.is_group_muted("10001") is False
    clock.advance(121.0)
    assert adapter.consume_unmute_anchor("10001") is None


async def test_cold_start_send_failure_syncs_api_and_aborts_segments(
    store: MessageStore,
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    cfg = AppConfig(
        napcat=NapCatConfig(
            segmented_reply=SegmentedReplyConfig(enable=True),
            mute_fallback_cooldown_sec=300,
        )
    )
    mute_exc = ActionFailed(
        {
            "retcode": 1200,
            "message": '发送群消息失败: {"result":120,"errMsg":"in shutup"}',
        }
    )

    # Case 1: get_group_member_info returns exact shut_up_timestamp
    adapter, recorder, _ = _make_adapter(
        store,
        config=cfg,
        wall_clock=clock,
        action_responses={
            "send_group_msg": mute_exc,
            "get_group_member_info": {"shut_up_timestamp": int(clock.now + 420)},
        },
    )
    with pytest.raises(GroupMutedError) as exc_info:
        await adapter.send_reply(
            "第一句。第二句！第三句。",
            group_id="10001",
            user_id="20002",
            self_id="99999",
            stickers=[OutboundSticker(file_uri="file:///tmp/a.png", description="hi")],
        )
    assert exc_info.value.group_id == "10001"
    assert exc_info.value.muted_until == pytest.approx(clock.now + 420)
    # Only ONE send_group_msg attempted; remaining bubbles and stickers aborted!
    send_calls = [c for c in recorder.calls if c[0] == "send_group_msg"]
    assert len(send_calls) == 1
    assert adapter.is_group_muted("10001") is True
    # No assistant message persisted on failure
    assert await store.get_group_messages("10001", limit=10) == []

    # Case 2: member not individually muted -> get_group_info reports whole_ban
    adapter2, _rec2, _ = _make_adapter(
        store,
        config=cfg,
        wall_clock=clock,
        action_responses={
            "send_group_msg": mute_exc,
            "get_group_member_info": {"shut_up_timestamp": 0},
            "get_group_info": {"shutup_time_whole": 1},
        },
    )
    with pytest.raises(GroupMutedError) as exc_info2:
        await adapter2.send_reply(
            "你好",
            group_id="10002",
            user_id="20002",
            self_id="99999",
        )
    assert exc_info2.value.muted_until is None
    assert adapter2.get_muted_groups()["10002"].kind == "whole"

    # Case 3: both APIs fail -> fallback cooldown
    adapter3, _rec3, _ = _make_adapter(
        store,
        config=cfg,
        wall_clock=clock,
        action_responses={
            "send_group_msg": mute_exc,
            "get_group_member_info": RuntimeError("api down"),
            "get_group_info": RuntimeError("api down"),
        },
    )
    with pytest.raises(GroupMutedError) as exc_info3:
        await adapter3.send_reply(
            "你好",
            group_id="10003",
            user_id="20002",
            self_id="99999",
        )
    assert exc_info3.value.muted_until == pytest.approx(clock.now + 300)
    assert adapter3.is_group_muted("10003") is True


async def test_entry_gate_short_circuits_muted_group_zero_jev(
    store: MessageStore,
) -> None:
    jev_calls: list[dict[str, Any]] = []
    jev_client = _make_jev_client(jev_calls)
    decisions: list[GateDecision] = []
    triggers: list[GateDecision] = []

    async def on_trigger(dec: GateDecision) -> bool:
        triggers.append(dec)
        return True

    gate = EntryGate(
        AppConfig(
            gate=GateConfig(group_debounce_sec=5.0),
            jev=JevConfig(
                enabled=True,
                base_url="https://jev.test/v1/decisions",
                api_key="jev-key",
            ),
        ),
        store,
        jev_client=jev_client,
        on_trigger=on_trigger,
        on_decision=decisions.append,
        is_group_muted=lambda gid: gid == "10001",
    )
    try:
        msg = InboundMessage(
            db_id=1,
            message_id="m1",
            self_id="99999",
            group_id="10001",
            user_id="20002",
            sender_name="Alice",
            content="@Bot 在吗？",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=1_700_000_000,
        )
        # Director guardrail short-circuits muted group immediately with zero Jev.
        assert (
            gate.check_director_guardrails(
                "10001",
                (msg,),
                batch_mentioned=True,
                target_user_id="20002",
                affinity=None,
            )
            == "filtered_group_muted"
        )
        assert (
            gate.check_director_guardrails(
                "10002",
                (msg,),
                batch_mentioned=True,
                target_user_id="20002",
                affinity=None,
            )
            is None
        )
        # EntryGate.submit ignores group messages (Director-only) with zero Jev/trigger.
        await gate.submit(msg)
        assert decisions == []
        assert jev_calls == []
        assert triggers == []
    finally:
        await gate.close()
        await jev_client.close()


async def test_bot_e2e_mute_silence_custom_error_block_and_unmute_anchor(
    tmp_path: Path,
) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "default.md").write_text(
        "你是一个活泼的群聊伙伴。", encoding="utf-8"
    )
    trace_path = tmp_path / "trace.jsonl"
    clock = _FakeClock(1_700_000_000.0)
    llm_payloads: list[dict[str, Any]] = []
    llm_client, openai_client = _make_llm_client(
        llm_payloads, reply_text="终于能说话啦！"
    )

    async def fast_sleep(_sec: float) -> None:
        return None

    cfg = AppConfig(
        db=DatabaseConfig(path=":memory:"),
        napcat=NapCatConfig(
            bot_name="Spectra",
            segmented_reply=SegmentedReplyConfig(enable=False),
            unmute_anchor_ttl_sec=1800,
        ),
        gate=GateConfig(group_debounce_sec=0.0, max_batch_wait_sec=0.0),
        session=SessionConfig(prompts_dir=str(prompts_dir)),
        trace=TraceConfig(enabled=True, path=str(trace_path)),
        poke=PokeConfig(
            enabled=True,
            reverse_poke_probability=1.0,
            llm_reply_on_poke=False,
            inbound_cooldown_sec=0.0,
        ),
    )
    cfg.sleep.enabled = False
    cfg.director.natural_batch_debounce_sec = 0.0

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        director_client=FakeDirectorClient(),  # type: ignore[arg-type]
        sleep_fn=fast_sleep,
        wall_clock_fn=clock,
        rand_fn=lambda: 0.0,
    )
    async with bot:
        assert bot.adapter is not None
        assert bot.message_store is not None
        assert bot.persona_store is not None

        await bot.persona_store.update_persona(
            "default",
            system_prompt="你是一个活泼的群聊伙伴。",
            custom_error_message="哎呀出错了，请稍后再试~",
        )

        recorder = _ActionRecorder(
            {
                "get_group_member_info": {"card": "群主"},
                "send_group_msg": {"message_id": 777},
                "send_poke": {},
            }
        )
        bot.adapter.bot.call_action = recorder  # type: ignore[method-assign]

        # 1. Self-ban bot for 10 minutes
        await bot.adapter.handle_group_ban_event(
            {
                "sub_type": "ban",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 99999,
                "operator_id": 11111,
                "duration": 600,
            }
        )

        # Inbound @Bot message while muted: persists to MessageStore, zero LLM calls
        await bot.adapter.handle_event(
            {
                "message_type": "group",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 20002,
                "message_id": "m-muted-1",
                "time": int(clock.now),
                "sender": {"nickname": "Bob"},
                "message": [
                    {"type": "at", "data": {"qq": "99999"}},
                    {"type": "text", "data": {"text": " 哈哈哈被禁言了吧"}},
                ],
            }
        )
        await asyncio.sleep(0.05)
        assert len(llm_payloads) == 0
        rows = await bot.message_store.get_group_messages("10001", limit=10)
        assert len(rows) == 1
        assert "被禁言了吧" in rows[0].content

        # Inbound poke while muted: skips send_poke
        await bot.adapter.handle_poke_event(
            {
                "sub_type": "poke",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 20002,
                "target_id": 99999,
                "time": int(clock.now),
            }
        )
        assert [c for c in recorder.calls if c[0] == "send_poke"] == []

        # 2. Lift self-ban -> first LLM turn gets one-shot <system_reminder>
        await bot.adapter.handle_group_ban_event(
            {
                "sub_type": "lift_ban",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 99999,
                "operator_id": 11111,
            }
        )
        clock.advance(5.0)
        await bot.adapter.handle_event(
            {
                "message_type": "group",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 20002,
                "message_id": "m-after-1",
                "time": int(clock.now),
                "sender": {"nickname": "Bob"},
                "message": [
                    {"type": "at", "data": {"qq": "99999"}},
                    {"type": "text", "data": {"text": " 放出来了？"}},
                ],
            }
        )
        await asyncio.sleep(0.05)
        assert len(llm_payloads) == 1
        first_msgs = llm_payloads[0]["messages"]
        assert "【群状态提示】" not in first_msgs[0]["content"]
        assert "【群状态提示】" in first_msgs[-1]["content"]
        assert "群主" in first_msgs[-1]["content"]
        assert "10分钟" in first_msgs[-1]["content"]

        # Second turn: anchor already consumed, NO unmute reminder
        clock.advance(5.0)
        await bot.adapter.handle_event(
            {
                "message_type": "group",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 20002,
                "message_id": "m-after-2",
                "time": int(clock.now),
                "sender": {"nickname": "Bob"},
                "message": [
                    {"type": "at", "data": {"qq": "99999"}},
                    {"type": "text", "data": {"text": " 晚饭吃啥"}},
                ],
            }
        )
        await asyncio.sleep(0.05)
        assert len(llm_payloads) == 2
        assert "【群状态提示】" not in llm_payloads[1]["messages"][-1]["content"]

        # 3. Whole-group ban + lift -> NO unmute reminder
        await bot.adapter.handle_group_ban_event(
            {
                "sub_type": "whole_ban",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 0,
                "operator_id": 11111,
            }
        )
        await bot.adapter.handle_group_ban_event(
            {
                "sub_type": "whole_lift_ban",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 0,
                "operator_id": 11111,
            }
        )
        clock.advance(5.0)
        await bot.adapter.handle_event(
            {
                "message_type": "group",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 20002,
                "message_id": "m-after-whole",
                "time": int(clock.now),
                "sender": {"nickname": "Bob"},
                "message": [
                    {"type": "at", "data": {"qq": "99999"}},
                    {"type": "text", "data": {"text": " 恢复了"}},
                ],
            }
        )
        await asyncio.sleep(0.05)
        assert len(llm_payloads) == 3
        assert "【群状态提示】" not in llm_payloads[2]["messages"][-1]["content"]

        # 4. Cold-start send_group_msg mute failure blocks custom_error_message
        send_count_before = len([c for c in recorder.calls if c[0] == "send_group_msg"])
        recorder._responses["send_group_msg"] = ActionFailed(
            {"retcode": 1200, "message": 'fail {"result":120}'}
        )
        recorder._responses["get_group_member_info"] = {
            "shut_up_timestamp": int(clock.now + 300)
        }
        clock.advance(5.0)
        await bot.adapter.handle_event(
            {
                "message_type": "group",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 20002,
                "message_id": "m-cold-mute",
                "time": int(clock.now),
                "sender": {"nickname": "Bob"},
                "message": [
                    {"type": "at", "data": {"qq": "99999"}},
                    {"type": "text", "data": {"text": " 你还在吗"}},
                ],
            }
        )
        await asyncio.sleep(0.05)
        send_count_after = len([c for c in recorder.calls if c[0] == "send_group_msg"])
        # Only 1 failed send attempt; custom_error_message was NOT sent!
        assert send_count_after == send_count_before + 1
        assert bot.adapter.is_group_muted("10001") is True

        # Trace contains filtered_group_muted and cancelled_group_muted record
        entries = [
            json.loads(line)
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any(e.get("reason") == "filtered_group_muted" for e in entries)
        assert any(
            e.get("skip_reason") == "cancelled_group_muted" and e.get("error") is None
            for e in entries
        )

    await llm_client.close()
    await openai_client.close()


async def test_dry_run_bypasses_group_mute_short_circuit(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "default.md").write_text("你是一个测试助手。", encoding="utf-8")
    clock = _FakeClock(1_700_000_000.0)
    llm_payloads: list[dict[str, Any]] = []
    llm_client, openai_client = _make_llm_client(
        llm_payloads, reply_text="Dry-Run 正常生成"
    )

    async def fast_sleep(_sec: float) -> None:
        return None

    cfg = AppConfig(
        db=DatabaseConfig(path=":memory:"),
        napcat=NapCatConfig(
            bot_name="Spectra",
            dry_run_groups=["10001"],
            segmented_reply=SegmentedReplyConfig(enable=False),
        ),
        gate=GateConfig(group_debounce_sec=0.0, max_batch_wait_sec=0.0),
        session=SessionConfig(prompts_dir=str(prompts_dir)),
        trace=TraceConfig(enabled=False),
    )
    cfg.sleep.enabled = False
    cfg.director.natural_batch_debounce_sec = 0.0

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        director_client=FakeDirectorClient(),  # type: ignore[arg-type]
        sleep_fn=fast_sleep,
        wall_clock_fn=clock,
    )
    async with bot:
        assert bot.adapter is not None
        assert bot.message_store is not None
        recorder = _ActionRecorder()
        bot.adapter.bot.call_action = recorder  # type: ignore[method-assign]

        # Group 10001 is muted, but it is in dry_run_groups -> bypass short-circuit!
        await bot.adapter.handle_group_ban_event(
            {
                "sub_type": "whole_ban",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 0,
                "operator_id": 11111,
            }
        )
        assert bot.adapter.is_group_muted("10001") is True

        await bot.adapter.handle_event(
            {
                "message_type": "group",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 20002,
                "message_id": "m-dry-1",
                "time": int(clock.now),
                "sender": {"nickname": "Tester"},
                "message": [
                    {"type": "at", "data": {"qq": "99999"}},
                    {"type": "text", "data": {"text": " 测试一下"}},
                ],
            }
        )
        await asyncio.sleep(0.05)
        assert len(llm_payloads) == 1
        # Still zero real QQ sends because of dry-run (read-only member probe allowed)
        assert [c for c in recorder.calls if c[0] != "get_group_member_info"] == []
        rows = await bot.message_store.get_group_messages(
            "10001", limit=10, include_dry_run=True
        )
        assert any(
            r.role == "assistant" and r.is_dry_run and r.content == "Dry-Run 正常生成"
            for r in rows
        )

    await llm_client.close()
    await openai_client.close()


async def test_overlapping_whole_ban_and_self_ban_independent(
    store: MessageStore,
) -> None:
    adapter, _recorder, clock = _make_adapter(
        store,
        action_responses={"get_group_member_info": {"card": "群主大大"}},
    )

    # Case A: whole_ban active -> 60s self-ban expires -> STILL muted by whole_ban
    await adapter.handle_group_ban_event(
        {
            "sub_type": "whole_ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 0,
            "operator_id": 11111,
        }
    )
    await adapter.handle_group_ban_event(
        {
            "sub_type": "ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 99999,
            "operator_id": 11111,
            "duration": 60,
        }
    )
    clock.advance(61.0)
    assert adapter.is_group_muted("10001") is True
    assert adapter.get_muted_groups()["10001"].kind == "whole"
    # Anchor must NOT be consumed while whole_ban is still active
    assert adapter.consume_unmute_anchor("10001") is None

    await adapter.handle_group_ban_event(
        {
            "sub_type": "whole_lift_ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 0,
            "operator_id": 11111,
        }
    )
    assert adapter.is_group_muted("10001") is False

    # Case B: 1h self-ban active -> whole_ban on/off -> self-ban & metadata intact
    await adapter.handle_group_ban_event(
        {
            "sub_type": "ban",
            "self_id": 99999,
            "group_id": 10002,
            "user_id": 99999,
            "operator_id": 11111,
            "duration": 3600,
        }
    )
    await adapter.handle_group_ban_event(
        {
            "sub_type": "whole_ban",
            "self_id": 99999,
            "group_id": 10002,
            "user_id": 0,
            "operator_id": 11111,
        }
    )
    await adapter.handle_group_ban_event(
        {
            "sub_type": "whole_lift_ban",
            "self_id": 99999,
            "group_id": 10002,
            "user_id": 0,
            "operator_id": 11111,
        }
    )
    assert adapter.is_group_muted("10002") is True
    active = adapter.get_muted_groups()["10002"]
    assert active.kind == "self"
    assert active.operator_name == "群主大大"
    assert active.duration_sec == 3600

    await adapter.handle_group_ban_event(
        {
            "sub_type": "lift_ban",
            "self_id": 99999,
            "group_id": 10002,
            "user_id": 99999,
            "operator_id": 11111,
        }
    )
    assert adapter.is_group_muted("10002") is False
    anchor = adapter.consume_unmute_anchor("10002")
    assert anchor is not None
    assert anchor.operator_name == "群主大大"
    assert anchor.duration_sec == 3600


async def test_pre_send_mute_guard_preserves_metadata_and_blocks_poke(
    store: MessageStore,
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    cfg = AppConfig(
        napcat=NapCatConfig(segmented_reply=SegmentedReplyConfig(enable=True))
    )
    adapter, recorder, _ = _make_adapter(
        store,
        config=cfg,
        wall_clock=clock,
        action_responses={
            "get_group_member_info": {"card": "严厉群主"},
            "send_group_msg": {"message_id": 888},
            "send_poke": {},
        },
    )

    # 1. Group already muted via group_ban before send_reply & send_poke
    await adapter.handle_group_ban_event(
        {
            "sub_type": "ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 99999,
            "operator_id": 11111,
            "duration": 600,
        }
    )
    calls_before = len(recorder.calls)
    with pytest.raises(GroupMutedError) as exc_info:
        await adapter.send_reply(
            "第一句。第二句！",
            group_id="10001",
            user_id="20002",
            self_id="99999",
        )
    assert exc_info.value.muted_until == pytest.approx(clock.now + 600)
    assert len(recorder.calls) == calls_before
    # Existing operator_name & duration_sec preserved (not clobbered by API sync)
    state = adapter.get_muted_groups()["10001"]
    assert state.operator_name == "严厉群主"
    assert state.duration_sec == 600

    # send_poke returns False without calling OneBot
    assert (
        await adapter.send_poke(user_id="20002", group_id="10001", self_id="99999")
        is False
    )
    assert len(recorder.calls) == calls_before

    # 2. Group muted mid-segmented-reply (between piece 1 and piece 2)
    async def mute_during_sleep(_sec: float) -> None:
        await adapter.handle_group_ban_event(
            {
                "sub_type": "ban",
                "self_id": 99999,
                "group_id": 10002,
                "user_id": 99999,
                "operator_id": 11111,
                "duration": 180,
            }
        )

    adapter._sleep = mute_during_sleep
    with pytest.raises(GroupMutedError):
        await adapter.send_reply(
            "第一句。第二句！",
            group_id="10002",
            user_id="20002",
            self_id="99999",
            stickers=[OutboundSticker(file_uri="file:///tmp/b.png", description="x")],
        )
    # Only piece 1 was sent; piece 2 and sticker were aborted before OneBot call
    g2_sends = [
        c
        for c in recorder.calls
        if c[0] == "send_group_msg" and str(c[1].get("group_id")) == "10002"
    ]
    assert len(g2_sends) == 1
    assert adapter.get_muted_groups()["10002"].operator_name == "严厉群主"
