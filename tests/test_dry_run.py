"""Unit and integration tests for standalone dry-run silent testing mode."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from tenacity import wait_none

from spectra.bot import SpectraBot
from spectra.config import (
    AppConfig,
    DatabaseConfig,
    GateConfig,
    LLMConfig,
    NapCatConfig,
    SegmentedReplyConfig,
    SessionConfig,
    TraceConfig,
)
from spectra.db import Database
from spectra.director import DirectorClient
from spectra.gate import GateDecision
from spectra.llm import LLMClient
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, NapCatAdapter, OutboundSticker
from spectra.trace import TraceEntry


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
    config: AppConfig,
    action_responses: dict[str, Any] | None = None,
) -> tuple[NapCatAdapter, _ActionRecorder, list[float]]:
    sleeps: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    adapter = NapCatAdapter(
        config=config,
        message_store=store,
        sleep_fn=fake_sleep,
    )
    recorder = _ActionRecorder(action_responses)
    adapter.bot.call_action = recorder  # type: ignore[method-assign]
    return adapter, recorder, sleeps


def test_napcat_config_is_dry_run_and_schema() -> None:
    default_cfg = NapCatConfig()
    assert default_cfg.dry_run is False
    assert default_cfg.dry_run_groups == []
    assert default_cfg.is_dry_run() is False
    assert default_cfg.is_dry_run("10001") is False

    global_cfg = NapCatConfig(dry_run=True)
    assert global_cfg.is_dry_run() is True
    assert global_cfg.is_dry_run(None) is True
    assert global_cfg.is_dry_run("10001") is True
    assert global_cfg.is_dry_run("") is True

    per_group_cfg = NapCatConfig(dry_run=False, dry_run_groups=[" 10001 ", "20002", ""])
    assert per_group_cfg.is_dry_run("10001") is True
    assert per_group_cfg.is_dry_run(" 10001 ") is True
    assert per_group_cfg.is_dry_run("20002") is True
    assert per_group_cfg.is_dry_run("30003") is False
    assert per_group_cfg.is_dry_run(None) is False
    assert per_group_cfg.is_dry_run("") is False

    schema = NapCatConfig.model_json_schema()
    props = schema["properties"]
    assert "dry_run" in props
    assert props["dry_run"]["title"] == "静默测试模式（Dry-Run）"
    assert "dry_run_groups" in props
    assert props["dry_run_groups"]["title"] == "按群开启静默测试列表"


async def test_send_reply_global_dry_run_suppresses_ws_and_persists(
    store: MessageStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = AppConfig(
        napcat=NapCatConfig(
            dry_run=True,
            forward_threshold=50,
            segmented_reply=SegmentedReplyConfig(enable=True),
        )
    )
    adapter, recorder, sleeps = _make_adapter(store, config=cfg)

    with caplog.at_level(logging.INFO, logger="spectra.napcat"):
        # Empty after sanitization still returns None and persists nothing.
        assert (
            await adapter.send_reply(
                "   ",
                group_id="10001",
                user_id="20002",
                self_id="99999",
            )
            is None
        )

        # Normal segmented + sticker reply
        db_id_1 = await adapter.send_reply(
            "第一句。第二句！",
            group_id="10001",
            user_id="20002",
            self_id="99999",
            stickers=[
                OutboundSticker(
                    file_uri="file:///tmp/happy.png",
                    description="开心摇尾巴",
                )
            ],
        )
        # Long reply that would otherwise use forward message
        long_text = "超长测试内容" * 20
        db_id_2 = await adapter.send_reply(
            long_text,
            group_id=None,
            user_id="20002",
            self_id="99999",
        )
        # Sticker-only reply
        db_id_3 = await adapter.send_reply(
            "",
            group_id="10001",
            user_id="20002",
            self_id="99999",
            stickers=[
                OutboundSticker(
                    file_uri="file:///tmp/hug.png",
                    description="摸头抱抱",
                )
            ],
        )

    assert db_id_1 is not None
    assert db_id_2 is not None
    assert db_id_3 is not None
    assert recorder.calls == []
    assert sleeps == []

    assert await store.get_group_messages("10001", limit=10) == []
    group_rows = await store.get_group_messages("10001", limit=10, include_dry_run=True)
    assert len(group_rows) == 2
    assert group_rows[0].role == "assistant"
    assert group_rows[0].is_dry_run is True
    assert group_rows[0].content == "第一句。第二句！"
    assert group_rows[0].platform_message_id is None
    assert group_rows[1].content == ""
    assert group_rows[1].media == [
        {"kind": "sticker", "caption": "摸头抱抱", "category": "sticker"}
    ]
    assert group_rows[1].is_dry_run is True

    assert await store.get_private_messages("20002", limit=10) == []
    dm_rows = await store.get_private_messages("20002", limit=10, include_dry_run=True)
    assert len(dm_rows) == 1
    assert dm_rows[0].is_dry_run is True
    assert dm_rows[0].content == long_text

    dry_logs = [rec.message for rec in caplog.records if "[DRY-RUN]" in rec.message]
    assert len(dry_logs) == 3
    assert "group=10001" in dry_logs[0]
    assert "stickers=1" in dry_logs[0]


async def test_per_group_dry_run_only_suppresses_target_group(
    store: MessageStore,
) -> None:
    cfg = AppConfig(
        napcat=NapCatConfig(
            dry_run=False,
            dry_run_groups=["10001"],
            segmented_reply=SegmentedReplyConfig(enable=False),
        )
    )
    adapter, recorder, _ = _make_adapter(
        store,
        config=cfg,
        action_responses={
            "send_group_msg": {"message_id": 101},
            "send_private_msg": {"message_id": 202},
        },
    )

    assert adapter.is_dry_run("10001") is True
    assert adapter.is_dry_run("20002") is False
    assert adapter.is_dry_run(None) is False

    # Target dry-run group: suppressed WS, persisted to DB
    dry_id = await adapter.send_reply(
        "静默群回复",
        group_id="10001",
        user_id="30001",
        self_id="99999",
    )
    assert dry_id is not None
    assert recorder.calls == []

    # Other group: sends normally
    live_group_id = await adapter.send_reply(
        "正常群回复",
        group_id="20002",
        user_id="30001",
        self_id="99999",
    )
    assert live_group_id is not None
    # DM: sends normally
    live_dm_id = await adapter.send_reply(
        "正常私聊回复",
        group_id=None,
        user_id="30001",
        self_id="99999",
    )
    assert live_dm_id is not None

    assert [action for action, _ in recorder.calls] == [
        "send_group_msg",
        "send_private_msg",
    ]
    assert await store.get_group_messages("10001", limit=5) == []
    dry_rows = await store.get_group_messages("10001", limit=5, include_dry_run=True)
    assert [r.content for r in dry_rows] == ["静默群回复"]
    assert dry_rows[0].is_dry_run is True


async def test_send_sticker_poke_longnick_dry_run(
    store: MessageStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Per-group dry run
    cfg_group = AppConfig(napcat=NapCatConfig(dry_run=False, dry_run_groups=["10001"]))
    adapter_g, rec_g, _ = _make_adapter(
        store,
        config=cfg_group,
        action_responses={
            "send_group_msg": {"message_id": 501},
            "send_poke": {"status": "ok"},
            "set_self_longnick": {"status": "ok"},
        },
    )

    with caplog.at_level(logging.INFO, logger="spectra.napcat"):
        assert (
            await adapter_g.send_sticker(
                "file:///tmp/a.png", group_id="10001", user_id="20002"
            )
            is None
        )
        assert await adapter_g.send_poke(user_id="20002", group_id="10001") is True
        assert rec_g.calls == []

        # Non-dry-run group & global longnick still execute
        assert (
            await adapter_g.send_sticker(
                "file:///tmp/a.png", group_id="99999", user_id="20002"
            )
            == "501"
        )
        assert await adapter_g.send_poke(user_id="20002", group_id="99999") is True
        assert await adapter_g.set_self_longnick("今天心情不错") is True
        assert [action for action, _ in rec_g.calls] == [
            "send_group_msg",
            "send_poke",
            "set_self_longnick",
        ]

    # Global dry-run suppresses set_self_longnick as well
    cfg_global = AppConfig(napcat=NapCatConfig(dry_run=True))
    adapter_all, rec_all, _ = _make_adapter(store, config=cfg_global)
    with caplog.at_level(logging.INFO, logger="spectra.napcat"):
        assert (
            await adapter_all.send_sticker(
                "file:///tmp/b.png", group_id=None, user_id="20002"
            )
            is None
        )
        assert await adapter_all.send_poke(user_id="20002", group_id=None) is True
        assert await adapter_all.set_self_longnick("全局静默签名") is True
    assert rec_all.calls == []
    assert any(
        "[DRY-RUN]" in rec.message and "set_self_longnick" in rec.message
        for rec in caplog.records
    )


def test_trace_entry_dry_run_field() -> None:
    msg = InboundMessage(
        db_id=1,
        message_id="m-1",
        self_id="99999",
        group_id="10001",
        user_id="20002",
        sender_name="Alice",
        content="@Bot hi",
        is_mentioned_bot=True,
        starts_with_at_other=False,
        timestamp=1700000000,
    )
    decision = GateDecision(
        session_key="group:10001",
        group_id="10001",
        user_id="20002",
        self_id="99999",
        reply_to_msg_id="m-1",
        messages=(msg,),
        batch_mentioned=True,
        should_reply=True,
        shadow=False,
        effort="default",
        reason="mentioned",
        jev=None,
        decision_latency_ms=1.5,
    )
    default_entry = TraceEntry.from_decision(decision)
    assert default_entry.dry_run is False
    assert default_entry.to_dict()["dry_run"] is False

    dry_entry = TraceEntry.from_decision(decision, reply_sent=True, dry_run=True)
    assert dry_entry.dry_run is True
    assert dry_entry.to_dict()["dry_run"] is True


async def test_spectra_bot_end_to_end_dry_run_flow(tmp_path: Path) -> None:
    trace_path = tmp_path / "traces.jsonl"
    cfg = AppConfig(
        db=DatabaseConfig(path=tmp_path / "spectra.db"),
        napcat=NapCatConfig(
            dry_run=False,
            dry_run_groups=["10001"],
            segmented_reply=SegmentedReplyConfig(enable=False),
        ),
        gate=GateConfig(
            proactive_mode="off",
            group_debounce_sec=0.0,
            private_debounce_sec=0.0,
        ),
        session=SessionConfig(),
        llm=LLMConfig(
            api_key="sk-test",
            base_url="https://mock.llm/v1",
            model="gpt-4o-mini",
        ),
        trace=TraceConfig(enabled=True, path=trace_path),
    )

    def llm_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-dry-run",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "这是静默测试模式下的正常回复！",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 15,
                    "total_tokens": 65,
                },
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(llm_handler))
    sdk_client = AsyncOpenAI(
        api_key="sk-test",
        base_url=cfg.llm.base_url,
        http_client=http_client,
        max_retries=0,
    )
    llm_client = LLMClient(cfg.llm, openai_client=sdk_client, retry_wait=wait_none())
    director_client = DirectorClient(
        cfg.director,
        llm_config=cfg.llm,
        http_client=http_client,
        retry_wait=wait_none(),
    )

    async def zero_sleep(_: float) -> None:
        return None

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        director_client=director_client,
        sleep_fn=zero_sleep,
    )
    await bot.start()
    try:
        assert bot.adapter is not None
        assert bot.message_store is not None
        assert bot.session_store is not None
        assert bot.trace_logger is not None

        recorder = _ActionRecorder()
        bot.adapter.bot.call_action = recorder  # type: ignore[method-assign]

        trace_done = asyncio.Event()
        real_write = bot.trace_logger.write

        async def _observe_write(entry: TraceEntry) -> None:
            await real_write(entry)
            trace_done.set()

        bot.trace_logger.write = _observe_write  # type: ignore[method-assign]

        event = {
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 20002,
            "message_id": 777,
            "time": 1700000001,
            "sender": {"card": "测试群友", "nickname": "测试群友"},
            "message": [
                {"type": "at", "data": {"qq": "99999"}},
                {"type": "text", "data": {"text": " 你好呀"}},
            ],
        }
        await bot.adapter.handle_event(event)
        async with asyncio.timeout(3.0):
            await trace_done.wait()

        # Zero outbound OneBot send calls were made (read-only member probe allowed)
        assert [c for c in recorder.calls if c[0] != "get_group_member_info"] == []

        # Assistant reply was persisted in MessageStore with is_dry_run=True
        live_rows = await bot.message_store.get_group_messages("10001", limit=10)
        assert [r.role for r in live_rows] == ["user"]
        rows = await bot.message_store.get_group_messages(
            "10001", limit=10, include_dry_run=True
        )
        assert [r.role for r in rows] == ["user", "assistant"]
        assert rows[1].is_dry_run is True
        assert rows[1].content == "这是静默测试模式下的正常回复！"

        # Session turn was advanced normally
        session_state = await bot.session_store.get_or_create("group:10001")
        assert session_state.episode_id >= 1
        assert session_state.last_message_at > 0

        # Trace entry recorded reply_sent=True and dry_run=True
        lines = trace_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        trace_obj = json.loads(lines[0])
        assert trace_obj["reply_sent"] is True
        assert trace_obj["dry_run"] is True
        assert trace_obj["reply_chars"] == len("这是静默测试模式下的正常回复！")
    finally:
        await bot.close()
        await sdk_client.close()
        await http_client.aclose()
