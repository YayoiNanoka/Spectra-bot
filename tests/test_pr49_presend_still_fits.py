"""Regression tests for PR #49: pre-send stale-reply ``still_fits`` check."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI
from tenacity import wait_none

from spectra.bot import SpectraBot
from spectra.config import (
    DEFAULT_JEV_STILL_FITS_FALSE,
    DEFAULT_JEV_STILL_FITS_INSTRUCTIONS,
    DEFAULT_JEV_STILL_FITS_TRUE,
    AppConfig,
    DatabaseConfig,
    GateConfig,
    JevConfig,
    LLMConfig,
    NapCatConfig,
    PokeConfig,
    SegmentedReplyConfig,
    StickerConfig,
    TraceConfig,
    config_change_requires_restart,
)
from spectra.gate import GateDecision
from spectra.jev import JevClient, StillFitsResult
from spectra.llm import LLMClient
from spectra.napcat import InboundMessage


def _chat_completion_json(
    *,
    content: str | None,
    tool_calls: list[dict[str, Any]] | None = None,
    model: str = "gpt-4o",
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-pr49",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 80,
            "completion_tokens": 20,
            "total_tokens": 100,
        },
    }


def _make_llm_client(
    cfg: LLMConfig,
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[LLMClient, httpx.AsyncClient, AsyncOpenAI]:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sdk_client = AsyncOpenAI(
        api_key=cfg.api_key or "sk-test",
        base_url=cfg.base_url,
        http_client=http_client,
        max_retries=0,
    )
    return (
        LLMClient(cfg, openai_client=sdk_client, retry_wait=wait_none()),
        http_client,
        sdk_client,
    )


def _make_jev_client(
    cfg: JevConfig,
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[JevClient, httpx.AsyncClient]:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return JevClient(cfg, http_client=http_client), http_client


def _make_config(
    tmp_path: Path,
    *,
    still_fits_enabled: bool = True,
    still_fits_skip_direct: bool = True,
    still_fits_min_new_messages: int = 1,
    still_fits_threshold: float = 0.50,
    low_value_check_enabled: bool = False,
    dry_run: bool = False,
    stickers_enabled: bool = False,
    poke_enabled: bool = False,
) -> AppConfig:
    return AppConfig(
        db=DatabaseConfig(path=tmp_path / "bot.db"),
        napcat=NapCatConfig(
            bot_name="Spectra",
            dry_run=dry_run,
            segmented_reply=SegmentedReplyConfig(enable=False),
        ),
        llm=LLMConfig(
            base_url="https://api.example.com/v1",
            api_key="sk-llm-test",
            model="gpt-4o",
        ),
        jev=JevConfig(
            enabled=True,
            base_url="https://jev.example.com/v1/decisions",
            api_key="sk-jev-test",
            model="typesafe/jev-1.14",
            protocol="system_one",
            still_fits_enabled=still_fits_enabled,
            still_fits_skip_direct=still_fits_skip_direct,
            still_fits_min_new_messages=still_fits_min_new_messages,
            still_fits_threshold=still_fits_threshold,
            low_value_check_enabled=low_value_check_enabled,
        ),
        gate=GateConfig(
            proactive_mode="on",
            group_debounce_sec=0.0,
            private_debounce_sec=0.0,
        ),
        stickers=StickerConfig(
            enabled=stickers_enabled,
            storage_dir=tmp_path / "stickers",
        ),
        poke=PokeConfig(
            enabled=poke_enabled,
            enable_send_poke_tool=poke_enabled,
        ),
        trace=TraceConfig(
            enabled=True,
            path=tmp_path / "trace.jsonl",
            capture_payloads=True,
        ),
    )


def _read_traces(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# 1. Config & hot-reload tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_still_fits_config_defaults_and_hot_reload(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    assert cfg.jev.still_fits_enabled is True
    assert cfg.jev.still_fits_skip_direct is True
    assert cfg.jev.still_fits_min_new_messages == 1
    assert cfg.jev.still_fits_threshold == pytest.approx(0.50)
    assert cfg.jev.still_fits_instructions == DEFAULT_JEV_STILL_FITS_INSTRUCTIONS
    assert cfg.jev.still_fits_true == DEFAULT_JEV_STILL_FITS_TRUE
    assert cfg.jev.still_fits_false == DEFAULT_JEV_STILL_FITS_FALSE

    updated = cfg.model_copy(deep=True)
    updated.jev.still_fits_enabled = False
    updated.jev.still_fits_skip_direct = False
    updated.jev.still_fits_min_new_messages = 3
    updated.jev.still_fits_threshold = 0.72
    updated.jev.still_fits_instructions = "自定义复核指令"
    updated.jev.still_fits_true = "自定义正向"
    updated.jev.still_fits_false = "自定义负向"

    assert config_change_requires_restart(cfg, updated) is False

    bot = SpectraBot(cfg)
    await bot.apply_hot_config(updated)
    assert cfg.jev.still_fits_enabled is False
    assert cfg.jev.still_fits_skip_direct is False
    assert cfg.jev.still_fits_min_new_messages == 3
    assert cfg.jev.still_fits_threshold == pytest.approx(0.72)
    assert cfg.jev.still_fits_instructions == "自定义复核指令"
    assert cfg.jev.still_fits_true == "自定义正向"
    assert cfg.jev.still_fits_false == "自定义负向"


# ---------------------------------------------------------------------------
# 2. JevClient.evaluate_still_fits unit tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_jev_evaluate_still_fits_pass_and_stale() -> None:
    captured_payloads: list[dict[str, Any]] = []
    probs = [0.85, 0.25]

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        prob = probs.pop(0)
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {"still_fits": {"noul": prob}},
                "usage": {"input_tokens": 42},
            },
        )

    cfg = JevConfig(
        enabled=True,
        base_url="https://jev.example.com/v1/decisions",
        api_key="sk-jev-test",
        model="typesafe/jev-1.14",
        protocol="system_one",
        still_fits_threshold=0.50,
    )
    client, http_client = _make_jev_client(cfg, handler)
    try:
        res_pass = await client.evaluate_still_fits(
            bot_name="Spectra",
            original_batch=["[Alice]: 今天吃啥"],
            draft_reply="感觉拉面不错",
            new_messages=["[Bob]: 我也在想要不要吃面"],
            recent_messages=["[Carol]: 饿了"],
        )
        assert isinstance(res_pass, StillFitsResult)
        assert res_pass.still_fits is True
        assert res_pass.probability == pytest.approx(0.85)
        assert res_pass.degraded is False
        assert res_pass.error is None
        assert res_pass.input_payload is not None
        assert res_pass.raw_response is not None

        res_stale = await client.evaluate_still_fits(
            bot_name="Spectra",
            original_batch=["[Alice]: 今天吃啥"],
            draft_reply="感觉拉面不错",
            new_messages=["[Bob]: 对了明天服务器要维护"],
        )
        assert res_stale.still_fits is False
        assert res_stale.probability == pytest.approx(0.25)
        assert res_stale.degraded is False
        assert res_stale.error is None

        assert "still_fits" in captured_payloads[0]["questions"]
        assert captured_payloads[0]["state"]["draft_reply"] == "感觉拉面不错"
        assert captured_payloads[0]["state"]["new_messages"] == [
            "[Bob]: 我也在想要不要吃面"
        ]
        assert captured_payloads[0]["state"]["recent_messages"] == ["[Carol]: 饿了"]
    finally:
        await client.close()
        await http_client.aclose()


@pytest.mark.asyncio
async def test_jev_evaluate_still_fits_openai_decision_and_fail_open() -> None:
    def openai_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "jev-oai",
                "answers": [
                    {
                        "name": "still_fits",
                        "type": "predicate",
                        "probability": 0.18,
                    }
                ],
                "usage": {"prompt_tokens": 30},
            },
        )

    cfg_oai = JevConfig(
        enabled=True,
        base_url="https://openrouter.ai/api/alpha/decisions",
        api_key="sk-jev-test",
        model="typesafe/jev-1.14",
        protocol="openai_decision",
    )
    client_oai, http_oai = _make_jev_client(cfg_oai, openai_handler)
    try:
        res = await client_oai.evaluate_still_fits(
            bot_name="Spectra",
            original_batch=["[A]: hi"],
            draft_reply="hello",
            new_messages=["[B]: 换个话题"],
            threshold=0.50,
        )
        assert res.still_fits is False
        assert res.probability == pytest.approx(0.18)
        assert res.degraded is False

        with pytest.raises(ValueError, match="threshold"):
            await client_oai.evaluate_still_fits(
                bot_name="Spectra",
                original_batch=["[A]: hi"],
                draft_reply="hello",
                new_messages=["[B]: 换个话题"],
                threshold=1.5,
            )
    finally:
        await client_oai.close()
        await http_oai.aclose()

    def failing_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    cfg_fail = JevConfig(
        enabled=True,
        base_url="https://jev.example.com/v1/decisions",
        api_key="sk-jev-test",
        model="typesafe/jev-1.14",
        protocol="system_one",
    )
    client_fail, http_fail = _make_jev_client(cfg_fail, failing_handler)
    try:
        res_fail = await client_fail.evaluate_still_fits(
            bot_name="Spectra",
            original_batch=["[A]: hi"],
            draft_reply="hello",
            new_messages=["[B]: 换个话题"],
        )
        assert res_fail.still_fits is True
        assert res_fail.degraded is True
        assert res_fail.probability is None
        assert res_fail.error is not None
    finally:
        await client_fail.close()
        await http_fail.aclose()


# ---------------------------------------------------------------------------
# 3. Bot pipeline integration tests
# ---------------------------------------------------------------------------


async def _seed_trigger_decision(
    bot: SpectraBot,
    *,
    group_id: str | None,
    user_id: str = "10001",
    sender_name: str = "Alice",
    content: str = "今天天气真不错",
    batch_mentioned: bool = False,
    reason: str = "jev_proactive",
) -> GateDecision:
    assert bot.message_store is not None
    ts = int(time.time())
    db_id = await bot.message_store.append_message(
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        role="user",
        content=content,
        created_at=ts,
    )
    msg = InboundMessage(
        db_id=db_id,
        message_id=f"m-{db_id}",
        self_id="99999",
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        content=content,
        is_mentioned_bot=batch_mentioned,
        starts_with_at_other=False,
        timestamp=ts,
    )
    session_key = f"group:{group_id}" if group_id is not None else f"private:{user_id}"
    return GateDecision(
        session_key=session_key,
        group_id=group_id,
        user_id=user_id,
        self_id="99999",
        reply_to_msg_id=msg.message_id,
        messages=(msg,),
        batch_mentioned=batch_mentioned,
        should_reply=True,
        shadow=False,
        effort="default",
        reason=reason,
    )


@pytest.mark.asyncio
async def test_no_new_messages_skips_still_fits_zero_overhead(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    llm, llm_http, llm_sdk = _make_llm_client(
        cfg.llm,
        lambda _req: httpx.Response(
            200, json=_chat_completion_json(content="确实很舒服")
        ),
    )
    jev_calls: list[dict[str, Any]] = []
    jev, jev_http = _make_jev_client(
        cfg.jev,
        lambda req: (
            jev_calls.append(json.loads(req.content.decode("utf-8")))
            or httpx.Response(
                200,
                json={"answers": {"still_fits": {"noul": 0.1}}},
            )
        ),
    )

    bot = SpectraBot(cfg, llm_client=llm, jev_client=jev)
    await bot.start()
    try:
        assert bot.adapter is not None
        send_mock = AsyncMock(return_value=100)
        bot.adapter.send_reply = send_mock  # type: ignore[method-assign]

        decision = await _seed_trigger_decision(bot, group_id="20001")
        sent = await bot._handle_trigger_locked(decision)

        assert sent is True
        assert jev_calls == []
        send_mock.assert_awaited_once()

        traces = _read_traces(cfg.trace.path)
        assert len(traces) == 1
        assert traces[0]["reply_sent"] is True
        assert "skip_reason" not in traces[0]
        assert bot.trace_payload_store is not None
        detail = await bot.trace_payload_store.get_payload(traces[0]["trace_id"])
        assert detail is not None
        assert detail["payload"]["delivery"]["stale_check"] is None
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


@pytest.mark.asyncio
async def test_private_chat_and_direct_mention_skip_still_fits(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, still_fits_skip_direct=True)
    jev_calls = 0

    def jev_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal jev_calls
        jev_calls += 1
        return httpx.Response(
            200,
            json={"answers": {"still_fits": {"noul": 0.05}}},
        )

    bot_ref: list[SpectraBot] = []
    llm_call_idx = 0

    def llm_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal llm_call_idx
        llm_call_idx += 1
        return httpx.Response(
            200, json=_chat_completion_json(content=f"回复 #{llm_call_idx}")
        )

    llm, llm_http, llm_sdk = _make_llm_client(cfg.llm, llm_handler)
    jev, jev_http = _make_jev_client(cfg.jev, jev_handler)
    bot = SpectraBot(cfg, llm_client=llm, jev_client=jev)
    bot_ref.append(bot)
    await bot.start()
    try:
        assert bot.adapter is not None
        assert bot.message_store is not None
        send_mock = AsyncMock(return_value=101)
        bot.adapter.send_reply = send_mock  # type: ignore[method-assign]

        # 1) Private chat: even if a newer message exists, skip still_fits.
        priv_decision = await _seed_trigger_decision(
            bot, group_id=None, user_id="10001", reason="private"
        )
        await bot.message_store.append_message(
            group_id=None,
            user_id="10001",
            sender_name="Alice",
            role="user",
            content="我又补充了一句",
            created_at=int(time.time()) + 1,
        )
        assert await bot._handle_trigger_locked(priv_decision) is True
        assert jev_calls == 0

        # 2) Group direct @Bot: skip still_fits when still_fits_skip_direct=True.
        mention_decision = await _seed_trigger_decision(
            bot,
            group_id="20002",
            batch_mentioned=True,
            reason="mentioned",
        )
        await bot.message_store.append_message(
            group_id="20002",
            user_id="10002",
            sender_name="Bob",
            role="user",
            content="插一条新群消息",
            created_at=int(time.time()) + 1,
        )
        assert await bot._handle_trigger_locked(mention_decision) is True
        assert jev_calls == 0
        assert send_mock.await_count == 2
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


@pytest.mark.asyncio
async def test_proactive_group_stale_reply_cancelled_cleanly(tmp_path: Path) -> None:
    cfg = _make_config(
        tmp_path,
        still_fits_threshold=0.50,
        stickers_enabled=True,
    )
    jev_calls: list[dict[str, Any]] = []

    def jev_handler(req: httpx.Request) -> httpx.Response:
        jev_calls.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {"still_fits": {"noul": 0.20}},
                "usage": {"input_tokens": 55},
            },
        )

    llm, llm_http, llm_sdk = _make_llm_client(
        cfg.llm,
        lambda _req: httpx.Response(
            200,
            json=_chat_completion_json(content="我也觉得那家拉面很好吃\n&&开心点赞&&"),
        ),
    )
    jev, jev_http = _make_jev_client(cfg.jev, jev_handler)
    bot = SpectraBot(cfg, llm_client=llm, jev_client=jev)
    await bot.start()
    try:
        assert bot.adapter is not None
        assert bot.message_store is not None
        assert bot.session_store is not None
        assert bot.sticker_store is not None
        assert bot.trace_payload_store is not None

        send_mock = AsyncMock(return_value=999)
        bot.adapter.send_reply = send_mock  # type: ignore[method-assign]
        sticker_mock = AsyncMock(return_value=[])
        bot.sticker_store.resolve_stickers_for_queries = sticker_mock  # type: ignore[method-assign]
        record_turn_spy = AsyncMock(wraps=bot.session_store.record_turn)
        bot.session_store.record_turn = record_turn_spy  # type: ignore[method-assign]

        decision = await _seed_trigger_decision(
            bot,
            group_id="20003",
            content="大家午饭准备吃啥",
            batch_mentioned=False,
            reason="jev_proactive",
        )

        # Simulate external user message arriving during LLM generation
        # (and a bot-self message that must be ignored by the filter).
        await bot.message_store.append_message(
            group_id="20003",
            user_id="99999",
            sender_name="Spectra",
            role="assistant",
            content="之前发过的系统消息",
            created_at=int(time.time()) + 1,
        )
        new_msg_id = await bot.message_store.append_message(
            group_id="20003",
            user_id="10002",
            sender_name="Bob",
            role="user",
            content="对了刚才线上告警响了快看日志",
            created_at=int(time.time()) + 2,
        )

        sent = await bot._handle_trigger_locked(decision)

        # Must cancel sending, skip sticker selection, skip DB assistant write,
        # skip session turn recording, and return False (no proactive quota).
        assert sent is False
        assert len(jev_calls) == 1
        assert jev_calls[0]["state"]["new_messages"] == [
            "[Bob]: 对了刚才线上告警响了快看日志"
        ]
        send_mock.assert_not_awaited()
        sticker_mock.assert_not_awaited()
        record_turn_spy.assert_not_awaited()

        all_msgs = await bot.message_store.get_group_messages("20003", limit=20)
        assistant_contents = [m.content for m in all_msgs if m.role == "assistant"]
        assert "我也觉得那家拉面很好吃" not in assistant_contents

        traces = _read_traces(cfg.trace.path)
        assert len(traces) == 1
        assert traces[0]["reply_sent"] is False
        assert traces[0]["skip_reason"] == "cancelled_stale"

        detail = await bot.trace_payload_store.get_payload(traces[0]["trace_id"])
        assert detail is not None
        delivery = detail["payload"]["delivery"]
        assert delivery["skip_reason"] == "cancelled_stale"
        stale = delivery["stale_check"]
        assert stale["triggered"] is True
        assert stale["new_message_count"] == 1
        assert stale["new_message_ids"] == [new_msg_id]
        assert stale["probability"] == pytest.approx(0.20)
        assert stale["threshold"] == pytest.approx(0.50)
        assert stale["cancelled"] is True
        assert stale["error"] is None
        assert "拉面" in stale["draft_preview"]
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


@pytest.mark.asyncio
async def test_proactive_group_still_fits_allows_send_and_records_trace(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, still_fits_threshold=0.50)
    jev, jev_http = _make_jev_client(
        cfg.jev,
        lambda _req: httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {"still_fits": {"noul": 0.82}},
                "usage": {"input_tokens": 40},
            },
        ),
    )
    llm, llm_http, llm_sdk = _make_llm_client(
        cfg.llm,
        lambda _req: httpx.Response(
            200, json=_chat_completion_json(content="我也推荐拉面")
        ),
    )
    bot = SpectraBot(cfg, llm_client=llm, jev_client=jev)
    await bot.start()
    try:
        assert bot.adapter is not None
        assert bot.message_store is not None
        assert bot.trace_payload_store is not None

        send_mock = AsyncMock(return_value=321)
        bot.adapter.send_reply = send_mock  # type: ignore[method-assign]

        decision = await _seed_trigger_decision(
            bot,
            group_id="20004",
            content="午饭吃什么",
            batch_mentioned=False,
        )
        new_id = await bot.message_store.append_message(
            group_id="20004",
            user_id="10002",
            sender_name="Bob",
            role="user",
            content="我也好纠结",
            created_at=int(time.time()) + 1,
        )

        sent = await bot._handle_trigger_locked(decision)
        assert sent is True
        send_mock.assert_awaited_once()

        traces = _read_traces(cfg.trace.path)
        assert len(traces) == 1
        assert traces[0]["reply_sent"] is True
        assert "skip_reason" not in traces[0]

        detail = await bot.trace_payload_store.get_payload(traces[0]["trace_id"])
        assert detail is not None
        stale = detail["payload"]["delivery"]["stale_check"]
        assert stale["triggered"] is True
        assert stale["new_message_count"] == 1
        assert stale["new_message_ids"] == [new_id]
        assert stale["probability"] == pytest.approx(0.82)
        assert stale["cancelled"] is False
        assert stale["error"] is None
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


@pytest.mark.asyncio
async def test_jev_timeout_fails_open_and_sends_reply(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    def timeout_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("jev timeout")

    jev, jev_http = _make_jev_client(cfg.jev, timeout_handler)
    llm, llm_http, llm_sdk = _make_llm_client(
        cfg.llm,
        lambda _req: httpx.Response(
            200, json=_chat_completion_json(content="超时也照常发出")
        ),
    )
    bot = SpectraBot(cfg, llm_client=llm, jev_client=jev)
    await bot.start()
    try:
        assert bot.adapter is not None
        assert bot.message_store is not None
        assert bot.trace_payload_store is not None

        send_mock = AsyncMock(return_value=456)
        bot.adapter.send_reply = send_mock  # type: ignore[method-assign]

        decision = await _seed_trigger_decision(bot, group_id="20005")
        await bot.message_store.append_message(
            group_id="20005",
            user_id="10002",
            sender_name="Bob",
            role="user",
            content="插一句话",
            created_at=int(time.time()) + 1,
        )

        sent = await bot._handle_trigger_locked(decision)
        assert sent is True
        send_mock.assert_awaited_once()

        traces = _read_traces(cfg.trace.path)
        assert len(traces) == 1
        assert traces[0]["reply_sent"] is True
        detail = await bot.trace_payload_store.get_payload(traces[0]["trace_id"])
        assert detail is not None
        stale = detail["payload"]["delivery"]["stale_check"]
        assert stale["triggered"] is True
        assert stale["cancelled"] is False
        assert stale["degraded"] is True
        assert stale["error"] is not None
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


@pytest.mark.asyncio
async def test_dry_run_still_runs_still_fits_and_records_cancellation(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, dry_run=True, still_fits_threshold=0.50)
    jev, jev_http = _make_jev_client(
        cfg.jev,
        lambda _req: httpx.Response(
            200,
            json={"answers": {"still_fits": {"noul": 0.12}}},
        ),
    )
    llm, llm_http, llm_sdk = _make_llm_client(
        cfg.llm,
        lambda _req: httpx.Response(
            200, json=_chat_completion_json(content="Dry-run 过时草稿")
        ),
    )
    bot = SpectraBot(cfg, llm_client=llm, jev_client=jev)
    await bot.start()
    try:
        assert bot.adapter is not None
        assert bot.message_store is not None
        assert bot.trace_payload_store is not None

        send_mock = AsyncMock(return_value=789)
        bot.adapter.send_reply = send_mock  # type: ignore[method-assign]

        decision = await _seed_trigger_decision(bot, group_id="20006")
        await bot.message_store.append_message(
            group_id="20006",
            user_id="10002",
            sender_name="Bob",
            role="user",
            content="话题已经切走了",
            created_at=int(time.time()) + 1,
        )

        sent = await bot._handle_trigger_locked(decision)
        assert sent is False
        send_mock.assert_not_awaited()

        traces = _read_traces(cfg.trace.path)
        assert len(traces) == 1
        assert traces[0]["dry_run"] is True
        assert traces[0]["reply_sent"] is False
        assert traces[0]["skip_reason"] == "cancelled_stale"

        detail = await bot.trace_payload_store.get_payload(traces[0]["trace_id"])
        assert detail is not None
        delivery = detail["payload"]["delivery"]
        assert delivery["dry_run"] is True
        assert delivery["stale_check"]["triggered"] is True
        assert delivery["stale_check"]["cancelled"] is True
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


@pytest.mark.asyncio
async def test_stale_cancel_after_send_poke_records_poke_observation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = _make_config(tmp_path, poke_enabled=True, still_fits_threshold=0.50)
    jev, jev_http = _make_jev_client(
        cfg.jev,
        lambda _req: httpx.Response(
            200,
            json={"answers": {"still_fits": {"noul": 0.10}}},
        ),
    )

    step = 0

    def llm_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if step == 1:
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_poke_1",
                            "type": "function",
                            "function": {
                                "name": "send_poke",
                                "arguments": json.dumps({"target_user_id": "10001"}),
                            },
                        }
                    ],
                ),
            )
        return httpx.Response(
            200, json=_chat_completion_json(content="戳完补一句已经过时的话")
        )

    llm, llm_http, llm_sdk = _make_llm_client(cfg.llm, llm_handler)
    bot = SpectraBot(cfg, llm_client=llm, jev_client=jev)
    await bot.start()
    try:
        assert bot.adapter is not None
        assert bot.message_store is not None
        assert bot.trace_payload_store is not None

        bot.adapter.send_poke = AsyncMock(return_value=True)  # type: ignore[method-assign]
        send_mock = AsyncMock(return_value=999)
        bot.adapter.send_reply = send_mock  # type: ignore[method-assign]

        decision = await _seed_trigger_decision(bot, group_id="20007")
        await bot.message_store.append_message(
            group_id="20007",
            user_id="10002",
            sender_name="Bob",
            role="user",
            content="已经聊完下一件事了",
            created_at=int(time.time()) + 1,
        )

        with caplog.at_level("WARNING"):
            sent = await bot._handle_trigger_locked(decision)

        assert sent is False
        send_mock.assert_not_awaited()
        assert any("send_poke" in rec.message for rec in caplog.records)

        traces = _read_traces(cfg.trace.path)
        assert len(traces) == 1
        assert traces[0]["skip_reason"] == "cancelled_stale"
        detail = await bot.trace_payload_store.get_payload(traces[0]["trace_id"])
        assert detail is not None
        delivery = detail["payload"]["delivery"]
        assert delivery["poke_sent_targets"] == ["10001"]
        assert delivery["stale_check"]["cancelled"] is True
        assert delivery["stale_check"]["poke_already_sent"] is True
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()
