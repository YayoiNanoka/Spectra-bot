"""Regression tests for PR #64: Post-Draft dual gate, Jev 5s timeout, de-bot."""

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
    DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT,
    DEFAULT_JEV_LOW_VALUE_PROMPT,
    DEFAULT_JEV_REPLY_FALSE_CRITERIA,
    DEFAULT_JEV_REPLY_INSTRUCTIONS,
    DEFAULT_JEV_REPLY_TRUE_CRITERIA,
    DEFAULT_JEV_STILL_FITS_INSTRUCTIONS,
    DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT,
    DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS,
    AppConfig,
    DatabaseConfig,
    DirectorConfig,
    GateConfig,
    JevConfig,
    LLMConfig,
    NapCatConfig,
    SegmentedReplyConfig,
    StickerConfig,
    TraceConfig,
    config_change_requires_restart,
)
from spectra.consolidation import MemoryConsolidator
from spectra.db import Database
from spectra.gate import GateDecision
from spectra.jev import JevClient, PostDraftResult
from spectra.llm import LLMClient
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage
from spectra.personas import PersonaStore
from spectra.sessions import ClosedEpisode, SessionStore
from spectra.signature import SignatureManager, build_set_signature_tool


def _chat_completion_json(content: str, *, model: str = "gpt-4o") -> dict[str, Any]:
    return {
        "id": "chatcmpl-pr64",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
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
    still_fits_threshold: float = 0.50,
    low_value_check_enabled: bool = True,
    low_value_threshold: float = 0.50,
    stickers_enabled: bool = False,
    director_enabled: bool = False,
) -> AppConfig:
    return AppConfig(
        db=DatabaseConfig(path=tmp_path / "bot.db"),
        napcat=NapCatConfig(
            bot_name="小鲸鱼",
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
            still_fits_threshold=still_fits_threshold,
            low_value_check_enabled=low_value_check_enabled,
            low_value_threshold=low_value_threshold,
        ),
        director=DirectorConfig(enabled=director_enabled),
        gate=GateConfig(
            proactive_mode="on",
            group_debounce_sec=0.0,
            private_debounce_sec=0.0,
        ),
        stickers=StickerConfig(
            enabled=stickers_enabled,
            storage_dir=tmp_path / "stickers",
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
    now = int(time.time())
    db_id = await bot.message_store.append_message(
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        role="user",
        content=content,
        created_at=now,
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
        timestamp=now,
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


# ---------------------------------------------------------------------------
# 1. Config defaults & hot-reload
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_jev_timeout_default_5s_and_low_value_hot_reload(tmp_path: Path) -> None:
    default_jev = JevConfig()
    assert default_jev.timeout_sec == 5.0
    assert default_jev.low_value_check_enabled is False
    assert default_jev.low_value_threshold == pytest.approx(0.5)
    assert default_jev.low_value_prompt == DEFAULT_JEV_LOW_VALUE_PROMPT

    cfg = _make_config(tmp_path)
    updated = cfg.model_copy(deep=True)
    updated.jev.low_value_check_enabled = False
    updated.jev.low_value_threshold = 0.68
    updated.jev.low_value_prompt = "自定义低价值质检指令"

    assert config_change_requires_restart(cfg, updated) is False

    bot = SpectraBot(cfg)
    await bot.apply_hot_config(updated)
    assert cfg.jev.low_value_check_enabled is False
    assert cfg.jev.low_value_threshold == pytest.approx(0.68)
    assert cfg.jev.low_value_prompt == "自定义低价值质检指令"


# ---------------------------------------------------------------------------
# 2. JevClient.evaluate_post_draft unit tests (2-question, 1-question, fail-open)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_evaluate_post_draft_dual_single_and_fail_open() -> None:
    captured: list[dict[str, Any]] = []
    responses = [
        {
            "model": "typesafe/jev-1.14",
            "answers": {
                "still_fits": {"noul": 0.85},
                "meaningful": {"noul": 0.22},
            },
            "usage": {"input_tokens": 50},
        },
        {
            "model": "typesafe/jev-1.14",
            "answers": {"meaningful": {"noul": 0.78}},
            "usage": {"input_tokens": 35},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=responses.pop(0))

    cfg = JevConfig(
        enabled=True,
        base_url="https://jev.example.com/v1/decisions",
        api_key="sk-jev-test",
        model="typesafe/jev-1.14",
        protocol="system_one",
    )
    client, http_client = _make_jev_client(cfg, handler)
    try:
        # Both checks enabled -> 1 HTTP call with 2 questions
        dual = await client.evaluate_post_draft(
            bot_name="小鲸鱼",
            original_batch=["[Alice]: 今天跑通了"],
            draft_reply="哈哈确实厉害了",
            new_messages=["[Bob]: 恭喜呀"],
            check_stale=True,
            check_low_value=True,
        )
        assert isinstance(dual, PostDraftResult)
        assert dual.still_fits is True
        assert dual.still_fits_prob == pytest.approx(0.85)
        assert dual.meaningful is False
        assert dual.meaningful_prob == pytest.approx(0.22)
        assert dual.degraded is False
        assert dual.error is None
        assert set(captured[0]["questions"].keys()) == {"still_fits", "meaningful"}

        # Only low_value enabled -> 1 HTTP call with 1 question
        single = await client.evaluate_post_draft(
            bot_name="小鲸鱼",
            original_batch=["[Alice]: ConnectTimeout 咋排查"],
            draft_reply="先看代理和 DNS，curl -v 测试一下 TLS 握手阶段。",
            check_stale=False,
            check_low_value=True,
        )
        assert single.still_fits is True
        assert single.still_fits_prob is None
        assert single.meaningful is True
        assert single.meaningful_prob == pytest.approx(0.78)
        assert set(captured[1]["questions"].keys()) == {"meaningful"}
        assert len(captured) == 2
    finally:
        await client.close()
        await http_client.aclose()

    # Timeout -> Fail-Open
    def timeout_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout")

    client_to, http_to = _make_jev_client(cfg, timeout_handler)
    try:
        res_to = await client_to.evaluate_post_draft(
            bot_name="小鲸鱼",
            original_batch=["[Alice]: hi"],
            draft_reply="哈哈确实",
            check_stale=True,
            check_low_value=True,
        )
        assert res_to.still_fits is True
        assert res_to.meaningful is True
        assert res_to.degraded is True
        assert res_to.error is not None
    finally:
        await client_to.close()
        await http_to.aclose()


# ---------------------------------------------------------------------------
# 3. Bot integration: dual-question (new_msgs > 0), single-question (new_msgs == 0),
#    low-value cancellation, skip on private/@Bot/[NO_REPLY], fail-open
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bot_post_draft_dual_and_single_question_counts(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    jev_calls: list[dict[str, Any]] = []

    def jev_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        jev_calls.append(body)
        qs = body["questions"]
        answers: dict[str, Any] = {}
        if "still_fits" in qs:
            answers["still_fits"] = {"noul": 0.90}
        if "meaningful" in qs:
            answers["meaningful"] = {"noul": 0.88}
        return httpx.Response(
            200, json={"model": "typesafe/jev-1.14", "answers": answers}
        )

    llm, llm_http, llm_sdk = _make_llm_client(
        cfg.llm,
        lambda _req: httpx.Response(
            200,
            json=_chat_completion_json(
                "先检查一下连接池超时配置，顺便抓包看 TLS 握手。"
            ),
        ),
    )
    jev, jev_http = _make_jev_client(cfg.jev, jev_handler)
    bot = SpectraBot(cfg, llm_client=llm, jev_client=jev)
    await bot.start()
    try:
        assert bot.adapter is not None
        assert bot.message_store is not None
        send_mock = AsyncMock(return_value=100)
        bot.adapter.send_reply = send_mock  # type: ignore[method-assign]

        # Case 1: new_message_count == 0 -> 1 Jev request asking ONLY meaningful
        dec0 = await _seed_trigger_decision(bot, group_id="64001")
        assert await bot._handle_trigger_locked(dec0) is True
        assert len(jev_calls) == 1
        assert set(jev_calls[0]["questions"].keys()) == {"meaningful"}

        # Case 2: new_message_count > 0 -> 1 Jev request asking both questions
        dec1 = await _seed_trigger_decision(bot, group_id="64002")
        await bot.message_store.append_message(
            group_id="64002",
            user_id="10002",
            sender_name="Bob",
            role="user",
            content="我这边也遇到一样的问题",
            created_at=int(time.time()) + 1,
        )
        assert await bot._handle_trigger_locked(dec1) is True
        assert len(jev_calls) == 2
        assert set(jev_calls[1]["questions"].keys()) == {"still_fits", "meaningful"}
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


@pytest.mark.asyncio
async def test_bot_low_value_cancelled_cleanly(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, stickers_enabled=True, low_value_threshold=0.50)
    jev_calls: list[dict[str, Any]] = []

    def jev_handler(req: httpx.Request) -> httpx.Response:
        jev_calls.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {"meaningful": {"noul": 0.18}},
                "usage": {"input_tokens": 40},
            },
        )

    llm, llm_http, llm_sdk = _make_llm_client(
        cfg.llm,
        lambda _req: httpx.Response(
            200, json=_chat_completion_json("哈哈确实厉害了\n&&点赞&&")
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

        dec = await _seed_trigger_decision(
            bot, group_id="64003", content="今天天气不错", batch_mentioned=False
        )
        sent = await bot._handle_trigger_locked(dec)

        assert sent is False
        assert len(jev_calls) == 1
        assert set(jev_calls[0]["questions"].keys()) == {"meaningful"}
        send_mock.assert_not_awaited()
        sticker_mock.assert_not_awaited()
        record_turn_spy.assert_not_awaited()

        msgs = await bot.message_store.get_group_messages("64003", limit=10)
        assert [m for m in msgs if m.role == "assistant"] == []

        traces = _read_traces(cfg.trace.path)
        assert len(traces) == 1
        assert traces[0]["reply_sent"] is False
        assert traces[0]["skip_reason"] == "cancelled_low_value"

        detail = await bot.trace_payload_store.get_payload(traces[0]["trace_id"])
        assert detail is not None
        stale = detail["payload"]["delivery"]["stale_check"]
        assert stale["cancelled"] is True
        assert stale["cancel_reason"] == "cancelled_low_value"
        assert stale["meaningful_prob"] == pytest.approx(0.18)
        assert stale["meaningful_threshold"] == pytest.approx(0.50)
        assert "哈哈确实厉害了" in stale["draft_preview"]
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


@pytest.mark.asyncio
async def test_private_direct_mention_and_no_reply_skip_low_value(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, director_enabled=True)
    jev_calls = 0

    def jev_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal jev_calls
        jev_calls += 1
        return httpx.Response(200, json={"answers": {"meaningful": {"noul": 0.01}}})

    replies = ["私聊回复", "直接被点名回复", "[NO_REPLY]"]

    def llm_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_json(replies.pop(0)))

    llm, llm_http, llm_sdk = _make_llm_client(cfg.llm, llm_handler)
    jev, jev_http = _make_jev_client(cfg.jev, jev_handler)
    bot = SpectraBot(cfg, llm_client=llm, jev_client=jev)
    await bot.start()
    try:
        assert bot.adapter is not None
        send_mock = AsyncMock(return_value=101)
        bot.adapter.send_reply = send_mock  # type: ignore[method-assign]

        # 1) Private chat skips post-draft gate
        priv = await _seed_trigger_decision(
            bot, group_id=None, user_id="10001", reason="private"
        )
        assert await bot._handle_trigger_locked(priv) is True

        # 2) Direct @Bot skips post-draft gate
        mention = await _seed_trigger_decision(
            bot, group_id="64004", batch_mentioned=True, reason="mentioned"
        )
        assert await bot._handle_trigger_locked(mention) is True

        # 3) Director [NO_REPLY] abstains before post-draft gate
        abstain = await _seed_trigger_decision(
            bot, group_id="64005", batch_mentioned=False, reason="director_reply"
        )
        assert await bot._handle_trigger_locked(abstain) is False

        assert jev_calls == 0
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


# ---------------------------------------------------------------------------
# 4. De-bot prompts & consolidation {persona_name} rendering
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_debot_prompts_and_consolidation_persona_name(tmp_path: Path) -> None:
    llm_prompts = [
        DEFAULT_JEV_REPLY_INSTRUCTIONS,
        DEFAULT_JEV_REPLY_TRUE_CRITERIA,
        DEFAULT_JEV_REPLY_FALSE_CRITERIA,
        DEFAULT_JEV_STILL_FITS_INSTRUCTIONS,
        DEFAULT_JEV_LOW_VALUE_PROMPT,
        DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT,
        DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT,
        DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS,
    ]
    for prompt in llm_prompts:
        assert "机器人" not in prompt

    # Verify set_signature tool description has no "机器人"
    cfg = _make_config(tmp_path)
    async with Database(tmp_path / "sig.db") as db:
        persona_store = PersonaStore(db, prompts_dir=tmp_path / "prompts")
        await persona_store.init()
        llm, llm_http, llm_sdk = _make_llm_client(
            cfg.llm,
            lambda _req: httpx.Response(200, json=_chat_completion_json("{}")),
        )
        try:
            sig_mgr = SignatureManager(
                db, cfg, persona_store=persona_store, llm_client=llm
            )
            tool = build_set_signature_tool(sig_mgr, is_owner=False)
            assert "机器人" not in tool.description
            assert "更新自己的 QQ 个性签名" in tool.description
        finally:
            await llm_sdk.close()
            await llm_http.aclose()

    # Verify consolidation renders {persona_name}, omits "Bot:", and handles braces
    captured_reqs: list[list[dict[str, Any]]] = []

    def llm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured_reqs.append(body["messages"])
        return httpx.Response(
            200, json=_chat_completion_json('{"memory_ops":[],"jargon_ops":[]}')
        )

    async with Database(tmp_path / "cons.db") as db:
        msg_store = MessageStore(db)
        sess_store = SessionStore(db, msg_store, cfg.session)
        mem_store = MemoryStore(db, cfg.memory)
        await msg_store.init()
        await sess_store.init()
        await mem_store.init()

        g_id = await msg_store.append_message(
            group_id="g64",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="我最喜欢喝冰美式",
            created_at=1700000000,
        )
        g_bot_id = await msg_store.append_message(
            group_id="g64",
            user_id="99999",
            sender_name="小鲸鱼",
            role="assistant",
            content="冰美式提神呀！",
            created_at=1700000010,
        )
        p_id = await msg_store.append_message(
            group_id=None,
            user_id="u2",
            sender_name="小红",
            role="user",
            content="下周三我要去面试",
            created_at=1700000100,
        )
        llm, llm_http, llm_sdk = _make_llm_client(cfg.llm, llm_handler)
        try:
            consolidator = MemoryConsolidator(
                config=cfg,
                message_store=msg_store,
                session_store=sess_store,
                memory_store=mem_store,
                llm_client=llm,
                time_fn=lambda: 1700003700.0,
            )
            await consolidator.consolidate_episode(
                ClosedEpisode("group:g64", "g64", "u1", 1, g_id, g_bot_id, 1700003600)
            )
            await consolidator.consolidate_episode(
                ClosedEpisode("private:u2", None, "u2", 1, p_id, p_id, 1700003700)
            )
            # Custom prompt with JSON braces and no {persona_name} must not KeyError
            cfg.memory.prompts.group_consolidation_prompt = (
                '自定义规则，只输出 {"memory_ops": [], "custom_key": "{not_a_var}"}'
            )
            await consolidator.consolidate_episode(
                ClosedEpisode("group:g64", "g64", "u1", 2, g_id, g_bot_id, 1700003800)
            )
        finally:
            await llm_sdk.close()
            await llm_http.aclose()

    # Check transcript uses persona name with (你), never "] Bot: "
    sys_transcript = captured_reqs[0][0]["content"]
    assert "小鲸鱼(你): 冰美式提神呀！" in sys_transcript
    assert "] Bot: " not in sys_transcript

    # Default group & private prompts rendered {persona_name} cleanly
    default_mem_prompts = [
        msgs[-1]["content"]
        for msgs in captured_reqs[:4]
        if "memory_ops" in msgs[-1]["content"]
    ]
    assert len(default_mem_prompts) == 2
    for prompt_text in default_mem_prompts:
        assert "小鲸鱼" in prompt_text
        assert "{persona_name}" not in prompt_text
        assert "机器人" not in prompt_text
    assert "{not_a_var}" in captured_reqs[4][-1]["content"]


@pytest.mark.asyncio
async def test_evaluate_post_draft_openai_decision_and_openai_chat() -> None:
    # 1) openai_decision with out-of-order answers matches by name
    oai_cfg = JevConfig(
        enabled=True,
        base_url="https://oai.example.com/v1/decisions",
        api_key="sk-test",
        model="jev-oai",
        protocol="openai_decision",
    )

    def oai_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "jev-oai",
                "answers": [
                    {"name": "meaningful", "type": "predicate", "probability": 0.81},
                    {"name": "still_fits", "type": "predicate", "probability": 0.24},
                ],
            },
        )

    c_oai, h_oai = _make_jev_client(oai_cfg, oai_handler)
    try:
        res = await c_oai.evaluate_post_draft(
            bot_name="小鲸鱼",
            original_batch=["[Alice]: 吃啥"],
            draft_reply="推荐拉面",
            new_messages=["[Bob]: 线上挂了"],
            check_stale=True,
            check_low_value=True,
        )
        assert res.still_fits is False
        assert res.still_fits_prob == pytest.approx(0.24)
        assert res.meaningful is True
        assert res.meaningful_prob == pytest.approx(0.81)
        assert res.degraded is False
    finally:
        await c_oai.close()
        await h_oai.aclose()

    # 2) openai_chat dual, single, and partial missing-answer fail-open
    chat_cfg = JevConfig(
        enabled=True,
        base_url="https://api.deepseek.com/v1",
        api_key="sk-ds",
        model="deepseek-chat",
        protocol="openai_chat",
    )
    chat_replies = [
        '{"answers":{"still_fits":{"probability":0.88},"meaningful":{"probability":0.2}}}',
        '{"answers":{"meaningful":{"probability":0.91}}}',
        '{"answers":{"still_fits":{"probability":0.15}}}',
    ]

    def chat_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=_chat_completion_json(chat_replies.pop(0), model="deepseek-chat")
        )

    c_chat, h_chat = _make_jev_client(chat_cfg, chat_handler)
    try:
        r_dual = await c_chat.evaluate_post_draft(
            bot_name="小鲸鱼",
            original_batch=["[Alice]: hi"],
            draft_reply="哈哈确实",
            new_messages=["[Bob]: ok"],
            check_stale=True,
            check_low_value=True,
        )
        assert r_dual.still_fits is True
        assert r_dual.meaningful is False
        assert r_dual.degraded is False

        r_single = await c_chat.evaluate_post_draft(
            bot_name="小鲸鱼",
            original_batch=["[Alice]: 咋修"],
            draft_reply="检查端口占用",
            check_stale=False,
            check_low_value=True,
        )
        assert r_single.still_fits_prob is None
        assert r_single.meaningful is True
        assert r_single.meaningful_prob == pytest.approx(0.91)

        r_partial = await c_chat.evaluate_post_draft(
            bot_name="小鲸鱼",
            original_batch=["[Alice]: 吃啥"],
            draft_reply="拉面",
            new_messages=["[Bob]: 别聊吃的了"],
            check_stale=True,
            check_low_value=True,
        )
        assert r_partial.still_fits is False
        assert r_partial.meaningful is True
        assert r_partial.meaningful_prob is None
        assert r_partial.degraded is True
        assert r_partial.error == "missing_meaningful_answer"
    finally:
        await c_chat.close()
        await h_chat.aclose()


@pytest.mark.asyncio
async def test_bot_dual_fail_prioritizes_cancelled_stale(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    jev, jev_http = _make_jev_client(
        cfg.jev,
        lambda _req: httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {
                    "still_fits": {"noul": 0.15},
                    "meaningful": {"noul": 0.10},
                },
            },
        ),
    )
    llm, llm_http, llm_sdk = _make_llm_client(
        cfg.llm,
        lambda _req: httpx.Response(200, json=_chat_completion_json("哈哈确实")),
    )
    bot = SpectraBot(cfg, llm_client=llm, jev_client=jev)
    await bot.start()
    try:
        assert bot.adapter is not None
        assert bot.message_store is not None
        assert bot.trace_payload_store is not None
        bot.adapter.send_reply = AsyncMock(return_value=1)  # type: ignore[method-assign]
        dec = await _seed_trigger_decision(bot, group_id="64009")
        await bot.message_store.append_message(
            group_id="64009",
            user_id="10002",
            sender_name="Bob",
            role="user",
            content="话题翻篇啦",
            created_at=int(time.time()) + 1,
        )
        assert await bot._handle_trigger_locked(dec) is False
        traces = _read_traces(cfg.trace.path)
        assert traces[0]["skip_reason"] == "cancelled_stale"
        detail = await bot.trace_payload_store.get_payload(traces[0]["trace_id"])
        assert detail is not None
        sc = detail["payload"]["delivery"]["stale_check"]
        assert sc["cancel_reason"] == "cancelled_stale"
        assert sc["still_fits_prob"] == pytest.approx(0.15)
        assert sc["meaningful_prob"] == pytest.approx(0.10)
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


# ---------------------------------------------------------------------------
# 5. WebUI Trace label & CSP safety
# ---------------------------------------------------------------------------


def test_webui_js_cancelled_low_value_and_csp() -> None:
    js_path = Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    js_text = js_path.read_text(encoding="utf-8")
    assert "cancelled_low_value" in js_text
    assert "isLowValueCancelled" in js_text
    assert "低价值拦截" in js_text
    assert "发前质检拦截（空话/低价值）" in js_text
    assert "meaningful_prob" in js_text
    assert "meaningful_threshold" in js_text
    assert "cancel_reason" in js_text
    assert "innerHTML" not in js_text
    assert "res.json(" not in js_text
