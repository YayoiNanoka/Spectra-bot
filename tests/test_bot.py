"""Unit and full-stack offline E2E tests for spectra.bot and spectra.__main__."""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from helpers_director import FakeDirectorClient
from openai import AsyncOpenAI
from PIL import Image
from tenacity import wait_none

from spectra.__main__ import build_parser, main
from spectra.bot import SpectraBot
from spectra.config import (
    AppConfig,
    DatabaseConfig,
    DirectorConfig,
    GateConfig,
    JevConfig,
    LLMConfig,
    NapCatConfig,
    SegmentedReplyConfig,
    SessionConfig,
    StickerConfig,
    TraceConfig,
    VisionConfig,
    WebSearchConfig,
    load_config,
)
from spectra.db import Database
from spectra.director import DirectorDecision, DirectorResult
from spectra.jev import JevClient
from spectra.llm import LLMClient, ToolSpec
from spectra.vision import ImageCaptioner
from spectra.web_search import WebSearchToolkit


def _chat_completion_json(
    *,
    content: Any,
    model: str = "gpt-4o",
    finish_reason: str = "stop",
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 120,
    cached_tokens: int = 40,
    completion_tokens: int = 25,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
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


class _TraceWaiter:
    """Event-driven observer wrapping ``TraceLogger.write`` for deterministic tests."""

    def __init__(self, bot: SpectraBot) -> None:
        assert bot.trace_logger is not None
        self._real_write = bot.trace_logger.write
        self._count = 0
        self._changed = asyncio.Event()
        bot.trace_logger.write = self._wrapped_write  # type: ignore[method-assign]

    async def _wrapped_write(self, entry: Any) -> None:
        await self._real_write(entry)
        self._count += 1
        self._changed.set()

    async def wait_count(self, expected: int, *, max_wait_sec: float = 2.0) -> None:
        async with asyncio.timeout(max_wait_sec):
            while self._count < expected:
                self._changed.clear()
                await self._changed.wait()


async def _zero_sleep(_: float) -> None:
    await asyncio.sleep(0)


def _make_static_png(
    size: tuple[int, int] = (32, 32),
    color: tuple[int, int, int] = (100, 180, 255),
) -> bytes:
    with Image.new("RGB", size, color) as img:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


def _make_app_config(
    tmp_path: Path,
    *,
    proactive_mode: str = "on",
    jev_api_key: str = "sk-jev-test",
    vision_enabled: bool = False,
    segmented_enable: bool = False,
) -> AppConfig:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    return AppConfig(
        db=DatabaseConfig(path=tmp_path / "bot.db"),
        napcat=NapCatConfig(
            bot_name="Spectra",
            segmented_reply=SegmentedReplyConfig(enable=segmented_enable),
        ),
        vision=VisionConfig(
            enabled=vision_enabled,
            base_url="https://vision.example.invalid/v1",
            api_key="sk-vision-test" if vision_enabled else "",
            model="gpt-4o-mini",
        ),
        llm=LLMConfig(
            base_url="https://llm.example.invalid/v1",
            api_key="sk-llm-test",
            model="gpt-4o",
            default_effort="",
            high_effort="high",
            max_retries=1,
        ),
        jev=JevConfig(
            enabled=True,
            base_url="https://jev.example.invalid/v1/systemone",
            api_key=jev_api_key,
            model="jev-1.14",
        ),
        director=DirectorConfig(natural_batch_debounce_sec=0.0, recall_top_k=0),
        gate=GateConfig(
            proactive_mode=proactive_mode,  # type: ignore[arg-type]
            private_debounce_sec=0.0,
            group_debounce_sec=0.0,
            max_batch_wait_sec=0.0,
        ),
        session=SessionConfig(
            prompts_dir=prompts_dir,
            window_max_messages=60,
            window_keep_messages=30,
            timezone="Asia/Shanghai",
        ),
        trace=TraceConfig(
            enabled=True,
            path=tmp_path / "data" / "traces.jsonl",
        ),
    )


async def test_bot_fullstack_e2e_group_mention_tool_loop_and_trace(
    tmp_path: Path,
) -> None:
    cfg = _make_app_config(tmp_path, vision_enabled=True, segmented_enable=True)
    (cfg.session.prompts_dir / "group_50001.md").write_text(
        "你是群50001里的技术搭子 Spectra。",
        encoding="utf-8",
    )

    png_bytes = _make_static_png()

    def media_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://img.example.invalid/sky.png"
        return httpx.Response(
            200,
            content=png_bytes,
            headers={"content-type": "image/png"},
        )

    def vision_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_completion_json(content="晴朗蓝天白云", model="gpt-4o-mini"),
        )

    jev_requests: list[dict[str, Any]] = []

    def jev_handler(request: httpx.Request) -> httpx.Response:
        jev_requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14",
                "usage": {"input_tokens": 55},
                "answers": {
                    "effort": {
                        "choice": "high",
                        "probabilities": {"default": 0.15, "high": 0.85},
                    }
                },
            },
        )

    llm_requests: list[dict[str, Any]] = []
    llm_call_idx = 0

    def llm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_call_idx
        llm_requests.append(json.loads(request.content))
        llm_call_idx += 1
        if llm_call_idx == 1:
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_weather_1",
                            "type": "function",
                            "function": {
                                "name": "lookup_weather",
                                "arguments": json.dumps({"city": "上海"}),
                            },
                        }
                    ],
                    prompt_tokens=100,
                    cached_tokens=30,
                    completion_tokens=15,
                ),
            )
        return httpx.Response(
            200,
            json=_chat_completion_json(
                content="上海今天晴！22度适合出门走走。",
                prompt_tokens=180,
                cached_tokens=90,
                completion_tokens=20,
            ),
        )

    db = Database(cfg.db.path)
    media_http = httpx.AsyncClient(transport=httpx.MockTransport(media_handler))
    vision_http = httpx.AsyncClient(transport=httpx.MockTransport(vision_handler))
    vision_sdk = AsyncOpenAI(
        api_key="sk-vision-test",
        base_url=cfg.vision.base_url,
        http_client=vision_http,
        max_retries=0,
    )
    captioner = ImageCaptioner(
        db,
        cfg.vision,
        http_client=media_http,
        openai_client=vision_sdk,
        retry_wait=wait_none(),
    )
    jev_client, jev_http = _make_jev_client(cfg.jev, jev_handler)
    llm_client, llm_http, sdk_client = _make_llm_client(cfg.llm, llm_handler)

    async def lookup_weather(city: str) -> dict[str, Any]:
        return {"city": city, "weather": "晴", "temp_c": 22}

    weather_tool = ToolSpec(
        name="lookup_weather",
        description="查询城市天气",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
        handler=lookup_weather,
    )

    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        rpc_calls.append((action, params))
        return {"message_id": 9001}

    dir_client = FakeDirectorClient(
        lambda kw: DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(kw["pending_messages"][-1]["id"]),
                should_quote=True,
                effort="high",
                reason="director_mentioned",
            ),
            model="fake-director",
        )
    )
    bot = SpectraBot(
        cfg,
        db=db,
        captioner=captioner,
        jev_client=jev_client,
        llm_client=llm_client,
        director_client=dir_client,  # type: ignore[arg-type]
        tools=(weather_tool,),
        sleep_fn=_zero_sleep,
    )
    try:
        async with bot:
            assert bot.adapter is not None
            assert bot.captioner is captioner
            bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)

            ts = int(datetime(2026, 1, 1, 2, 30, 0, tzinfo=UTC).timestamp())
            inbound = await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 50001,
                    "user_id": 10001,
                    "message_id": 777,
                    "time": ts,
                    "sender": {"card": "小明", "nickname": "xiaoming"},
                    "message": [
                        {"type": "at", "data": {"qq": "99999"}},
                        {"type": "text", "data": {"text": " 帮我查下上海天气"}},
                        {
                            "type": "image",
                            "data": {"url": "https://img.example.invalid/sky.png"},
                        },
                    ],
                }
            )
            assert inbound is not None

            await waiter.wait_count(1)

            # Verify Director received captioned image and routed high effort.
            assert len(dir_client.calls) == 1
            assert "[图片: 晴朗蓝天白云]" in str(
                dir_client.calls[0]["pending_messages"][0]["content"]
            )

            # Verify LLM received group persona, formatted [昵称(QQ号) HH:MM]: message,
            # and high reasoning_effort routed from Director.
            assert len(llm_requests) == 2
            first_req = llm_requests[0]
            assert first_req["reasoning_effort"] == "high"
            assert first_req["messages"][0]["role"] == "system"
            assert first_req["messages"][0]["content"].startswith(
                "你是群50001里的技术搭子 Spectra。"
            )
            assert "[NO_REPLY]" in first_req["messages"][0]["content"]
            assert first_req["messages"][1] == {
                "role": "user",
                "content": (
                    "[10:30 #1] 小明: @Spectra 帮我查下上海天气 "
                    "[图片: 晴朗蓝天白云]\n\n"
                    "<system-reminder>\n"
                    "现在是 2026-01-01 周四 10:30\n\n"
                    "这句在接 #1 小明 (10:30) 的话。\n\n"
                    "保持你当前人设的自然口吻，通常 1 条气泡为主，"
                    "轻斗嘴或连击时最多 3 条，"
                    "长度服从表达；说完就停，不提问、不以问句收尾。\n\n"
                    "只接目标消息当前表达的意思。除非有明确引用、追问或语义延续，"
                    "不要把早先无关的话题拼进回复。\n"
                    "</system-reminder>"
                ),
            }

            # Verify segmented outbound group reply: 2 segments, only first quotes 777.
            send_calls = [c for c in rpc_calls if c[0] == "send_group_msg"]
            assert len(send_calls) == 2
            assert send_calls[0][0] == "send_group_msg"
            assert send_calls[0][1]["group_id"] == 50001
            assert send_calls[0][1]["message"] == [
                {"type": "reply", "data": {"id": "777"}},
                {"type": "text", "data": {"text": "上海今天晴！"}},
            ]
            assert send_calls[1][0] == "send_group_msg"
            assert send_calls[1][1]["group_id"] == 50001
            assert send_calls[1][1]["message"] == [
                {"type": "text", "data": {"text": "22度适合出门走走。"}},
            ]

            # Verify merged assistant row persisted, image cached, and session touched.
            assert bot.message_store is not None
            assert bot.session_store is not None
            rows = await bot.message_store.get_group_messages("50001", limit=10)
            assert [r.role for r in rows] == ["user", "assistant"]
            assert rows[1].content == "上海今天晴！22度适合出门走走。"
            cached = await db.fetchall("SELECT caption FROM image_cache")
            assert [str(r["caption"]) for r in cached] == ["晴朗蓝天白云"]
            session = await bot.session_store.get_or_create("group:50001")
            assert session.updated_at > 0

            # Verify exactly 1 unified JSONL trace line was written.
            trace_lines = cfg.trace.path.read_text(encoding="utf-8").splitlines()
            assert len(trace_lines) == 1
            trace = json.loads(trace_lines[0])
            assert trace["session_key"] == "group:50001"
            assert trace["source"] == "director"
            assert trace["reason"] == "director_mentioned"
            assert trace["should_reply"] is True
            assert trace["effort"] == "high"
            assert trace["llm_model"] == "gpt-4o"
            assert trace["steps"] == 2
            assert trace["tool_calls"] == ["lookup_weather"]
            assert trace["input_other_tokens"] == 160  # (100-30) + (180-90)
            assert trace["input_cached_tokens"] == 120  # 30 + 90
            assert trace["output_tokens"] == 35  # 15 + 20
            assert trace["reply_chars"] == len("上海今天晴！22度适合出门走走。")
            assert trace["reply_sent"] is True
            assert trace["error"] is None
            assert trace["episode_id"] == 1
            assert trace["new_episode"] is None
            assert trace["continuity_reason"] == "initial"
            assert trace["continuity_probability"] is None
    finally:
        await captioner.close()
        await vision_sdk.close()
        await vision_http.aclose()
        await media_http.aclose()
        await sdk_client.close()
        await llm_http.aclose()
        await jev_http.aclose()
        await db.close()


async def test_bot_private_chat_no_quote_and_multi_turn_context(
    tmp_path: Path,
) -> None:
    cfg = _make_app_config(tmp_path, jev_api_key="")
    (cfg.session.prompts_dir / "private_20002.md").write_text(
        "私聊专属人设",
        encoding="utf-8",
    )

    llm_requests: list[dict[str, Any]] = []
    replies = iter(["你好呀，有什么事？", "当然记得，你刚打了招呼！"])

    def llm_handler(request: httpx.Request) -> httpx.Response:
        llm_requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json=_chat_completion_json(content=next(replies)),
        )

    llm_client, llm_http, sdk_client = _make_llm_client(cfg.llm, llm_handler)
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        rpc_calls.append((action, params))
        return {"message_id": 9100}

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        director_client=FakeDirectorClient(),  # type: ignore[arg-type]
        sleep_fn=_zero_sleep,
    )
    try:
        async with bot:
            assert bot.adapter is not None
            bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)

            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 99999,
                    "user_id": 20002,
                    "message_id": 801,
                    "time": 1700000100,
                    "sender": {"nickname": "小红"},
                    "message": [{"type": "text", "data": {"text": "哈喽"}}],
                }
            )
            await waiter.wait_count(1)

            # Private reply must NOT include a quote reply segment.
            assert rpc_calls[0][0] == "send_private_msg"
            assert rpc_calls[0][1]["message"] == [
                {"type": "text", "data": {"text": "你好呀，有什么事？"}}
            ]

            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 99999,
                    "user_id": 20002,
                    "message_id": 802,
                    "time": 1700000120,
                    "sender": {"nickname": "小红"},
                    "message": [
                        {"type": "text", "data": {"text": "你还记得我刚说啥吗"}}
                    ],
                }
            )
            await waiter.wait_count(2)

            assert len(llm_requests) == 2
            assert llm_requests[1]["messages"][0] == llm_requests[0]["messages"][0]
            assert llm_requests[1]["messages"][1] == llm_requests[0]["messages"][1]
            assert llm_requests[1]["messages"][0]["role"] == "system"
            assert llm_requests[1]["messages"][0]["content"].startswith("私聊专属人设")
            assert llm_requests[1]["messages"][1:] == [
                {
                    "role": "user",
                    "content": (
                        "哈喽\n"
                        "<system-reminder>\n"
                        "Current datetime: 2023-11-15 06:15 (CST), Weekday: Wednesday\n"
                        "</system-reminder>"
                    ),
                },
                {"role": "assistant", "content": "你好呀，有什么事？"},
                {
                    "role": "user",
                    "content": (
                        "你还记得我刚说啥吗\n"
                        "<system-reminder>\n"
                        "Current datetime: 2023-11-15 06:15 (CST), Weekday: Wednesday\n"
                        "</system-reminder>"
                    ),
                },
            ]
    finally:
        await sdk_client.close()
        await llm_http.aclose()


async def test_bot_shadow_and_filtered_decisions_write_single_trace_without_llm(
    tmp_path: Path,
) -> None:
    cfg = _make_app_config(tmp_path, proactive_mode="shadow")

    def jev_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14",
                "usage": {"input_tokens": 42},
                "answers": {
                    "should_reply": {"noul": 0.91},
                    "effort": {"choice": "default", "probabilities": {"high": 0.1}},
                },
            },
        )

    llm_calls = 0

    def llm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_calls
        llm_calls += 1
        return httpx.Response(200, json=_chat_completion_json(content="should not run"))

    jev_client, jev_http = _make_jev_client(cfg.jev, jev_handler)
    llm_client, llm_http, sdk_client = _make_llm_client(cfg.llm, llm_handler)
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        rpc_calls.append((action, params))
        return {}

    bot = SpectraBot(
        cfg,
        jev_client=jev_client,
        llm_client=llm_client,
        director_client=FakeDirectorClient(),  # type: ignore[arg-type]
        sleep_fn=_zero_sleep,
    )
    try:
        async with bot:
            assert bot.adapter is not None
            bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)

            # 1. Unmentioned open chatter -> shadow_jev (no LLM, no send).
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 60001,
                    "user_id": 10001,
                    "message_id": 901,
                    "time": 1700000200,
                    "sender": {"nickname": "甲"},
                    "message": [{"type": "text", "data": {"text": "今晚吃火锅吗"}}],
                }
            )
            await waiter.wait_count(1)

            # 2. Starts with @other -> filtered_at_other (no Jev, no LLM, no send).
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 60001,
                    "user_id": 10001,
                    "message_id": 902,
                    "time": 1700000210,
                    "sender": {"nickname": "甲"},
                    "message": [
                        {"type": "at", "data": {"qq": "10002"}},
                        {"type": "text", "data": {"text": " 出来打游戏"}},
                    ],
                }
            )
            await waiter.wait_count(2)

            assert llm_calls == 0
            # Only get_group_member_info may be called for @10002; no send_group_msg.
            assert not any(action.startswith("send_") for action, _ in rpc_calls)

            lines = [
                json.loads(line)
                for line in cfg.trace.path.read_text(encoding="utf-8").splitlines()
            ]
            assert len(lines) == 2
            assert lines[0]["source"] == "director"
            assert lines[0]["reason"] == "director_ignore"
            assert lines[0]["should_reply"] is False
            assert lines[0]["llm_model"] is None
            assert lines[0]["reply_sent"] is False

            assert lines[1]["source"] == "director"
            assert lines[1]["reason"] == "filtered_at_other"
            assert lines[1]["skip_reason"] == "filtered_at_other"
            assert lines[1]["should_reply"] is False
            assert lines[1]["llm_model"] is None
            assert lines[1]["reply_sent"] is False
    finally:
        await sdk_client.close()
        await llm_http.aclose()
        await jev_http.aclose()


async def test_bot_empty_reply_and_llm_error_trace_and_recovery(
    tmp_path: Path,
) -> None:
    cfg = _make_app_config(tmp_path, jev_api_key="")
    call_count = 0

    def llm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(200, json=_chat_completion_json(content="   \n "))
        if call_count == 2:
            return httpx.Response(400, json={"error": {"message": "bad request"}})
        return httpx.Response(200, json=_chat_completion_json(content="恢复正常啦"))

    llm_client, llm_http, sdk_client = _make_llm_client(cfg.llm, llm_handler)
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        rpc_calls.append((action, params))
        return {}

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        director_client=FakeDirectorClient(),  # type: ignore[arg-type]
        sleep_fn=_zero_sleep,
    )
    try:
        async with bot:
            assert bot.adapter is not None
            bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)

            for msg_id, text in ((1, "第一句"), (2, "第二句"), (3, "第三句")):
                await bot.adapter.handle_event(
                    {
                        "post_type": "message",
                        "message_type": "private",
                        "self_id": 99999,
                        "user_id": 30003,
                        "message_id": msg_id,
                        "time": 1700000300 + msg_id,
                        "sender": {"nickname": "丙"},
                        "message": [{"type": "text", "data": {"text": text}}],
                    }
                )
                await waiter.wait_count(msg_id)

            assert len(rpc_calls) == 1
            assert rpc_calls[0][1]["message"] == [
                {"type": "text", "data": {"text": "恢复正常啦"}}
            ]

            traces = [
                json.loads(line)
                for line in cfg.trace.path.read_text(encoding="utf-8").splitlines()
            ]
            assert len(traces) == 3
            assert traces[0]["reply_sent"] is False
            assert traces[0]["reply_chars"] == 0
            assert traces[0]["error"] is None

            assert traces[1]["reply_sent"] is False
            assert traces[1]["llm_model"] == "gpt-4o"
            assert traces[1]["llm_latency_ms"] is not None
            assert traces[1]["error"] is not None
            assert "bad request" in traces[1]["error"]

            assert traces[2]["reply_sent"] is True
            assert traces[2]["error"] is None
    finally:
        await sdk_client.close()
        await llm_http.aclose()


async def test_bot_startup_failure_cleans_up_resources(tmp_path: Path) -> None:
    cfg = _make_app_config(tmp_path)

    class FailingCaptioner:
        async def init(self) -> None:
            raise RuntimeError("captioner init boom")

        async def close(self) -> None:
            pass

    bot = SpectraBot(cfg, captioner=FailingCaptioner())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="captioner init boom"):
        await bot.start()

    # Owned DB must have been closed on startup rollback.
    assert bot.db is not None
    assert bot.db._conn is None


async def test_bot_reverse_order_idempotent_shutdown_and_run_signal(
    tmp_path: Path,
) -> None:
    cfg = _make_app_config(tmp_path, vision_enabled=True)
    order: list[str] = []

    class FakeAdapter:
        def __init__(self) -> None:
            self._stop = asyncio.Event()

        async def run(self) -> None:
            await self._stop.wait()

        async def shutdown(self) -> None:
            order.append("adapter")
            self._stop.set()

    bot = SpectraBot(cfg, adapter=FakeAdapter())  # type: ignore[arg-type]
    await bot.start()

    assert bot.gate is not None
    assert bot.captioner is not None
    assert bot.jev_client is not None
    assert bot.llm_client is not None
    assert bot.db is not None

    real_gate_close = bot.gate.close
    real_cap_close = bot.captioner.close
    real_jev_close = bot.jev_client.close
    real_llm_close = bot.llm_client.close
    real_db_close = bot.db.close

    async def wrap(name: str, fn: Callable[[], Any]) -> None:
        order.append(name)
        await fn()

    bot.gate.close = lambda: wrap("gate", real_gate_close)  # type: ignore[method-assign]
    bot.captioner.close = lambda: wrap("captioner", real_cap_close)  # type: ignore[method-assign]
    bot.jev_client.close = lambda: wrap("jev_client", real_jev_close)  # type: ignore[method-assign]
    bot.llm_client.close = lambda: wrap("llm_client", real_llm_close)  # type: ignore[method-assign]
    bot.db.close = lambda: wrap("db", real_db_close)  # type: ignore[method-assign]

    run_task = asyncio.create_task(bot.run())
    await asyncio.sleep(0.01)
    bot.request_shutdown()
    await run_task

    # Calling close() again must be a no-op.
    await bot.close()

    assert order == [
        "adapter",
        "adapter",
        "gate",
        "captioner",
        "jev_client",
        "llm_client",
        "db",
    ]


def test_cli_init_config_and_refuse_overwrite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "sub" / "config.json"

    rc = main(["--init-config", "--config", str(cfg_path)])
    assert rc == 0
    assert cfg_path.is_file()
    assert load_config(cfg_path) == AppConfig()
    out = capsys.readouterr().out
    assert str(cfg_path) in out

    # Must refuse to overwrite existing config file.
    rc2 = main(["--init-config", "--config", str(cfg_path)])
    assert rc2 == 1
    err = capsys.readouterr().err
    assert "Refusing to overwrite" in err

    # Must also refuse to clobber a dangling symlink.
    dangling = tmp_path / "dangling_config.json"
    dangling.symlink_to(tmp_path / "nonexistent_target.json")
    rc3 = main(["--init-config", "--config", str(dangling)])
    assert rc3 == 1
    assert dangling.is_symlink()
    assert not (tmp_path / "nonexistent_target.json").exists()


async def test_bot_midflight_close_cancels_cleanly_and_respects_ownership(
    tmp_path: Path,
) -> None:
    cfg = _make_app_config(tmp_path, jev_api_key="", vision_enabled=True)
    db = Database(cfg.db.path)
    captioner = ImageCaptioner(db, cfg.vision)
    jev_client = JevClient(cfg.jev)

    started_llm = asyncio.Event()
    cancelled_llm = asyncio.Event()

    class BlockingLLMClient:
        closed = False

        async def run_tool_loop(self, *args: Any, **kwargs: Any) -> Any:
            started_llm.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled_llm.set()
                raise

        async def close(self) -> None:
            self.closed = True

    llm_client = BlockingLLMClient()
    bot = SpectraBot(
        cfg,
        db=db,
        captioner=captioner,
        jev_client=jev_client,
        llm_client=llm_client,  # type: ignore[arg-type]
        sleep_fn=_zero_sleep,
    )
    try:
        await bot.start()
        assert bot.adapter is not None

        await bot.adapter.handle_event(
            {
                "post_type": "message",
                "message_type": "private",
                "self_id": 99999,
                "user_id": 40004,
                "message_id": 123,
                "time": 1700000400,
                "sender": {"nickname": "丁"},
                "message": [{"type": "text", "data": {"text": "在吗"}}],
            }
        )
        async with asyncio.timeout(2.0):
            await started_llm.wait()

        # Closing while LLM is mid-flight must cancel cleanly and skip trace write.
        await bot.close()
        assert cancelled_llm.is_set()
        assert not cfg.trace.path.exists()

        # Injected dependencies must NOT be closed by SpectraBot.close().
        assert db._conn is not None
        assert llm_client.closed is False
        assert jev_client._closed is False
    finally:
        await captioner.close()
        await jev_client.close()
        await db.close()


async def test_bot_fallback_user_turn_when_db_rows_missing(tmp_path: Path) -> None:
    cfg = _make_app_config(tmp_path, jev_api_key="")
    seen_messages: list[list[dict[str, Any]]] = []

    def llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_messages.append(body["messages"])
        return httpx.Response(200, json=_chat_completion_json(content="收到！"))

    llm_client, llm_http, sdk_client = _make_llm_client(cfg.llm, llm_handler)
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        rpc_calls.append((action, params))
        return {}

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        director_client=FakeDirectorClient(),  # type: ignore[arg-type]
        sleep_fn=_zero_sleep,
    )
    try:
        async with bot:
            assert bot.adapter is not None
            assert bot.db is not None
            bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)

            # Delete message rows right before build_director_group_messages runs.
            assert bot.session_store is not None
            real_build = bot.session_store.build_director_group_messages

            async def deleting_build(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                await bot.db.execute("DELETE FROM messages")
                return await real_build(*args, **kwargs)

            bot.session_store.build_director_group_messages = deleting_build  # type: ignore[method-assign]

            ts = int(datetime(2026, 1, 1, 2, 30, 0, tzinfo=UTC).timestamp())
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 70001,
                    "user_id": 10001,
                    "message_id": 555,
                    "time": ts,
                    "sender": {"card": "小明"},
                    "message": [
                        {"type": "at", "data": {"qq": "99999"}},
                        {"type": "text", "data": {"text": " 测试兜底"}},
                    ],
                }
            )
            await waiter.wait_count(1)

            assert len(seen_messages) == 1
            assert [m["role"] for m in seen_messages[0]] == ["system", "user"]
            assert seen_messages[0][1]["content"] == (
                "[10:30] 小明: @Spectra 测试兜底\n\n"
                "<system-reminder>\n"
                "现在是 2026-01-01 周四 10:30\n\n"
                "这句在接 #1 小明 (10:30) 的话。\n\n"
                "保持你当前人设的自然口吻，通常 1 条气泡为主，"
                "轻斗嘴或连击时最多 3 条，长度服从表达；"
                "说完就停，不提问、不以问句收尾。\n\n"
                "只接目标消息当前表达的意思。除非有明确引用、追问或语义延续，"
                "不要把早先无关的话题拼进回复。\n"
                "</system-reminder>"
            )
            send_calls = [c for c in rpc_calls if c[0] == "send_group_msg"]
            assert len(send_calls) == 1
    finally:
        await sdk_client.close()
        await llm_http.aclose()


def test_cli_parser_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.config == Path("config.json")
    assert args.init_config is False
    assert args.webui_only is False
    assert args.log_level == "INFO"

    args2 = build_parser().parse_args(
        ["--config", "custom.json", "--webui-only", "--log-level", "debug"]
    )
    assert args2.config == Path("custom.json")
    assert args2.webui_only is True
    assert args2.log_level == "DEBUG"


async def test_bot_forwards_session_key_to_opencode_go_llm(tmp_path: Path) -> None:
    cfg = _make_app_config(tmp_path, jev_api_key="")
    cfg = cfg.model_copy(
        update={
            "llm": LLMConfig(
                base_url="https://opencode.ai/zen/go/v1",
                api_key="sk-oc-test",
                model="kimi-k2.5",
                max_retries=1,
            )
        }
    )

    seen_headers: list[dict[str, str]] = []

    def llm_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        return httpx.Response(200, json=_chat_completion_json(content="收到！"))

    llm_client, llm_http, sdk_client = _make_llm_client(cfg.llm, llm_handler)

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        return {"message_id": 9200}

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        director_client=FakeDirectorClient(),  # type: ignore[arg-type]
        sleep_fn=_zero_sleep,
    )
    try:
        async with bot:
            assert bot.adapter is not None
            bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)

            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 50001,
                    "user_id": 10001,
                    "message_id": 888,
                    "time": 1700000500,
                    "sender": {"nickname": "小明"},
                    "message": [
                        {"type": "at", "data": {"qq": "99999"}},
                        {"type": "text", "data": {"text": " 测试 session header"}},
                    ],
                }
            )
            await waiter.wait_count(1)

            assert len(seen_headers) == 1
            assert seen_headers[0]["x-opencode-session"] == "group:50001"
    finally:
        await sdk_client.close()
        await llm_http.aclose()


async def test_bot_wires_web_search_tools_deduplicates_and_manages_lifecycle(
    tmp_path: Path,
) -> None:
    cfg = _make_app_config(tmp_path, jev_api_key="")
    cfg = cfg.model_copy(
        update={
            "web_search": WebSearchConfig(
                enabled=True,
                provider="tavily",
                tavily_keys=["tvly-test-key"],
            )
        }
    )

    search_requests: list[dict[str, Any]] = []

    def search_handler(request: httpx.Request) -> httpx.Response:
        search_requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Spectra Release",
                        "url": "https://example.com/spectra",
                        "content": "Spectra-bot web search works!",
                    }
                ]
            },
        )

    llm_requests: list[dict[str, Any]] = []
    llm_call = 0

    def llm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_call
        llm_requests.append(json.loads(request.content))
        llm_call += 1
        if llm_call == 1:
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_ws_1",
                            "type": "function",
                            "function": {
                                "name": "web_search_tavily",
                                "arguments": json.dumps({"query": "spectra bot"}),
                            },
                        }
                    ],
                ),
            )
        return httpx.Response(
            200,
            json=_chat_completion_json(content="查到了，Spectra-bot 支持联网搜索！"),
        )

    search_http = httpx.AsyncClient(transport=httpx.MockTransport(search_handler))
    toolkit = WebSearchToolkit(cfg.web_search, http_client=search_http)
    llm_client, llm_http, sdk_client = _make_llm_client(cfg.llm, llm_handler)

    # Caller-provided tool collides with tavily_extract_web_page and must win.
    custom_override = ToolSpec(
        name="tavily_extract_web_page",
        description="custom override",
        parameters={"type": "object", "properties": {}},
        handler=lambda **_: "custom-override-result",
    )

    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        rpc_calls.append((action, params))
        return {"message_id": 9300}

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        web_search=toolkit,
        tools=(custom_override,),
        sleep_fn=_zero_sleep,
    )
    try:
        async with bot:
            assert bot.adapter is not None
            assert bot.web_search is toolkit
            tool_names = [t.name for t in bot.tools]
            assert tool_names == ["tavily_extract_web_page", "web_search_tavily"]
            assert bot.tools[0] is custom_override

            bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)

            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 99999,
                    "user_id": 50005,
                    "message_id": 950,
                    "time": 1700000600,
                    "sender": {"nickname": "小王"},
                    "message": [{"type": "text", "data": {"text": "帮我搜下 spectra"}}],
                }
            )
            await waiter.wait_count(1)

            assert len(search_requests) == 1
            assert search_requests[0]["query"] == "spectra bot"
            assert len(llm_requests) == 2
            # Ensure no WebChat <ref> citation prompt is injected into system message.
            assert "<ref>" not in llm_requests[0]["messages"][0]["content"]
            sent_tool_names = [t["function"]["name"] for t in llm_requests[0]["tools"]]
            assert sent_tool_names == [
                "tavily_extract_web_page",
                "web_search_tavily",
                "send_poke",
                "collect_sticker",
                "read_diary",
                "set_signature",
                "recall_memory",
            ]
            assert len(rpc_calls) == 1

        # Injected web_search toolkit must NOT be closed by SpectraBot.close().
        assert toolkit._closed is False
        assert search_http.is_closed is False
    finally:
        await toolkit.close()
        await search_http.aclose()
        await sdk_client.close()
        await llm_http.aclose()


async def test_bot_owns_and_closes_web_search_toolkit_and_rolls_back_on_error(
    tmp_path: Path,
) -> None:
    cfg = _make_app_config(tmp_path, jev_api_key="")
    cfg = cfg.model_copy(
        update={
            "web_search": WebSearchConfig(
                enabled=True,
                provider="brave",
                brave_keys=["brave-key"],
            )
        }
    )

    bot = SpectraBot(cfg, sleep_fn=_zero_sleep)
    await bot.start()
    assert bot.web_search is not None
    assert [t.name for t in bot.tools] == ["web_search_brave"]
    assert bot.web_search._closed is False
    await bot.close()
    assert bot.web_search._closed is True

    # Verify rollback closes owned web_search if a later startup step fails.
    class FailingAdapter:
        async def shutdown(self) -> None:
            pass

    bot2 = SpectraBot(cfg, adapter=FailingAdapter(), sleep_fn=_zero_sleep)  # type: ignore[arg-type]

    def boom_gate(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("gate boom")

    import spectra.bot as bot_module

    original_entry_gate = bot_module.EntryGate
    bot_module.EntryGate = boom_gate  # type: ignore[misc]
    try:
        with pytest.raises(RuntimeError, match="gate boom"):
            await bot2.start()
    finally:
        bot_module.EntryGate = original_entry_gate  # type: ignore[misc]

    assert bot2.web_search is not None
    assert bot2.web_search._closed is True


async def test_bot_frozen_profile_snapshot_privacy_and_episode_closed_callback(
    tmp_path: Path,
) -> None:
    cfg = _make_app_config(tmp_path, jev_api_key="", segmented_enable=True)
    cfg = cfg.model_copy(
        update={
            "session": SessionConfig(
                prompts_dir=cfg.session.prompts_dir,
                group_idle_timeout_minutes=30,
                group_hard_timeout_hours=2,
                private_idle_timeout_minutes=60,
                private_hard_timeout_hours=4,
                timezone="UTC",
            )
        }
    )
    cfg.sleep.enabled = False

    llm_requests: list[dict[str, Any]] = []
    replies = iter(
        [
            "群里第一句。群里第二句！",
            "同片段续聊回复。",
            "新片段刷新画像回复。",
            "私聊首轮回复。",
            "私聊新片段回复。",
        ]
    )

    def llm_handler(request: httpx.Request) -> httpx.Response:
        llm_requests.append(json.loads(request.content))
        return httpx.Response(200, json=_chat_completion_json(content=next(replies)))

    llm_client, llm_http, sdk_client = _make_llm_client(cfg.llm, llm_handler)

    outbound_counter = 9500

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        nonlocal outbound_counter
        if action == "get_msg":
            return {
                "user_id": 99999,
                "sender": {"user_id": 99999, "nickname": "Spectra"},
                "message": [{"type": "text", "data": {"text": "群里第二句！"}}],
            }
        outbound_counter += 1
        return {"message_id": outbound_counter}

    closed_episodes: list[Any] = []

    async def on_episode_closed(closed: Any) -> None:
        closed_episodes.append(closed)
        raise RuntimeError("extractor failed but live reply must succeed")

    always_reply_dir = FakeDirectorClient(
        lambda kw: DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(kw["pending_messages"][-1]["id"]),
                should_quote=True,
                effort="default",
                reason="director_reply",
            ),
            model="fake-director",
        )
    )
    wall_clock = [1700000000.0]
    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        director_client=always_reply_dir,  # type: ignore[arg-type]
        on_episode_closed=on_episode_closed,
        sleep_fn=_zero_sleep,
        wall_clock_fn=lambda: wall_clock[0],
    )
    try:
        async with bot:
            assert bot.adapter is not None
            assert bot.memory_store is not None
            assert bot.embedding_client is not None
            bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)

            # Seed both group profile and private user profile (with private_notes!).
            await bot.memory_store.patch_group_profile(
                "50001",
                interaction_style="轻松玩梗v1",
                frequent_topics="Python",
            )
            await bot.memory_store.patch_user_profile(
                "10001",
                interaction_style="直爽",
                private_notes="绝密私聊备注-绝不能进群聊",
            )

            # Turn 1 (group ep 1): injects v1 group profile, NEVER private_notes.
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 50001,
                    "user_id": 10001,
                    "message_id": 101,
                    "time": 1700000000,
                    "sender": {"nickname": "小明"},
                    "message": [
                        {"type": "at", "data": {"qq": "99999"}},
                        {"type": "text", "data": {"text": " 你好"}},
                    ],
                }
            )
            await waiter.wait_count(1)
            sys1 = llm_requests[0]["messages"][0]["content"]
            assert "## 当前群聊画像" in sys1
            assert "轻松玩梗v1" in sys1
            assert "绝密私聊备注" not in sys1

            # Mutate MemoryStore mid-episode -> frozen snapshot must stay v1!
            await bot.memory_store.patch_group_profile(
                "50001",
                interaction_style="严肃专业v2",
            )

            # Turn 2 (group, 45 min later): quote bubble #2 (9502) -> continues
            # with frozen v1 snapshot (KV cache stability!).
            wall_clock[0] = float(1700000000 + 45 * 60)
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 50001,
                    "user_id": 10001,
                    "message_id": 102,
                    "time": 1700000000 + 45 * 60,
                    "sender": {"nickname": "小明"},
                    "message": [
                        {"type": "reply", "data": {"id": "9502"}},
                        {"type": "text", "data": {"text": " 接你第二句"}},
                    ],
                }
            )
            await waiter.wait_count(2)
            sys2 = llm_requests[1]["messages"][0]["content"]
            assert sys2 == sys1
            assert "严肃专业v2" not in sys2

            # Turn 3 (group, 4h later > group_idle_reset_no_active_hours 3h):
            # Director idle_no_active resets context & loads fresh v2 group profile;
            # group chats no longer emit ClosedEpisode (handled by TopicStore).
            wall_clock[0] = float(1700000000 + 45 * 60 + 4 * 3600)
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 50001,
                    "user_id": 10001,
                    "message_id": 103,
                    "time": 1700000000 + 45 * 60 + 4 * 3600,
                    "sender": {"nickname": "小明"},
                    "message": [
                        {"type": "at", "data": {"qq": "99999"}},
                        {"type": "text", "data": {"text": " 换个新话题"}},
                    ],
                }
            )
            await waiter.wait_count(3)
            sys3 = llm_requests[2]["messages"][0]["content"]
            assert "严肃专业v2" in sys3
            assert "轻松玩梗v1" not in sys3
            assert closed_episodes == []

            # Turn 4 (private DM for user 10001): injects full user_profile
            # including private_notes!
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 99999,
                    "user_id": 10001,
                    "message_id": 201,
                    "time": 1700020000,
                    "sender": {"nickname": "小明"},
                    "message": [{"type": "text", "data": {"text": "私聊说点事"}}],
                }
            )
            await waiter.wait_count(4)
            sys4 = llm_requests[3]["messages"][0]["content"]
            assert "## 当前私聊对象画像" in sys4
            assert "绝密私聊备注-绝不能进群聊" in sys4

            # Turn 5 (private DM, 5h later > hard timeout 4h): closes DM episode 1
            # and verifies on_episode_closed exception does not break live reply!
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 99999,
                    "user_id": 10001,
                    "message_id": 202,
                    "time": 1700020000 + 5 * 3600,
                    "sender": {"nickname": "小明"},
                    "message": [{"type": "text", "data": {"text": "私聊新话题"}}],
                }
            )
            await waiter.wait_count(5)
            assert len(closed_episodes) == 1
            assert closed_episodes[0].session_key == "private:10001"
            assert closed_episodes[0].episode_id == 1

            traces = [
                json.loads(line)
                for line in cfg.trace.path.read_text(encoding="utf-8").splitlines()
            ]
            assert [
                (t["episode_id"], t["new_episode"], t["continuity_reason"])
                for t in traces
            ] == [
                (1, None, "initial"),
                (1, None, "continue"),
                (1, None, "idle_no_active"),
                (1, False, "initial"),
                (2, True, "hard_timeout"),
            ]
            assert all(t["reply_sent"] is True for t in traces)
        assert bot.embedding_client._closed is True
    finally:
        await sdk_client.close()
        await llm_http.aclose()


async def test_bot_recall_memory_tool_privacy_and_jargon_ephemeral_footnote(
    tmp_path: Path,
) -> None:
    cfg = _make_app_config(tmp_path, jev_api_key="")
    llm_requests: list[dict[str, Any]] = []
    call_idx = 0

    def llm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        body = json.loads(request.content)
        llm_requests.append(body)
        call_idx += 1
        # Turn 1 (group): step 1 invokes recall_memory, step 2 replies.
        if call_idx == 1:
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_rec_grp",
                            "type": "function",
                            "function": {
                                "name": "recall_memory",
                                "arguments": json.dumps({"query": "咖啡"}),
                            },
                        }
                    ],
                ),
            )
        if call_idx == 2:
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    content="哈哈当然记得你爱喝拿铁，别当鸽王哦！"
                ),
            )
        # Turn 2 (private DM): step 1 invokes recall_memory, step 2 replies.
        if call_idx == 3:
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_rec_dm",
                            "type": "function",
                            "function": {
                                "name": "recall_memory",
                                "arguments": json.dumps({"query": "咖啡"}),
                            },
                        }
                    ],
                ),
            )
        return httpx.Response(
            200,
            json=_chat_completion_json(content="私聊里记着你的咖啡预算呢！"),
        )

    llm_client, llm_http, sdk_client = _make_llm_client(cfg.llm, llm_handler)

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        return {"message_id": 9600}

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        director_client=FakeDirectorClient(),  # type: ignore[arg-type]
        sleep_fn=_zero_sleep,
    )
    try:
        async with bot:
            assert bot.adapter is not None
            assert bot.memory_store is not None
            assert bot.message_store is not None
            bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)

            # Seed public, group_only, private DM memories, and group jargon.
            await bot.memory_store.add_memory(
                kind="preference",
                content="小明公开偏好：喜欢喝拿铁咖啡",
                visibility="public",
                owner_user_id="10001",
                source_group_id="50001",
                now=100,
            )
            await bot.memory_store.add_memory(
                kind="fact",
                content="小明绝密私聊咖啡预算：每月两千块",
                visibility="private",
                owner_user_id="10001",
                source_group_id=None,
                now=100,
            )
            await bot.memory_store.add_memory(
                kind="fact",
                content="小红私聊咖啡秘密：不该被小明看见",
                visibility="private",
                owner_user_id="20002",
                source_group_id=None,
                now=100,
            )
            await bot.memory_store.upsert_jargon(
                "50001",
                "鸽王",
                "经常放群友鸽子的人",
                confidence=0.85,
                now=100,
            )

            # Turn 1: Group mention containing jargon "鸽王".
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 50001,
                    "user_id": 10001,
                    "message_id": 301,
                    "time": 1700001000,
                    "sender": {"nickname": "小明"},
                    "message": [
                        {"type": "at", "data": {"qq": "99999"}},
                        {
                            "type": "text",
                            "data": {"text": " 我平时喝什么咖啡？别当鸽王"},
                        },
                    ],
                }
            )
            await waiter.wait_count(1)

            # Jargon footnote injected ONLY in last user turn (not system or DB).
            grp_sys = llm_requests[0]["messages"][0]["content"]
            grp_user = llm_requests[0]["messages"][-1]["content"]
            assert "<system-reminder>" not in grp_sys
            assert "<system_reminder>" not in grp_sys
            assert "<system-reminder>" in grp_user
            assert "<system_reminder>" not in grp_user
            assert "- 鸽王：经常放群友鸽子的人" in grp_user

            db_grp_rows = await bot.message_store.get_group_messages("50001")
            assert all("<system_reminder>" not in r.content for r in db_grp_rows)

            # Group recall_memory sees public memory, NEVER private DM memory.
            grp_tool_msg = llm_requests[1]["messages"][-1]
            assert grp_tool_msg["role"] == "tool"
            grp_recalled = [
                m["content"] for m in json.loads(grp_tool_msg["content"])["memories"]
            ]
            assert "小明公开偏好：喜欢喝拿铁咖啡" in grp_recalled
            assert "小明绝密私聊咖啡预算：每月两千块" not in grp_recalled
            assert "小红私聊咖啡秘密：不该被小明看见" not in grp_recalled

            # Turn 2: Private DM with jargon word "鸽王" -> NEVER injects jargon.
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 99999,
                    "user_id": 10001,
                    "message_id": 302,
                    "time": 1700001100,
                    "sender": {"nickname": "小明"},
                    "message": [
                        {"type": "text", "data": {"text": "鸽王喝咖啡预算多少来着"}}
                    ],
                }
            )
            await waiter.wait_count(2)

            dm_user = llm_requests[2]["messages"][-1]["content"]
            assert "- 鸽王：" not in dm_user
            assert "群内黑话" not in dm_user
            assert "Current datetime:" in dm_user

            # Private recall_memory sees private + cross-group public of 10001,
            # NEVER 20002's private memory!
            dm_tool_msg = llm_requests[3]["messages"][-1]
            dm_recalled = [
                m["content"] for m in json.loads(dm_tool_msg["content"])["memories"]
            ]
            assert "小明公开偏好：喜欢喝拿铁咖啡" in dm_recalled
            assert "小明绝密私聊咖啡预算：每月两千块" in dm_recalled
            assert "小红私聊咖啡秘密：不该被小明看见" not in dm_recalled
    finally:
        await sdk_client.close()
        await llm_http.aclose()


async def test_bot_consolidator_shutdown_order(tmp_path: Path) -> None:
    cfg = _make_app_config(tmp_path, jev_api_key="")
    order: list[str] = []

    class FakeAdapter:
        async def shutdown(self) -> None:
            order.append("adapter")

    bot = SpectraBot(cfg, adapter=FakeAdapter())  # type: ignore[arg-type]
    await bot.start()

    assert bot.gate is not None
    assert bot.consolidator is not None
    assert bot.embedding_client is not None
    assert bot.jev_client is not None
    assert bot.llm_client is not None
    assert bot.db is not None

    real_gate = bot.gate.close
    real_cons = bot.consolidator.close
    real_emb = bot.embedding_client.close
    real_jev = bot.jev_client.close
    real_llm = bot.llm_client.close
    real_db = bot.db.close

    async def wrap(name: str, fn: Callable[[], Any]) -> None:
        order.append(name)
        await fn()

    bot.gate.close = lambda: wrap("gate", real_gate)  # type: ignore[method-assign]
    bot.consolidator.close = lambda: wrap("consolidator", real_cons)  # type: ignore[method-assign]
    bot.embedding_client.close = lambda: wrap("embedding_client", real_emb)  # type: ignore[method-assign]
    bot.jev_client.close = lambda: wrap("jev_client", real_jev)  # type: ignore[method-assign]
    bot.llm_client.close = lambda: wrap("llm_client", real_llm)  # type: ignore[method-assign]
    bot.db.close = lambda: wrap("db", real_db)  # type: ignore[method-assign]

    await bot.close()
    assert order == [
        "adapter",
        "gate",
        "consolidator",
        "embedding_client",
        "jev_client",
        "llm_client",
        "db",
    ]


async def test_bot_persona_hot_reload_begin_dialogs_and_custom_error_reply(
    tmp_path: Path,
) -> None:
    cfg = _make_app_config(tmp_path, jev_api_key="")
    llm_requests: list[dict[str, Any]] = []
    llm_mode = {"fail": False, "reply": "第一轮默认回复"}

    def llm_handler(request: httpx.Request) -> httpx.Response:
        llm_requests.append(json.loads(request.content))
        if llm_mode["fail"]:
            return httpx.Response(500, json={"error": {"message": "upstream boom"}})
        return httpx.Response(
            200,
            json=_chat_completion_json(content=llm_mode["reply"]),
        )

    llm_client, llm_http, sdk_client = _make_llm_client(
        cfg.llm.model_copy(update={"max_retries": 1}),
        llm_handler,
    )

    sent_replies: list[tuple[str, dict[str, Any]]] = []
    fail_next_send = {"value": False}

    async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
        if fail_next_send["value"]:
            fail_next_send["value"] = False
            raise RuntimeError("send_reply transport error")
        sent_replies.append((action, params))
        return {"message_id": 9700 + len(sent_replies)}

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        director_client=FakeDirectorClient(),  # type: ignore[arg-type]
        sleep_fn=_zero_sleep,
    )
    try:
        async with bot:
            assert bot.adapter is not None
            assert bot.persona_store is not None
            assert bot.message_store is not None
            bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)

            # Create a custom persona with begin_dialogs and custom_error_message
            # and bind group:50001 live WITHOUT restarting SpectraBot.
            await bot.persona_store.create_persona(
                persona_id="catgirl",
                system_prompt="你是猫娘 Spectra，说话带喵。",
                begin_dialogs=["打个招呼", "喵~ 你好呀！"],
                custom_error_message="喵呜，脑子卡壳了，稍后再试试吧~",
            )
            await bot.persona_store.set_binding("group", "50001", "catgirl")

            # Turn 1: Bound group receives catgirl system_prompt + begin_dialogs!
            llm_mode["reply"] = "收到啦喵~"
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 50001,
                    "user_id": 10001,
                    "message_id": 401,
                    "time": 1700002000,
                    "sender": {"nickname": "小明"},
                    "message": [
                        {"type": "at", "data": {"qq": "99999"}},
                        {"type": "text", "data": {"text": " 你好"}},
                    ],
                }
            )
            await waiter.wait_count(1)
            req1_msgs = llm_requests[0]["messages"]
            assert [m["role"] for m in req1_msgs] == [
                "system",
                "user",
                "assistant",
                "user",
            ]
            assert "你是猫娘 Spectra，说话带喵。" in req1_msgs[0]["content"]
            assert req1_msgs[1] == {"role": "user", "content": "打个招呼"}
            assert req1_msgs[2] == {"role": "assistant", "content": "喵~ 你好呀！"}
            assert "<system-reminder>" not in req1_msgs[1]["content"]
            assert "<system-reminder>" in req1_msgs[3]["content"]

            # begin_dialogs must never be persisted to SQLite messages.
            db_rows = await bot.message_store.get_group_messages("50001")
            assert all("打个招呼" not in r.content for r in db_rows)

            # Hot-update catgirl persona live -> Turn 2 picks it up immediately!
            await bot.persona_store.update_persona(
                "catgirl",
                system_prompt="你是升级版猫娘 Spectra v2。",
                begin_dialogs=["打个招呼", "喵~ 升级版你好！"],
                custom_error_message="喵呜，脑子卡壳了，稍后再试试吧~",
            )
            llm_mode["reply"] = "v2 收到喵~"
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 50001,
                    "user_id": 10001,
                    "message_id": 402,
                    "time": 1700002060,
                    "sender": {"nickname": "小明"},
                    "message": [
                        {"type": "at", "data": {"qq": "99999"}},
                        {"type": "text", "data": {"text": " 再来一句"}},
                    ],
                }
            )
            await waiter.wait_count(2)
            assert "升级版猫娘 Spectra v2" in llm_requests[1]["messages"][0]["content"]
            assert llm_requests[1]["messages"][2]["content"] == "喵~ 升级版你好！"

            # Turn 3: LLM fails on group:50001 (has custom_error_message) ->
            # sends custom_error_message and records original error in trace!
            sent_before_fail = len(sent_replies)
            llm_mode["fail"] = True
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 50001,
                    "user_id": 10001,
                    "message_id": 403,
                    "time": 1700002120,
                    "sender": {"nickname": "小明"},
                    "message": [
                        {"type": "at", "data": {"qq": "99999"}},
                        {"type": "text", "data": {"text": " 触发报错"}},
                    ],
                }
            )
            await waiter.wait_count(3)
            assert len(sent_replies) == sent_before_fail + 1
            fallback_action, fallback_params = sent_replies[-1]
            assert fallback_action == "send_group_msg"
            assert any(
                seg.get("type") == "text"
                and "喵呜，脑子卡壳了，稍后再试试吧~"
                in seg.get("data", {}).get("text", "")
                for seg in fallback_params["message"]
            )

            # Turn 4: LLM fails AND fallback send_reply also fails -> original LLM
            # error is still recorded cleanly without masking!
            fail_next_send["value"] = True
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "group",
                    "self_id": 99999,
                    "group_id": 50001,
                    "user_id": 10001,
                    "message_id": 404,
                    "time": 1700002180,
                    "sender": {"nickname": "小明"},
                    "message": [
                        {"type": "at", "data": {"qq": "99999"}},
                        {"type": "text", "data": {"text": " 双重报错"}},
                    ],
                }
            )
            await waiter.wait_count(4)

            # Turn 5: LLM fails on private chat using "default" (empty
            # custom_error_message) -> preserves silent-on-error behavior!
            sent_before_silent = len(sent_replies)
            await bot.adapter.handle_event(
                {
                    "post_type": "message",
                    "message_type": "private",
                    "self_id": 99999,
                    "user_id": 20009,
                    "message_id": 405,
                    "time": 1700002240,
                    "sender": {"nickname": "小李"},
                    "message": [{"type": "text", "data": {"text": "静默报错测试"}}],
                }
            )
            await waiter.wait_count(5)
            assert len(sent_replies) == sent_before_silent

            traces = [
                json.loads(line)
                for line in cfg.trace.path.read_text(encoding="utf-8").splitlines()
            ]
            assert traces[2]["reply_sent"] is False
            assert traces[2]["error"] and "upstream boom" in traces[2]["error"]
            assert traces[3]["reply_sent"] is False
            assert traces[3]["error"] and "upstream boom" in traces[3]["error"]
            assert traces[4]["reply_sent"] is False
            assert traces[4]["error"] and "upstream boom" in traces[4]["error"]
    finally:
        await sdk_client.close()
        await llm_http.aclose()


async def test_bot_stickers_mixed_standalone_and_probability_gate(
    tmp_path: Path,
) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "default.md").write_text("你是测试机器人。", encoding="utf-8")

    replies = iter(
        ["嘿嘿不好意思啦\n&&害羞脸红&&", "嗯嗯知道啦\n&&害羞脸红&&", "&&害羞脸红&&"]
    )
    seen_system_prompts: list[str] = []

    def llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_system_prompts.append(body["messages"][0]["content"])
        return httpx.Response(200, json=_chat_completion_json(content=next(replies)))

    cfg = AppConfig(
        db=DatabaseConfig(path=tmp_path / "bot.db"),
        napcat=NapCatConfig(segmented_reply=SegmentedReplyConfig(enable=False)),
        vision=VisionConfig(enabled=False),
        jev=JevConfig(enabled=False),
        llm=LLMConfig(api_key="sk-test", model="gpt-4o", max_retries=1),
        gate=GateConfig(private_debounce_sec=0.0),
        session=SessionConfig(prompts_dir=prompts_dir),
        trace=TraceConfig(path=tmp_path / "traces.jsonl"),
        stickers=StickerConfig(
            enabled=True,
            storage_dir=tmp_path / "stickers",
            send_probability=1.0,
            jev_select_enabled=False,
            cooldown_seconds=0,
            min_similarity=0.1,
        ),
    )
    llm_client, llm_http, sdk_client = _make_llm_client(cfg.llm, llm_handler)

    async def _fast_sleep(_sec: float) -> None:
        await asyncio.sleep(0)

    sent_calls: list[tuple[str, list[Any]]] = []

    try:
        async with SpectraBot(
            cfg,
            llm_client=llm_client,
            sleep_fn=_fast_sleep,
            rand_fn=lambda: 0.5,
        ) as bot:
            assert bot.adapter is not None and bot.sticker_store is not None
            img_buf = io.BytesIO()
            Image.new("RGB", (16, 16), (255, 180, 200)).save(img_buf, format="PNG")
            rec, status = await bot.sticker_store.add_sticker_bytes(
                img_buf.getvalue(),
                description="害羞脸红捂脸",
                emotion_tags=["害羞"],
                use_vlm=False,
            )
            assert status == "added" and rec is not None

            async def _fake_send_reply(text: str, **kwargs: Any) -> int:
                sent_calls.append((text, list(kwargs.get("stickers", ()))))
                return len(sent_calls)

            bot.adapter.send_reply = _fake_send_reply  # type: ignore[method-assign]
            waiter = _TraceWaiter(bot)

            async def _send_dm(mid: int, text: str) -> None:
                assert bot.adapter is not None
                await bot.adapter.handle_event(
                    {
                        "post_type": "message",
                        "message_type": "private",
                        "self_id": 99999,
                        "user_id": 30001,
                        "message_id": mid,
                        "time": 1700003000 + mid * 10,
                        "sender": {"nickname": "小美"},
                        "message": [{"type": "text", "data": {"text": text}}],
                    }
                )

            # Turn 1: send_probability=1.0 -> text + sticker both sent.
            await _send_dm(1, "夸你一句")
            await waiter.wait_count(1)
            assert "表情包使用指南" in seen_system_prompts[0]
            assert sent_calls[0][0] == "嘿嘿不好意思啦"
            assert len(sent_calls[0][1]) == 1
            assert sent_calls[0][1][0].file_uri.startswith("base64://")

            # Turn 2 & 3: send_probability=0.0 skips mixed but keeps standalone!
            cfg.stickers.send_probability = 0.0
            await _send_dm(2, "再夸一句")
            await waiter.wait_count(2)
            assert sent_calls[1] == ("嗯嗯知道啦", [])

            await _send_dm(3, "发个表情")
            await waiter.wait_count(3)
            assert sent_calls[2][0] == ""
            assert len(sent_calls[2][1]) == 1

            refreshed = await bot.sticker_store.get_sticker(rec.id)
            assert refreshed is not None and refreshed.use_count == 2
    finally:
        await sdk_client.close()
        await llm_http.aclose()
