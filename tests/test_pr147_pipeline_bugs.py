"""Unit & integration tests for PR #147 pipeline & Anthropic protocol fixes."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from tenacity import wait_none

from spectra.anthropic_messages import (
    _convert_assistant_blocks,
    build_anthropic_request,
    is_retryable_anthropic_error,
    is_temperature_unsupported_error,
    is_thinking_unsupported_error,
)
from spectra.bot import (
    SpectraBot,
    _is_speaker_no_reply,
    _resolve_identity_mentions,
)
from spectra.config import (
    AccessConfig,
    AppConfig,
    DatabaseConfig,
    DirectorConfig,
    GateConfig,
    LLMConfig,
    NapCatConfig,
    TraceConfig,
)
from spectra.db import Database
from spectra.director import (
    DirectorDecision,
    DirectorMessageUpdate,
    DirectorResult,
    ReplyBrief,
    _as_int,
)
from spectra.gate import GateDecision
from spectra.llm import AnthropicHTTPError, LLMClient, LLMClientPool
from spectra.messages import MessageStore
from spectra.model_transport import ModelHttpTransport, RetryPolicy
from spectra.napcat import GroupRecallEvent, InboundMessage
from spectra.poke import POKE_OUTBOUND_ACTION_TEXT
from spectra.topics import _opt_int
from spectra.trace import TraceEntry, TracePayloadStore

# ---------------------------------------------------------------------------
# Shared test doubles
# ---------------------------------------------------------------------------


@dataclass
class _FakeAdapter:
    sent: list[str] = field(default_factory=list)
    pokes: list[tuple[str | None, str]] = field(default_factory=list)
    is_dry: bool = False
    message_store: MessageStore | None = None

    def is_dry_run(self, _gid: str | None = None) -> bool:
        return self.is_dry

    async def send_reply(self, text: str, **kw: Any) -> int:
        self.sent.append(text)
        if self.message_store is not None:
            return await self.message_store.append_message(
                group_id=kw.get("group_id"),
                user_id=str(kw.get("self_id") or "bot"),
                sender_name="Spectra",
                role="assistant",
                content=text,
                created_at=1_700_000_015,
            )
        return 900 + len(self.sent)

    async def send_poke(
        self, user_id: str, group_id: str | None = None, **_kw: Any
    ) -> bool:
        self.pokes.append((group_id, user_id))
        return True

    async def shutdown(self) -> None:
        return None


class _FakeDirector:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.calls: list[dict[str, Any]] = []

    async def evaluate(self, **kw: Any) -> DirectorResult:
        self.calls.append(kw)
        return self._fn(kw)

    async def close(self) -> None:
        return None


class _FakeSpeakerLLM:
    def __init__(
        self,
        reply: str = "正常回复一下~",
        *,
        critic_verdict: str = "PASS",
        call_poke: bool = False,
        after_poke_hook: Any = None,
    ) -> None:
        self._reply = reply
        self._critic_verdict = critic_verdict
        self._call_poke = call_poke
        self._after_poke_hook = after_poke_hook
        self.run_tool_loop_calls = 0
        self.complete_calls = 0

    async def run_tool_loop(self, messages: Any, **kw: Any) -> Any:
        self.run_tool_loop_calls += 1
        if self._call_poke:
            for spec in kw.get("tools", ()):
                if getattr(spec, "name", "") == "send_poke":
                    await spec.handler(user_id="u1")
        if self._after_poke_hook is not None:
            await self._after_poke_hook()
        return SimpleNamespace(
            content=self._reply,
            steps=1,
            tool_calls=[],
            messages=list(messages),
            usage=SimpleNamespace(input_other=10, input_cached=0, output=5),
            model="fake-speaker",
        )

    async def complete(self, messages: Any, **kw: Any) -> Any:
        self.complete_calls += 1
        payload = json.dumps({"verdict": self._critic_verdict, "reason": "test"})
        return SimpleNamespace(
            content=payload,
            tool_calls=(),
            reasoning_content=None,
            model="fake-critic",
            finish_reason="stop",
            usage=SimpleNamespace(input_other=10, input_cached=0, output=5),
        )


def _anthropic_ok_response(
    text: str = "ok", model: str = "claude-test"
) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


# ---------------------------------------------------------------------------
# 1. [P0] gate.proactive_mode == "shadow" in group Director path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_proactive_mode_shadow_blocks_initiation_allows_direct_and_cont(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(
        db=DatabaseConfig(path=tmp_path / "shadow.db"),
        access=AccessConfig(group_whitelist=["g1"]),
        gate=GateConfig(
            proactive_mode="shadow",
            proactive_cooldown_sec=0.0,
            density_limit_enabled=False,
        ),
        director=DirectorConfig(enabled=True, critic_gate_enabled=True),
        trace=TraceConfig(path=tmp_path / "trace.jsonl", capture_payloads=True),
    )
    adapter = _FakeAdapter()
    speaker = _FakeSpeakerLLM(reply="我来插一句")

    def _dir_fn(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        mid = last["id"]
        is_cont = "继续聊" in last["content"]
        return DirectorResult(
            message_updates=[
                DirectorMessageUpdate(
                    msg_id=mid,
                    topic_op="new_topic" if not is_cont else "assign",
                    title="影院测试" if not is_cont else None,
                    topic_id=1 if is_cont else None,
                    addressee="to_self" if is_cont else "open_to_group",
                )
            ],
            decision=DirectorDecision(
                action="reply",
                target_msg_id=mid,
                addressee="to_self" if is_cont else "open_to_group",
                reply_brief=ReplyBrief(intent="react"),
            ),
        )

    director = _FakeDirector(_dir_fn)
    bot = SpectraBot(
        cfg,
        adapter=adapter,  # type: ignore[arg-type]
        llm_client=speaker,  # type: ignore[arg-type]
        director_client=director,  # type: ignore[arg-type]
    )
    async with bot:
        assert bot.message_store is not None
        assert bot.gate is not None
        adapter.message_store = bot.message_store
        # 1) Unmentioned initiation under proactive_mode="shadow":
        #    Director runs, topic CRUD runs, guardrails run, Speaker/Critic skipped,
        #    nothing sent to QQ, trace has shadow=True and skip_reason="shadow_mode".
        m1_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="今晚吃火锅吗",
            created_at=1_700_000_000,
            platform_message_id="pm_1",
        )
        m1 = InboundMessage(
            m1_id,
            "pm_1",
            "bot",
            "g1",
            "u1",
            "Alice",
            "今晚吃火锅吗",
            False,
            False,
            1_700_000_000,
        )
        await bot._process_director_batch("g1", (m1,))

        assert len(director.calls) == 1
        assert speaker.run_tool_loop_calls == 0
        assert speaker.complete_calls == 0
        assert adapter.sent == []

        traces = [
            json.loads(line)
            for line in (tmp_path / "trace.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(traces) == 1
        assert traces[0]["shadow"] is True
        assert traces[0]["should_reply"] is False
        assert traces[0]["reason"] == "shadow_mode"
        assert traces[0]["skip_reason"] == "shadow_mode"

        # 2) Direct @mention under shadow mode -> allowed through Speaker & sent!
        m2_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="@Spectra 你吃火锅吗",
            created_at=1_700_000_010,
            platform_message_id="pm_2",
        )
        m2 = InboundMessage(
            m2_id,
            "pm_2",
            "bot",
            "g1",
            "u1",
            "Alice",
            "@Spectra 你吃火锅吗",
            True,
            False,
            1_700_000_010,
        )
        await bot._process_director_batch("g1", (m2,))

        assert speaker.run_tool_loop_calls == 1
        assert len(adapter.sent) == 1

        # 3) Continuation from same user right after bot reply -> allowed!
        m3_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="继续聊火锅锅底",
            created_at=1_700_000_020,
            platform_message_id="pm_3",
        )
        m3 = InboundMessage(
            m3_id,
            "pm_3",
            "bot",
            "g1",
            "u1",
            "Alice",
            "继续聊火锅锅底",
            False,
            False,
            1_700_000_020,
        )
        await bot._process_director_batch("g1", (m3,))

        assert speaker.run_tool_loop_calls == 2
        assert len(adapter.sent) == 2

        # 4) proactive_mode="off" still blocks upfront with filtered_proactive_off.
        cfg.gate.proactive_mode = "off"
        m4_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="明天天气不错",
            created_at=1_700_000_030,
            platform_message_id="pm_4",
        )
        m4 = InboundMessage(
            m4_id,
            "pm_4",
            "bot",
            "g1",
            "u2",
            "Bob",
            "明天天气不错",
            False,
            False,
            1_700_000_030,
        )
        await bot._process_director_batch("g1", (m4,))
        assert speaker.run_tool_loop_calls == 2
        traces_after = [
            json.loads(line)
            for line in (tmp_path / "trace.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert traces_after[-1]["skip_reason"] == "filtered_proactive_off"
        assert traces_after[-1]["shadow"] is False


# ---------------------------------------------------------------------------
# 2. [P1-A] det_replied_to_target strictly after_id=up_to_id
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1a_det_replied_to_target_ignores_same_batch_and_catches_after_batch(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(
        db=DatabaseConfig(path=tmp_path / "det.db"),
        access=AccessConfig(group_whitelist=["g1"]),
        director=DirectorConfig(enabled=True, critic_gate_enabled=False),
        trace=TraceConfig(path=tmp_path / "trace.jsonl", capture_payloads=True),
    )
    adapter = _FakeAdapter()
    speaker = _FakeSpeakerLLM(reply="选 C 没错")
    bot = SpectraBot(cfg, adapter=adapter, llm_client=speaker)  # type: ignore[arg-type]
    async with bot:
        assert bot.message_store is not None
        t1 = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="这题选啥",
            created_at=1_700_000_000,
            platform_message_id="pm_1",
        )
        q1 = await bot.message_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="我觉得选 A",
            created_at=1_700_000_001,
            platform_message_id="pm_2",
            reply_to_message_id="pm_1",
        )
        batch_same = (
            InboundMessage(
                t1,
                "pm_1",
                "bot",
                "g1",
                "u1",
                "Alice",
                "这题选啥",
                False,
                False,
                1_700_000_000,
            ),
            InboundMessage(
                q1,
                "pm_2",
                "bot",
                "g1",
                "u2",
                "Bob",
                "我觉得选 A",
                False,
                False,
                1_700_000_001,
                reply_to_message_id="pm_1",
            ),
        )
        dec = GateDecision(
            "group:g1",
            "g1",
            "u1",
            "bot",
            "pm_1",
            batch_same,
            False,
            True,
            False,
            "default",
            "director_reply",
        )
        dir_res = DirectorResult(
            [],
            DirectorDecision(
                action="reply", target_msg_id=t1, addressee="open_to_group"
            ),
        )
        sent = await bot._handle_trigger_locked(
            dec,
            director_ctx={
                "dir_res": dir_res,
                "target_msg": batch_same[0],
                "should_quote": False,
                "reply_kind": "initiation",
                "director_payload": {},
            },
        )
        assert sent is True
        assert len(adapter.sent) == 1

        # Now a reply arriving strictly AFTER up_to_id cancels deterministically.
        await bot.message_store.append_message(
            group_id="g1",
            user_id="u3",
            sender_name="Carol",
            role="user",
            content="其实是选 B",
            created_at=1_700_000_005,
            platform_message_id="pm_3",
            reply_to_message_id="pm_1",
        )
        sent_after = await bot._handle_trigger_locked(
            dec,
            director_ctx={
                "dir_res": dir_res,
                "target_msg": batch_same[0],
                "should_quote": False,
                "reply_kind": "initiation",
                "director_payload": {},
            },
        )
        assert sent_after is False
        assert len(adapter.sent) == 1


# ---------------------------------------------------------------------------
# 3. [P1-B] _resolve_identity_mentions strips [回复 ...] and @other(qq)
# ---------------------------------------------------------------------------


def test_p1b_resolve_identity_mentions_strips_reply_header_and_at_other() -> None:
    # Quoted header containing bot_name must NOT trigger mentions_bot_name.
    mb, others = _resolve_identity_mentions(
        "[回复 Spectra: 刚才那句] 哈哈确实",
        starts_with_at_other=False,
        is_mentioned_bot=False,
        bot_name="Spectra",
        bot_aliases=["小星"],
        active_other_members=["Alice"],
        self_id="99999",
    )
    assert mb is False
    assert others == []

    # @other(qq) whose nickname contains bot alias must NOT trigger mentions_bot_name,
    # while active_other_members MUST still be detected in non-leading @other(qq)!
    mb2, others2 = _resolve_identity_mentions(
        "喊一下 @小星团(10002) 来打排位",
        starts_with_at_other=False,
        is_mentioned_bot=False,
        bot_name="Spectra",
        bot_aliases=["小星"],
        active_other_members=["小星团", "Alice"],
        self_id="99999",
    )
    assert mb2 is False
    assert others2 == ["小星团"]

    mb2b, others2b = _resolve_identity_mentions(
        "喊一下 @Alice(10002) 来打排位",
        starts_with_at_other=False,
        is_mentioned_bot=False,
        bot_name="小星",
        bot_aliases=["星团"],
        active_other_members=["Alice", "小星团"],
        self_id="99999",
    )
    assert mb2b is False
    assert others2b == ["Alice"]

    # Genuine mention in body after quote header still matches.
    mb3, _ = _resolve_identity_mentions(
        "[回复 Alice: 怎么了] 小星 帮我看看这个",
        starts_with_at_other=False,
        is_mentioned_bot=False,
        bot_name="Spectra",
        bot_aliases=["小星"],
        active_other_members=["Alice"],
        self_id="99999",
    )
    assert mb3 is True

    # @Bot(self_id) is preserved when self_id matches.
    mb4, _ = _resolve_identity_mentions(
        "[回复 Alice: 看看] @Spectra(99999) 你觉得呢",
        starts_with_at_other=False,
        is_mentioned_bot=False,
        bot_name="Spectra",
        bot_aliases=[],
        active_other_members=["Alice"],
        self_id="99999",
    )
    assert mb4 is True


# ---------------------------------------------------------------------------
# 4. [P1-D] Anthropic thinking / temperature / extra_body & HTTP 200 retry
# ---------------------------------------------------------------------------


def test_p1d_reasoning_effort_override_adaptive_temp_and_convert_assistant_blocks() -> (
    None
):
    # ① Explicit reasoning_effort_override="none"/"minimal" clears extra_body
    #    thinking/output_config, does NOT inflate max_tokens, AND strips historical
    #    thinking/redacted_thinking blocks from assistant messages.
    hist_messages = [
        {"role": "user", "content": "prev"},
        {
            "role": "assistant",
            "content": "prev answer",
            "_anthropic_content": [
                {"type": "thinking", "thinking": "secret", "signature": "sig1"},
                {"type": "redacted_thinking", "data": "blob"},
                {"type": "text", "text": "prev answer"},
            ],
        },
        {"role": "user", "content": "hi"},
    ]
    for effort in ("none", "minimal"):
        payload = build_anthropic_request(
            model="claude-sonnet-4-5",
            messages=hist_messages,
            max_tokens=1024,
            temperature=0.6,
            reasoning_effort=effort,
            reasoning_effort_overridden=True,
            extra_body={
                "thinking": {"type": "enabled", "budget_tokens": 8192},
                "output_config": {"effort": "high"},
            },
            prompt_cache=False,
        )
        assert "thinking" not in payload
        assert "output_config" not in payload
        assert payload["max_tokens"] == 1024
        assert payload["temperature"] == 0.6
        assistant_blocks = payload["messages"][1]["content"]
        assert [b["type"] for b in assistant_blocks] == ["text"]

    # ② extra_body thinking: {"type": "adaptive"} strips temperature.
    adaptive = build_anthropic_request(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=1024,
        temperature=0.7,
        extra_body={"thinking": {"type": "adaptive"}, "temperature": 0.9},
        prompt_cache=False,
    )
    assert adaptive["thinking"] == {"type": "adaptive"}
    assert "temperature" not in adaptive

    # ③ Separate error classifiers for thinking vs temperature.
    assert is_thinking_unsupported_error(400, "thinking budget unsupported") is True
    assert is_thinking_unsupported_error(400, "temperature is not supported") is False
    assert is_temperature_unsupported_error(400, "temperature is not supported") is True
    assert is_temperature_unsupported_error(400, "thinking is not supported") is False

    # ④ _convert_assistant_blocks strips thinking blocks when disable_thinking=True.
    assistant_msg = {
        "role": "assistant",
        "content": "answer",
        "_anthropic_content": [
            {"type": "thinking", "thinking": "secret", "signature": "sig1"},
            {"type": "redacted_thinking", "data": "blob"},
            {"type": "text", "text": "answer"},
        ],
    }
    kept = _convert_assistant_blocks(
        assistant_msg, has_tools=False, disable_thinking=False
    )
    assert [b["type"] for b in kept] == ["thinking", "redacted_thinking", "text"]
    stripped = _convert_assistant_blocks(
        assistant_msg, has_tools=False, disable_thinking=True
    )
    assert [b["type"] for b in stripped] == ["text"]

    # Also test list-content fallback branch.
    assistant_list = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "t"},
            {"type": "redacted_thinking", "data": "r"},
            {"type": "text", "text": "hello"},
        ],
    }
    stripped_list = _convert_assistant_blocks(
        assistant_list, has_tools=False, disable_thinking=True
    )
    assert [b["type"] for b in stripped_list] == ["text"]


@pytest.mark.asyncio
async def test_p1d_per_model_thinking_and_temperature_isolation_and_hot_reload() -> (
    None
):
    seen_payloads: list[dict[str, Any]] = []
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        model = body["model"]
        # First call: primary fails with 503 so we fall back to fallback_model.
        if call_idx == 1 and model == "claude-primary":
            return httpx.Response(503, text="upstream busy")
        # Fallback model rejects thinking with 400.
        if model == "claude-fallback" and "thinking" in body:
            return httpx.Response(400, text="thinking is not supported for this model")
        # Temperature-only rejection on temp-model.
        if model == "claude-no-temp" and "temperature" in body:
            return httpx.Response(400, text="temperature parameter is not supported")
        return httpx.Response(200, json=_anthropic_ok_response("ok", model=model))

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    transport = ModelHttpTransport(http_client=mock_http)
    cfg = LLMConfig(
        base_url="https://api.anthropic.com",
        api_key="sk-test",
        model="claude-primary",
        fallback_model="claude-fallback",
        api_format="anthropic",
        default_effort="low",
        default_temperature=0.7,
        max_retries=1,
    )
    client = LLMClient(cfg, http_transport=transport, retry_wait=wait_none())
    try:
        # Turn 1: primary 503 -> fallback 400 (thinking) -> retry without thinking.
        resp1 = await client.complete([{"role": "user", "content": "hi"}])
        assert resp1.content == "ok"
        assert "claude-fallback" in client._anthropic_thinking_unsupported_models
        assert "claude-primary" not in client._anthropic_thinking_unsupported_models

        # Turn 2: primary still sends thinking!
        resp2 = await client.complete([{"role": "user", "content": "hi again"}])
        assert resp2.content == "ok"
        assert seen_payloads[-1]["model"] == "claude-primary"
        assert "thinking" in seen_payloads[-1]

        # Temperature-only 400 disables ONLY temperature, not thinking.
        client._config.model = "claude-no-temp"
        client._config.default_effort = ""
        resp3 = await client.complete(
            [{"role": "user", "content": "temp test"}], temperature=0.5
        )
        assert resp3.content == "ok"
        assert "claude-no-temp" in client._anthropic_temperature_unsupported_models
        assert "claude-no-temp" not in client._anthropic_thinking_unsupported_models

        # Hot reload via LLMClientPool.update_config clears compat caches.
        pool = LLMClientPool(cfg, base_client=client)
        await pool.update_config(cfg)
        assert not client._anthropic_thinking_unsupported_models
        assert not client._anthropic_temperature_unsupported_models

        # Historical thinking blocks alone (no top-level thinking param) on a
        # non-thinking model still trigger 400 fallback & strip history blocks.
        seen_hist: list[dict[str, Any]] = []

        def hist_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_hist.append(body)
            has_hist_th = any(
                b.get("type") in ("thinking", "redacted_thinking")
                for m in body.get("messages", [])
                if m.get("role") == "assistant"
                for b in m.get("content", [])
            )
            if has_hist_th:
                return httpx.Response(400, text="thinking blocks not supported")
            return httpx.Response(
                200, json=_anthropic_ok_response("ok-hist", model=body["model"])
            )

        hist_http = httpx.AsyncClient(transport=httpx.MockTransport(hist_handler))
        hist_transport = ModelHttpTransport(http_client=hist_http)
        hist_cfg = LLMConfig(
            base_url="https://api.anthropic.com",
            api_key="sk-test",
            model="claude-no-thinking",
            api_format="anthropic",
            default_effort="",
            max_retries=1,
        )
        hist_client = LLMClient(
            hist_cfg, http_transport=hist_transport, retry_wait=wait_none()
        )
        try:
            resp_h = await hist_client.complete(
                [
                    {"role": "user", "content": "q1"},
                    {
                        "role": "assistant",
                        "content": "a1",
                        "_anthropic_content": [
                            {"type": "thinking", "thinking": "t", "signature": "s"},
                            {"type": "text", "text": "a1"},
                        ],
                    },
                    {"role": "user", "content": "q2"},
                ]
            )
            assert resp_h.content == "ok-hist"
            assert len(seen_hist) == 2
            assert (
                "claude-no-thinking"
                in hist_client._anthropic_thinking_unsupported_models
            )
            retry_blocks = seen_hist[1]["messages"][1]["content"]
            assert [b["type"] for b in retry_blocks] == ["text"]
        finally:
            await hist_client.close()
            await hist_http.aclose()
    finally:
        await client.close()
        await mock_http.aclose()


@pytest.mark.asyncio
async def test_p1d_http_200_anthropic_error_body_retries_transient_errors() -> None:
    assert is_retryable_anthropic_error("overloaded_error: Overloaded") is True
    assert is_retryable_anthropic_error("rate_limit_error: Slow down") is True
    assert is_retryable_anthropic_error("api_error: Internal error") is True
    assert is_retryable_anthropic_error("invalid_request_error: bad param") is False
    assert (
        is_retryable_anthropic_error("invalid_request_error: bad api_error_code field")
        is False
    )

    # 1) LLMClient retries HTTP 200 overloaded_error and succeeds on attempt 2.
    attempts = 0

    def handler_retry(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                200,
                json={
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "Overloaded"},
                },
            )
        return httpx.Response(200, json=_anthropic_ok_response("recovered"))

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler_retry))
    transport = ModelHttpTransport(http_client=mock_http)
    cfg = LLMConfig(
        base_url="https://api.anthropic.com",
        api_key="sk-test",
        model="claude-primary",
        api_format="anthropic",
        max_retries=3,
    )
    client = LLMClient(cfg, http_transport=transport, retry_wait=wait_none())
    try:
        resp = await client.complete([{"role": "user", "content": "hi"}])
        assert resp.content == "recovered"
        assert attempts == 2
    finally:
        await client.close()
        await mock_http.aclose()

    # 2) Non-retryable HTTP 200 invalid_request_error does NOT retry.
    bad_attempts = 0

    def handler_non_retryable(request: httpx.Request) -> httpx.Response:
        nonlocal bad_attempts
        bad_attempts += 1
        return httpx.Response(
            200,
            json={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "bad field"},
            },
        )

    mock_http2 = httpx.AsyncClient(transport=httpx.MockTransport(handler_non_retryable))
    transport2 = ModelHttpTransport(http_client=mock_http2)
    client2 = LLMClient(cfg, http_transport=transport2, retry_wait=wait_none())
    try:
        with pytest.raises(AnthropicHTTPError):
            await client2.complete([{"role": "user", "content": "hi"}])
        assert bad_attempts == 1
    finally:
        await client2.close()
        await mock_http2.aclose()

    # 3) ModelHttpTransport with max_retries > 0 also retries HTTP 200 rate_limit_error.
    tr_attempts = 0

    def handler_tr(request: httpx.Request) -> httpx.Response:
        nonlocal tr_attempts
        tr_attempts += 1
        if tr_attempts == 1:
            return httpx.Response(
                200,
                json={
                    "type": "error",
                    "error": {"type": "rate_limit_error", "message": "429 in 200"},
                },
            )
        return httpx.Response(200, json=_anthropic_ok_response("ok"))

    mock_http3 = httpx.AsyncClient(transport=httpx.MockTransport(handler_tr))
    transport3 = ModelHttpTransport(http_client=mock_http3)
    try:
        res = await transport3.post_json(
            "https://api.anthropic.com/v1/messages",
            {"model": "claude-test", "messages": []},
            {"Content-Type": "application/json"},
            timeout_sec=5.0,
            scene="llm",
            protocol="anthropic_messages",
            retry_policy=RetryPolicy(max_retries=2, wait=wait_none()),
        )
        assert res.ok is True
        assert tr_attempts == 2
    finally:
        await transport3.aclose()
        await mock_http3.aclose()


# ---------------------------------------------------------------------------
# 5. [P1-E] Runtime / state consistency fixes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1e1_director_wait_recall_rearms_timer_no_orphan(tmp_path: Path) -> None:
    cfg = AppConfig(
        db=DatabaseConfig(path=tmp_path / "wait.db"),
        access=AccessConfig(group_whitelist=["g1"]),
        director=DirectorConfig(
            enabled=True,
            natural_batch_debounce_sec=0.05,
            slow_debounce_sec=0.05,
            slow_max_wait_sec=0.05,
        ),
        trace=TraceConfig(path=tmp_path / "trace.jsonl"),
    )
    processed_batches: list[tuple[int, ...]] = []

    def _dir_fn(kw: dict[str, Any]) -> DirectorResult:
        ids = tuple(m["id"] for m in kw["pending_messages"])
        processed_batches.append(ids)
        return DirectorResult([], DirectorDecision(action="ignore"))

    bot = SpectraBot(
        cfg,
        adapter=_FakeAdapter(),  # type: ignore[arg-type]
        llm_client=_FakeSpeakerLLM(),  # type: ignore[arg-type]
        director_client=_FakeDirector(_dir_fn),  # type: ignore[arg-type]
    )
    bot._director_wait_timeout_sec = 0.02
    async with bot:
        assert bot.message_store is not None
        m1_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="等我发图",
            created_at=1_700_000_000,
            platform_message_id="pm_1",
        )
        m2_id = await bot.message_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="撤回消息",
            created_at=1_700_000_001,
            platform_message_id="pm_2",
        )
        m1 = InboundMessage(
            m1_id,
            "pm_1",
            "bot",
            "g1",
            "u1",
            "Alice",
            "等我发图",
            False,
            False,
            1_700_000_000,
        )
        m2 = InboundMessage(
            m2_id,
            "pm_2",
            "bot",
            "g1",
            "u2",
            "Bob",
            "撤回消息",
            False,
            False,
            1_700_000_001,
        )

        # Hold m1 as a director_wait batch.
        bot._hold_director_wait_batch("g1", (m1,))
        # m2 arrives -> cancels held_wait_timer and enters queue.
        await bot._submit_director_group_message(m2)
        assert bot._director_states["g1"].held_wait_timer is None

        # Immediately recall m2 before debounce finishes -> queue becomes empty!
        await bot._handle_group_recall(
            GroupRecallEvent(
                group_id="g1",
                user_id="u2",
                operator_id="u2",
                self_id="bot",
                message_id="pm_2",
                timestamp=1_700_000_002,
            )
        )
        # Timer MUST be re-armed and eventually flush held_batch (m1).
        for _ in range(40):
            if processed_batches:
                break
            await asyncio.sleep(0.01)
        assert processed_batches == [(m1_id,)]
        assert (
            not bot._director_states.get("g1")
            or not bot._director_states["g1"].held_batch
        )


@pytest.mark.asyncio
async def test_p1e2_startup_backfill_filters_proactive_and_hydrates_density(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "hydrate.db"
    wall_now = 1_700_001_000.0
    db = Database(db_path)
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        tp_store = TracePayloadStore(db)
        await tp_store.init()

        async def _add_reply(
            content: str,
            offset_sec: int,
            *,
            reason: str | None = None,
            reply_kind: str | None = None,
            batch_mentioned: bool = False,
        ) -> int:
            mid = await msg_store.append_message(
                group_id="g1",
                user_id="bot",
                sender_name="Spectra",
                role="assistant",
                content=content,
                created_at=int(wall_now - offset_sec),
            )
            if reason is not None:
                entry = TraceEntry(
                    timestamp="2026-01-01T00:00:00Z",
                    session_key="group:g1",
                    group_id="g1",
                    user_id="u1",
                    batch_size=1,
                    batch_db_ids=[mid],
                    batch_mentioned=batch_mentioned,
                    should_reply=True,
                    shadow=False,
                    reason=reason,
                    effort="default",
                    decision_latency_ms=1.0,
                    reply_sent=True,
                    reply_db_id=mid,
                    source="director",
                )
                await tp_store.save_payload(
                    entry,
                    {
                        "gate": {"reply_kind": reply_kind},
                        "director": {"reply_kind": reply_kind},
                    },
                )
            return mid

        # 1) Real initiation (counts in hourly proactive + density)
        await _add_reply(
            "主动插话", 120, reason="director_reply", reply_kind="initiation"
        )
        # 2) Direct mention (excluded from proactive, counts in density)
        await _add_reply(
            "被@回复",
            90,
            reason="director_mentioned",
            reply_kind="mentioned",
            batch_mentioned=True,
        )
        # 3) Continuation (excluded from proactive, counts in density)
        await _add_reply(
            "继续接话", 60, reason="director_reply", reply_kind="continuation"
        )
        # 4) Bedtime goodnight (excluded from proactive)
        await _add_reply("晚安啦", 500, reason="bedtime_goodnight", reply_kind=None)
        # 5) Poke-only outbound text (excluded from proactive)
        await _add_reply(
            POKE_OUTBOUND_ACTION_TEXT,
            40,
            reason="director_reply",
            reply_kind="initiation",
        )
    finally:
        await db.close()

    cfg = AppConfig(
        db=DatabaseConfig(path=db_path),
        gate=GateConfig(proactive_max_per_hour=5, density_window_sec=300.0),
    )
    async with SpectraBot(
        cfg,
        adapter=_FakeAdapter(),  # type: ignore[arg-type]
        llm_client=_FakeSpeakerLLM(),  # type: ignore[arg-type]
        wall_clock_fn=lambda: wall_now,
    ) as bot:
        assert bot.gate is not None
        snap = bot.gate.get_group_rate_snapshot("g1")
        assert snap["hourly_used"] == 1
        rhythm = bot.gate.get_group_rhythm("g1")
        # 4 messages within 300s window (120, 90, 60, 40); 500s bedtime is outside 300s.
        assert rhythm["recent_replies_in_window"] == 4

    # Legacy DB without trace_payloads table safely degrades without raising.
    legacy_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_path)
    conn.execute(
        """
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            group_id TEXT,
            user_id TEXT NOT NULL,
            sender_name TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            recalled INTEGER NOT NULL DEFAULT 0,
            is_dry_run INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        "INSERT INTO messages "
        "(group_id, user_id, sender_name, role, content, created_at) "
        "VALUES ('g1', 'bot', 'Spectra', 'assistant', '普通主动', ?)",
        (int(wall_now - 60),),
    )
    conn.execute(
        "INSERT INTO messages "
        "(group_id, user_id, sender_name, role, content, created_at) "
        "VALUES ('g1', 'bot', 'Spectra', 'assistant', ?, ?)",
        (POKE_OUTBOUND_ACTION_TEXT, int(wall_now - 30)),
    )
    conn.commit()
    conn.close()

    legacy_db = Database(legacy_path, read_only=True, immutable=True)
    await legacy_db.connect()
    try:
        legacy_store = MessageStore(legacy_db)
        res = await legacy_store.get_recent_proactive_timestamps_by_group(
            int(wall_now - 3600)
        )
        assert res == {"g1": [wall_now - 60]}
    finally:
        await legacy_db.close()


def test_p1e3_is_speaker_no_reply_trailing_notes_and_no_false_positive() -> None:
    for hit in (
        "[NO_REPLY]",
        "NO_REPLY",
        "[NO_REPLY] 拿不准梗",
        "[NO_REPLY]拿不准梗",
        "**[NO_REPLY]** 拿不准梗",
        "**[NO_REPLY]**拿不准梗",
        "`[NO_REPLY]`（跳过）",
        "[NO_REPLY]: 没必要接",
        "[NO_REPLY]\n群友已经在聊别的了",
        "NO_REPLY\n理由：不熟这个话题",
        "NO_REPLY：拿不准",
    ):
        assert _is_speaker_no_reply(hit) is True, f"expected True for {hit!r}"

    for miss in (
        "",
        "   ",
        "我觉得这里不应该输出 [NO_REPLY] 呀",
        "NO_REPLY 是什么意思？",
        "好的收到啦",
    ):
        assert _is_speaker_no_reply(miss) is False, f"expected False for {miss!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "abort_case",
    [
        "speaker_no_reply",
        "cancelled_critic",
        "cancelled_stale_deterministic",
        "cancelled_recalled",
        "cancelled_group_muted",
    ],
)
async def test_p1e4_send_poke_consistent_accounting_on_aborts(
    tmp_path: Path,
    abort_case: str,
) -> None:
    from spectra.napcat import GroupMutedError

    cfg = AppConfig(
        db=DatabaseConfig(path=tmp_path / f"poke_{abort_case}.db"),
        access=AccessConfig(group_whitelist=["g1"]),
        napcat=NapCatConfig(bot_name="Spectra"),
        director=DirectorConfig(
            enabled=True,
            critic_gate_enabled=(abort_case == "cancelled_critic"),
        ),
        trace=TraceConfig(
            path=tmp_path / f"trace_{abort_case}.jsonl", capture_payloads=True
        ),
    )
    adapter = _FakeAdapter()
    if abort_case == "cancelled_group_muted":

        async def _raise_muted(*_a: Any, **_kw: Any) -> int:
            raise GroupMutedError("g1", 1_700_009_999.0, "muted")

        adapter.send_reply = _raise_muted  # type: ignore[method-assign]
    reply_text = "[NO_REPLY] 跳过" if abort_case == "speaker_no_reply" else "拍拍你呀"
    bot_holder: list[SpectraBot] = []

    async def _recall_mid_turn() -> None:
        if abort_case == "cancelled_recalled" and bot_holder:
            ms = bot_holder[0].message_store
            assert ms is not None
            await ms.mark_message_recalled("pm_1", group_id="g1")

    speaker = _FakeSpeakerLLM(
        reply=reply_text,
        critic_verdict="DROP" if abort_case == "cancelled_critic" else "PASS",
        call_poke=True,
        after_poke_hook=_recall_mid_turn,
    )
    bot = SpectraBot(cfg, adapter=adapter, llm_client=speaker)  # type: ignore[arg-type]
    bot_holder.append(bot)
    async with bot:
        assert bot.message_store is not None
        assert bot.gate is not None
        assert bot.trace_payload_store is not None

        t1 = await bot.message_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="我来啦",
            created_at=1_700_000_000,
            platform_message_id="pm_1",
        )
        if abort_case == "cancelled_stale_deterministic":
            await bot.message_store.append_message(
                group_id="g1",
                user_id="u2",
                sender_name="Bob",
                role="user",
                content="我来接",
                created_at=1_700_000_001,
                platform_message_id="pm_2",
                reply_to_message_id="pm_1",
            )

        msg = InboundMessage(
            t1,
            "pm_1",
            "bot",
            "g1",
            "u1",
            "Alice",
            "我来啦",
            False,
            False,
            1_700_000_000,
        )
        dec = GateDecision(
            "group:g1",
            "g1",
            "u1",
            "bot",
            "pm_1",
            (msg,),
            False,
            True,
            False,
            "default",
            "director_reply",
        )
        dir_res = DirectorResult(
            [],
            DirectorDecision(
                action="reply", target_msg_id=t1, addressee="open_to_group"
            ),
        )
        sent = await bot._handle_trigger_locked(
            dec,
            director_ctx={
                "dir_res": dir_res,
                "target_msg": msg,
                "should_quote": False,
                "reply_kind": "initiation",
                "director_payload": {},
            },
        )
        assert sent is False
        assert adapter.pokes == [("g1", "u1")]

        # Assistant poke action message persisted in DB.
        rows = await bot.message_store.get_group_messages("g1", limit=10)
        poke_rows = [
            r
            for r in rows
            if r.role == "assistant" and r.content == POKE_OUTBOUND_ACTION_TEXT
        ]
        assert len(poke_rows) == 1
        poke_db_id = poke_rows[0].id

        # Gate recorded the group reply with poke_db_id.
        assert bot.gate.get_last_bot_reply_db_id("g1") == poke_db_id

        # Trace has reply_db_id populated and expected skip_reason.
        traces = [
            json.loads(line)
            for line in (tmp_path / f"trace_{abort_case}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert traces[-1]["skip_reason"] == abort_case
        assert traces[-1]["reply_db_id"] == poke_db_id


def test_p1e5_as_int_and_opt_int_handle_hash_prefix_and_unicode_safely() -> None:
    for fn in (_as_int, _opt_int):
        assert fn(101) == 101
        assert fn("101") == 101
        assert fn("#101") == 101
        assert fn(" # 42 ") == 42
        assert fn("-7") == -7
        assert fn("#-7") == -7
        assert fn("²") is None
        assert fn("٣") is None
        assert fn("#abc") is None
        assert fn("--1") is None
        assert fn("") is None
        assert fn("#") is None
        assert fn(True) is None
        assert fn(None) is None
