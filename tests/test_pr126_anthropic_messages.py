"""Tests for PR #126: native Anthropic /v1/messages protocol, prompt cache,
accurate token accounting, config/pool isolation, and WebUI /test probe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from spectra.anthropic_messages import (
    ANTHROPIC_API_VERSION,
    build_anthropic_request,
    is_thinking_unsupported_error,
    parse_anthropic_usage,
    resolve_anthropic_messages_url,
)
from spectra.config import (
    HOT_RELOAD_LLM_FIELDS,
    AppConfig,
    LLMConfig,
    ModelPresetConfig,
    config_change_requires_restart,
    save_config,
)
from spectra.db import Database
from spectra.llm import (
    AnthropicHTTPError,
    LLMClient,
    LLMClientPool,
    LLMResponse,
    ToolSpec,
    _extract_usage,
    _llm_config_signature,
    sanitize_messages,
)
from spectra.model_transport import ModelCallEvent, ModelHttpTransport, model_call_scope
from spectra.usage import UsageRecord, UsageStore
from spectra.webui import create_webui_app

# ---------------------------------------------------------------------------
# 1. URL resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://api.anthropic.com", "https://api.anthropic.com/v1/messages"),
        ("https://api.anthropic.com/", "https://api.anthropic.com/v1/messages"),
        ("https://api-slb.micuapi.ai/v1", "https://api-slb.micuapi.ai/v1/messages"),
        ("https://api-slb.micuapi.ai/v1/", "https://api-slb.micuapi.ai/v1/messages"),
        (
            "https://api-slb.micuapi.ai/v1/messages",
            "https://api-slb.micuapi.ai/v1/messages",
        ),
        (
            "https://api-slb.micuapi.ai/v1/messages/",
            "https://api-slb.micuapi.ai/v1/messages",
        ),
        (
            "https://relay.example.com/claude",
            "https://relay.example.com/claude/v1/messages",
        ),
        (
            "https://relay.example.com/claude/v2beta1",
            "https://relay.example.com/claude/v2beta1/messages",
        ),
        ("", ""),
    ],
)
def test_resolve_anthropic_messages_url(raw: str, expected: str) -> None:
    resolved = resolve_anthropic_messages_url(raw)
    assert resolved == expected
    assert "/v1/v1/" not in resolved


# ---------------------------------------------------------------------------
# 2. Message normalization, thinking signature replay, empty tools flattening
# ---------------------------------------------------------------------------


def test_build_anthropic_request_message_normalization() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Sys part 1"},
        {"role": "system", "content": "Sys part 2"},
        {"role": "user", "content": "First user"},
        {"role": "user", "content": "Second user"},
        {"role": "system", "content": "Mid-stream system note"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search", "arguments": '{"q": "cat"}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "weather", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "cat result"},
        {"role": "tool", "tool_call_id": "call_2", "content": "sunny"},
        {"role": "user", "content": "Follow-up text after tools"},
    ]
    tools = [
        ToolSpec(
            name="search",
            description="Search web",
            parameters={"type": "object", "properties": {"q": {"type": "string"}}},
            handler=lambda q: q,
        ),
        ToolSpec(
            name="weather",
            description="Get weather",
            parameters={},
            handler=lambda: "sunny",
        ),
    ]

    payload = build_anthropic_request(
        model="claude-sonnet-4-5",
        messages=messages,
        tools=tools,
        prompt_cache=False,
    )

    # Top-level system merges only leading system messages
    assert payload["system"] == [
        {"type": "text", "text": "Sys part 1"},
        {"type": "text", "text": "Sys part 2"},
    ]

    # Adjacent user + mid-stream system merged into one user turn
    assert payload["messages"][0]["role"] == "user"
    assert [b["text"] for b in payload["messages"][0]["content"]] == [
        "First user",
        "Second user",
        "Mid-stream system note",
    ]

    # Assistant has two tool_use blocks
    assert payload["messages"][1]["role"] == "assistant"
    assert [b["type"] for b in payload["messages"][1]["content"]] == [
        "tool_use",
        "tool_use",
    ]

    # Consecutive tool messages + following user text merged into single user turn
    # with tool_result blocks strictly BEFORE text blocks
    last_user = payload["messages"][2]
    assert last_user["role"] == "user"
    assert [b["type"] for b in last_user["content"]] == [
        "tool_result",
        "tool_result",
        "text",
    ]
    assert last_user["content"][0]["tool_use_id"] == "call_1"
    assert last_user["content"][1]["tool_use_id"] == "call_2"
    assert last_user["content"][2]["text"] == "Follow-up text after tools"

    # Empty tool schema gets default object properties
    assert payload["tools"][1]["input_schema"] == {"type": "object", "properties": {}}
    assert payload["tool_choice"] == {"type": "auto"}


def test_build_anthropic_preserves_empty_thinking_and_filters_tool_use() -> None:
    raw_blocks = [
        {"type": "thinking", "thinking": "", "signature": "sig_empty_think_123"},
        {"type": "redacted_thinking", "data": "opaque_blob"},
        {"type": "text", "text": ""},
        {"type": "tool_use", "id": "toolu_keep", "name": "ping", "input": {}},
        {"type": "tool_use", "id": "toolu_pruned", "name": "orphan", "input": {}},
    ]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "toolu_keep",
                    "type": "function",
                    "function": {"name": "ping", "arguments": "{}"},
                }
            ],
            "_anthropic_content": raw_blocks,
        },
        {"role": "tool", "tool_call_id": "toolu_keep", "content": "pong"},
    ]
    tool = ToolSpec(name="ping", description="p", parameters={}, handler=lambda: "pong")
    payload = build_anthropic_request(
        model="claude-opus-4-6",
        messages=messages,
        tools=[tool],
        prompt_cache=False,
    )
    assistant_blocks = payload["messages"][1]["content"]
    assert assistant_blocks == [
        {"type": "thinking", "thinking": "", "signature": "sig_empty_think_123"},
        {"type": "redacted_thinking", "data": "opaque_blob"},
        {"type": "tool_use", "id": "toolu_keep", "name": "ping", "input": {}},
    ]


def test_sanitize_messages_strips_internal_keys_for_openai() -> None:
    msgs = [
        {"role": "user", "content": "hello", "_internal": 1},
        {
            "role": "assistant",
            "content": "world",
            "_anthropic_content": [
                {"type": "thinking", "thinking": "x", "signature": "s"}
            ],
        },
    ]
    openai_clean = sanitize_messages(msgs, strip_internal_keys=True)
    assert "_internal" not in openai_clean[0]
    assert "_anthropic_content" not in openai_clean[1]

    anthropic_clean = sanitize_messages(msgs, strip_internal_keys=False)
    assert "_anthropic_content" in anthropic_clean[1]


def test_build_anthropic_request_flattens_tool_history_when_tools_empty() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "find sticker"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "search_stickers", "arguments": '{"q":"cat"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "found #42"},
        {"role": "user", "content": "summarize"},
    ]
    payload = build_anthropic_request(
        model="claude-sonnet-4-5",
        messages=messages,
        tools=[],
        prompt_cache=False,
    )
    assert "tools" not in payload
    assert "tool_choice" not in payload
    for m in payload["messages"]:
        for b in m["content"]:
            assert b["type"] not in ("tool_use", "tool_result")
    assert "search_stickers" in payload["messages"][1]["content"][0]["text"]
    assert "found #42" in payload["messages"][2]["content"][0]["text"]


def test_build_anthropic_request_boundary_guards() -> None:
    # Leading assistant and trailing assistant both guarded with user messages
    payload = build_anthropic_request(
        model="claude-sonnet-4-5",
        messages=[{"role": "assistant", "content": "prefill"}],
        prompt_cache=False,
    )
    assert payload["messages"][0]["role"] == "user"
    assert payload["messages"][1]["role"] == "assistant"
    assert payload["messages"][-1]["role"] == "user"


# ---------------------------------------------------------------------------
# 3. Dual-breakpoint Prompt Cache
# ---------------------------------------------------------------------------


def test_prompt_cache_dual_breakpoints_normal_turn_never_marks_final_user() -> None:
    messages = [
        {"role": "system", "content": "Persona prompt"},
        {"role": "user", "content": "old user"},
        {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "dynamic final user with current time"},
    ]
    payload = build_anthropic_request(
        model="claude-sonnet-4-5",
        messages=messages,
        prompt_cache=True,
    )
    assert payload["system"][-1]["cache_control"] == {"type": "ephemeral"}
    # Breakpoint 2 on assistant before final user
    assert payload["messages"][1]["role"] == "assistant"
    assert payload["messages"][1]["content"][-1]["cache_control"] == {
        "type": "ephemeral"
    }
    # NEVER on final dynamic user message
    assert "cache_control" not in payload["messages"][-1]["content"][-1]


def test_prompt_cache_dual_breakpoints_tool_loop_marks_last_tool_result() -> None:
    tool = ToolSpec(name="lookup", description="d", parameters={}, handler=lambda: "ok")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "ask"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "result 1"},
    ]
    payload = build_anthropic_request(
        model="claude-sonnet-4-5",
        messages=messages,
        tools=[tool],
        prompt_cache=True,
    )
    assert payload["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert payload["messages"][-1]["content"][-1]["type"] == "tool_result"
    assert payload["messages"][-1]["content"][-1]["cache_control"] == {
        "type": "ephemeral"
    }


# ---------------------------------------------------------------------------
# 4. reasoning_effort mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("effort", "expected_thinking", "expected_max_tokens", "keep_temp"),
    [
        ("", None, 2048, True),
        ("none", {"type": "disabled"}, 2048, True),
        ("minimal", {"type": "disabled"}, 2048, True),
        ("low", {"type": "enabled", "budget_tokens": 1024}, 2048 + 1024, False),
        ("medium", {"type": "enabled", "budget_tokens": 4096}, 2048 + 4096, False),
        ("high", {"type": "enabled", "budget_tokens": 12288}, 2048 + 12288, False),
    ],
)
def test_reasoning_effort_mapping(
    effort: str,
    expected_thinking: dict[str, Any] | None,
    expected_max_tokens: int,
    keep_temp: bool,
) -> None:
    payload = build_anthropic_request(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=2048,
        temperature=0.7,
        reasoning_effort=effort,
        prompt_cache=False,
    )
    assert payload.get("thinking") == expected_thinking
    assert payload["max_tokens"] == expected_max_tokens
    if keep_temp:
        assert payload.get("temperature") == 0.7
    else:
        assert "temperature" not in payload
        assert payload["max_tokens"] > payload["thinking"]["budget_tokens"]


def test_explicit_extra_body_thinking_respected() -> None:
    payload = build_anthropic_request(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=1000,
        temperature=0.8,
        reasoning_effort="low",
        extra_body={"thinking": {"type": "enabled", "budget_tokens": 2048}},
        prompt_cache=False,
    )
    assert payload["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert payload["max_tokens"] > 2048
    assert "temperature" not in payload


def test_is_thinking_unsupported_error() -> None:
    assert is_thinking_unsupported_error(400, "thinking is not supported here")
    assert is_thinking_unsupported_error(400, "invalid budget_tokens parameter")
    assert not is_thinking_unsupported_error(500, "thinking error")
    assert not is_thinking_unsupported_error(400, "invalid api_key")


# ---------------------------------------------------------------------------
# 5. Token usage conversion & hardening
# ---------------------------------------------------------------------------


def test_parse_anthropic_usage_inclusive_input_and_thinking_tokens() -> None:
    resp = {
        "usage": {
            "input_tokens": 50,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 2000,
            "output_tokens": 300,
            "output_tokens_details": {"thinking_tokens": 180},
        }
    }
    u = parse_anthropic_usage(resp)
    assert u.input_tokens == 2150
    assert u.cached_tokens == 2000
    assert u.output_tokens == 300
    assert u.reasoning_tokens == 180
    assert u.total_tokens == 2450

    # Without output_tokens_details -> reasoning_tokens is 0 (no guessing)
    u2 = parse_anthropic_usage({"usage": {"input_tokens": 10, "output_tokens": 20}})
    assert u2.reasoning_tokens == 0


@pytest.mark.asyncio
async def test_usage_hardening_when_cached_exceeds_input(tmp_path: Path) -> None:
    # _extract_usage adds cached back to input if cached > input
    tu = _extract_usage(
        {"input_tokens": 50, "cache_read_input_tokens": 2000, "output_tokens": 10}
    )
    assert tu.total_input == 2050
    assert tu.input_cached == 2000
    assert tu.input_other == 50

    db = Database(tmp_path / "usage.db")
    await db.connect()
    try:
        store = UsageStore(db)
        await store.init()
        await store.record(
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="claude-test",
                input_tokens=50,
                cached_tokens=2000,
                output_tokens=100,
            )
        )
        summary = await store.query_summary(window="all")
        totals = summary["totals"]
        assert totals["input_tokens"] == 2050
        assert totals["cached_tokens"] == 2000
        assert totals["cache_hit_rate"] < 1.0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Config signature, pool isolation, cross-protocol extra_body guard, hot reload
# ---------------------------------------------------------------------------


def test_config_signature_and_cross_protocol_extra_body_guard() -> None:
    global_cfg = LLMConfig(
        base_url="https://relay.example.com/v1",
        api_key="sk-test",
        model="claude-sonnet-4-5",
        api_format="openai",
        extra_body={"stream_options": {"include_usage": True}},
        presets={
            "same-proto": ModelPresetConfig(name="Same"),
            "anth-proto": ModelPresetConfig(name="Anthropic", api_format="anthropic"),
        },
    )
    _, same_resolved = global_cfg.resolve_preset_by_id("same-proto")
    _, anth_resolved = global_cfg.resolve_preset_by_id("anth-proto")

    assert same_resolved.api_format == "openai"
    assert same_resolved.extra_body == {"stream_options": {"include_usage": True}}

    # Cross-protocol must NOT inherit global extra_body
    assert anth_resolved.api_format == "anthropic"
    assert anth_resolved.extra_body == {}

    # Signatures must differ so LLMClientPool never mixes clients
    assert _llm_config_signature(same_resolved) != _llm_config_signature(anth_resolved)
    anth_no_cache = anth_resolved.model_copy(update={"prompt_cache": False})
    assert _llm_config_signature(anth_resolved) != _llm_config_signature(anth_no_cache)


def test_hot_reload_fields_include_api_format_and_prompt_cache() -> None:
    assert "api_format" in HOT_RELOAD_LLM_FIELDS
    assert "prompt_cache" in HOT_RELOAD_LLM_FIELDS
    before = AppConfig()
    after = before.model_copy(
        update={
            "llm": before.llm.model_copy(
                update={"api_format": "anthropic", "prompt_cache": False}
            )
        }
    )
    assert config_change_requires_restart(before, after) is False


@pytest.mark.asyncio
async def test_llm_client_pool_does_not_collide_between_openai_and_anthropic() -> None:
    cfg = LLMConfig(
        base_url="https://relay.example.com/v1",
        api_key="sk-test",
        model="claude-sonnet-4-5",
        api_format="openai",
        presets={
            "oa": ModelPresetConfig(api_format="openai"),
            "an": ModelPresetConfig(api_format="anthropic"),
        },
        session_preset_overrides={"group:1": "oa", "group:2": "an"},
    )
    base_client = LLMClient(cfg)
    pool = LLMClientPool(cfg, base_client=base_client)
    try:
        _, c_oa = pool.resolve("group:1")
        _, c_an = pool.resolve("group:2")
        assert c_oa is not c_an
        assert c_oa.config.api_format == "openai"
        assert c_an.config.api_format == "anthropic"
    finally:
        await pool.close()
        await base_client.close()


# ---------------------------------------------------------------------------
# 7. End-to-end LLMClient + ModelHttpTransport mock tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_anthropic_end_to_end_tool_loop_thinking_replay_and_trace() -> None:
    seen_requests: list[tuple[httpx.Request, dict[str, Any]]] = []
    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((request, body))
        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Need to call get_time",
                            "signature": "sig_turn_1",
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "get_time",
                            "input": {},
                        },
                    ],
                    "stop_reason": "tool_use",
                    "usage": {
                        "input_tokens": 40,
                        "cache_creation_input_tokens": 100,
                        "cache_read_input_tokens": 1000,
                        "output_tokens": 80,
                        "output_tokens_details": {"thinking_tokens": 50},
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_2",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "It is 12:00."}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 20,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 1200,
                    "output_tokens": 15,
                },
            },
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    transport = ModelHttpTransport(http_client=mock_http)
    usage_records: list[UsageRecord] = []
    call_events: list[ModelCallEvent] = []

    cfg = LLMConfig(
        base_url="https://api-slb.micuapi.ai/v1",
        api_key="sk-anth-secret",
        model="claude-sonnet-4-5",
        api_format="anthropic",
        default_effort="low",
        max_retries=1,
    )
    client = LLMClient(
        cfg,
        http_transport=transport,
        usage_callback=lambda rec: usage_records.append(rec),
    )
    tool = ToolSpec(
        name="get_time",
        description="Return current time",
        parameters={"type": "object", "properties": {}},
        handler=lambda: "12:00",
    )

    try:
        with model_call_scope(trace_id="tr_anth", sink=call_events):
            res = await client.run_tool_loop(
                [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "What time is it?"},
                ],
                tools=[tool],
                scene="chat_reply",
            )
    finally:
        await client.close()
        await mock_http.aclose()

    assert res.content == "It is 12:00."
    assert res.steps == 2
    # Turn 1: total_input = 1140 (cached=1000, other=140), out=80, reasoning=50
    # Turn 2: total_input = 1220 (cached=1200, other=20), out=15, reasoning=0
    assert res.usage.total_input == 2360
    assert res.usage.input_cached == 2200
    assert res.usage.output == 95
    assert res.usage.reasoning == 50

    # Zero duplicate usage records: exactly 2 calls -> 2 records
    assert len(usage_records) == 2
    assert usage_records[0].input_tokens == 1140
    assert usage_records[0].cached_tokens == 1000

    # Verify headers: x-api-key + anthropic-version, NO Authorization
    req1, body1 = seen_requests[0]
    assert str(req1.url) == "https://api-slb.micuapi.ai/v1/messages"
    assert req1.headers.get("x-api-key") == "sk-anth-secret"
    assert req1.headers.get("anthropic-version") == ANTHROPIC_API_VERSION
    assert "authorization" not in {k.lower() for k in req1.headers}
    assert body1["thinking"] == {"type": "enabled", "budget_tokens": 1024}

    # Verify turn 2 replayed thinking + signature verbatim
    _, body2 = seen_requests[1]
    assert body2["messages"][1]["role"] == "assistant"
    assert body2["messages"][1]["content"][0] == {
        "type": "thinking",
        "thinking": "Need to call get_time",
        "signature": "sig_turn_1",
    }

    # Verify ModelCallEvents captured protocol, output_text, reasoning, and tool_calls
    assert len(call_events) == 2
    assert call_events[0].protocol == "anthropic_messages"
    assert call_events[0].reasoning_content == "Need to call get_time"
    assert call_events[0].tool_calls is not None
    assert call_events[0].tool_calls[0]["function"]["name"] == "get_time"
    assert call_events[1].output_text == "It is 12:00."


@pytest.mark.asyncio
async def test_anthropic_400_thinking_fallback_and_sticky_flag() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        bodies.append(body)
        if "thinking" in body:
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "thinking budget not supported",
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "claude-relay",
                "content": [{"type": "text", "text": "OK"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 2},
            },
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    transport = ModelHttpTransport(http_client=mock_http)
    cfg = LLMConfig(
        base_url="https://relay.example.com/v1",
        api_key="sk-test",
        model="claude-relay",
        api_format="anthropic",
        default_effort="low",
        max_retries=1,
    )
    client = LLMClient(cfg, http_transport=transport)
    try:
        r1 = await client.complete([{"role": "user", "content": "hi"}])
        assert r1.content == "OK"
        # Call 1 sent thinking -> 400 -> immediately retried without thinking
        assert "thinking" in bodies[0]
        assert "thinking" not in bodies[1]
        # Subsequent call remembers flag and never sends thinking again
        r2 = await client.complete([{"role": "user", "content": "hi again"}])
        assert r2.content == "OK"
        assert len(bodies) == 3
        assert "thinking" not in bodies[2]
    finally:
        await client.close()
        await mock_http.aclose()


@pytest.mark.asyncio
async def test_anthropic_http_200_error_body_and_401_no_fallback() -> None:
    models_called: list[str] = []

    def handler_401(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        models_called.append(body["model"])
        return httpx.Response(
            401, json={"type": "error", "error": {"message": "bad key"}}
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler_401))
    transport = ModelHttpTransport(http_client=mock_http)
    cfg = LLMConfig(
        base_url="https://api.anthropic.com",
        api_key="sk-bad",
        model="claude-primary",
        fallback_model="claude-fallback",
        api_format="anthropic",
        max_retries=1,
    )
    client = LLMClient(cfg, http_transport=transport)
    try:
        with pytest.raises(AnthropicHTTPError) as exc_info:
            await client.complete([{"role": "user", "content": "hi"}])
        assert exc_info.value.status_code == 401
        assert models_called == ["claude-primary"]
    finally:
        await client.close()
        await mock_http.aclose()

    # HTTP 200 with type == "error" also raises AnthropicHTTPError
    def handler_200_err(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "type": "error",
                "error": {"type": "overloaded_error", "message": "Overloaded"},
            },
        )

    mock_http2 = httpx.AsyncClient(transport=httpx.MockTransport(handler_200_err))
    transport2 = ModelHttpTransport(http_client=mock_http2)
    cfg2 = LLMConfig(
        base_url="https://api.anthropic.com",
        api_key="sk-ok",
        model="claude-primary",
        api_format="anthropic",
        max_retries=1,
    )
    client2 = LLMClient(cfg2, http_transport=transport2)
    try:
        with pytest.raises(AnthropicHTTPError) as exc_info2:
            await client2.complete([{"role": "user", "content": "hi"}])
        assert "overloaded_error" in str(exc_info2.value)
    finally:
        await client2.close()
        await mock_http2.aclose()


# ---------------------------------------------------------------------------
# 8. WebUI CRUD + /test two-step tool probe & OpenAI->Anthropic hint
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_webui_model_presets_api_format_crud_and_two_step_test(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "bot.db"
    cfg = AppConfig()
    cfg.db.path = str(db_path)
    cfg.llm.api_key = "sk-global"
    cfg.llm.base_url = "https://api-slb.micuapi.ai/v1"
    cfg.llm.model = "claude-sonnet-4-5"
    save_config(cfg, cfg_path)

    app = create_webui_app(cfg.webui, config_path=cfg_path)
    async with app.test_app() as test_app:
        test_client = test_app.test_client()

        # Create Anthropic preset
        res = await test_client.post(
            "/api/model-presets",
            json={
                "id": "claude-native",
                "name": "Claude Native",
                "model": "claude-opus-4-6",
                "api_format": "anthropic",
            },
        )
        assert res.status_code == 201
        data = await res.get_json()
        assert data["preset"]["api_format"] == "anthropic"
        assert data["preset"]["effective_api_format"] == "anthropic"
        assert data["preset"]["inherits_api_format"] is False

        # List includes builtin_default.api_format and preset api_format
        res_list = await test_client.get("/api/model-presets")
        assert res_list.status_code == 200
        list_data = await res_list.get_json()
        assert list_data["builtin_default"]["api_format"] == "openai"
        assert list_data["presets"][0]["api_format"] == "anthropic"

        # Test /test two-step probe: Anthropic preset passes both text & tool check
        mock_complete = AsyncMock(
            side_effect=[
                LLMResponse(content="OK", model="claude-opus-4-6"),
                LLMResponse(content="OK", model="claude-opus-4-6"),
            ]
        )
        with patch.object(LLMClient, "complete", mock_complete):
            res_test = await test_client.post("/api/model-presets/claude-native/test")
        assert res_test.status_code == 200
        test_data = await res_test.get_json()
        assert test_data["ok"] is True
        assert test_data["tools_ok"] is True
        assert test_data["api_format"] == "anthropic"
        assert mock_complete.await_count == 2
        # Step 1 for anthropic uses max_tokens >= 64
        assert mock_complete.await_args_list[0].kwargs["max_tokens"] >= 64
        # Step 2 attaches dummy tool with reasoning_effort_override="none"
        step2_kwargs = mock_complete.await_args_list[1].kwargs
        assert len(step2_kwargs["tools"]) == 1
        assert step2_kwargs["reasoning_effort_override"] == "none"

        # Test /test on OpenAI preset when MicuAPI rejects OpenAI tool schema -> hint
        mock_complete_fail_tools = AsyncMock(
            side_effect=[
                LLMResponse(content="OK", model="claude-sonnet-4-5"),
                RuntimeError(
                    "Error code: 400 - Input tag 'function' found using 'type'"
                ),
            ]
        )
        with patch.object(LLMClient, "complete", mock_complete_fail_tools):
            res_hint = await test_client.post("/api/model-presets/default/test")
        assert res_hint.status_code == 200
        hint_data = await res_hint.get_json()
        assert hint_data["ok"] is True
        assert hint_data["tools_ok"] is False
        assert "Anthropic 原生" in hint_data["tools_hint"]
        # P1-1: OpenAI preset step 2 passes "" (not "none") to avoid 400 on
        # OpenAI-compatible gateways that reject reasoning_effort="none".
        openai_step2_kwargs = mock_complete_fail_tools.await_args_list[1].kwargs
        assert openai_step2_kwargs["reasoning_effort_override"] == ""


@pytest.mark.asyncio
async def test_anthropic_duplicate_or_empty_tool_use_ids_roundtrip() -> None:
    """P1-2: Synthesized unique IDs are written back to raw_blocks for replay."""
    seen_bodies: list[dict[str, Any]] = []
    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "model": "claude-relay",
                    "content": [
                        {"type": "tool_use", "id": "", "name": "ping", "input": {}},
                        {
                            "type": "tool_use",
                            "id": "dup_id",
                            "name": "ping",
                            "input": {},
                        },
                        {
                            "type": "tool_use",
                            "id": "dup_id",
                            "name": "ping",
                            "input": {},
                        },
                    ],
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 10, "output_tokens": 10},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "claude-relay",
                "content": [{"type": "text", "text": "all 3 done"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 20, "output_tokens": 5},
            },
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    transport = ModelHttpTransport(http_client=mock_http)
    cfg = LLMConfig(
        base_url="https://relay.example.com/v1",
        api_key="sk-test",
        model="claude-relay",
        api_format="anthropic",
        max_retries=1,
    )
    client = LLMClient(cfg, http_transport=transport)
    tool = ToolSpec(name="ping", description="p", parameters={}, handler=lambda: "ok")
    try:
        res = await client.run_tool_loop(
            [{"role": "user", "content": "ping thrice"}],
            tools=[tool],
        )
    finally:
        await client.close()
        await mock_http.aclose()

    assert res.content == "all 3 done"
    assert len(seen_bodies) == 2
    assistant_tool_ids = [
        b["id"]
        for b in seen_bodies[1]["messages"][1]["content"]
        if b["type"] == "tool_use"
    ]
    user_result_ids = [
        b["tool_use_id"]
        for b in seen_bodies[1]["messages"][2]["content"]
        if b["type"] == "tool_result"
    ]
    assert len(assistant_tool_ids) == 3
    assert len(set(assistant_tool_ids)) == 3
    assert assistant_tool_ids == user_result_ids


@pytest.mark.asyncio
async def test_anthropic_400_temperature_only_fallback() -> None:
    """P1-3: default_effort='' with temperature=0.7 strips temperature on 400."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        bodies.append(body)
        if "temperature" in body:
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": (
                            "temperature may not be set when thinking is enabled"
                        ),
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "claude-relay",
                "content": [{"type": "text", "text": "OK"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 2},
            },
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    transport = ModelHttpTransport(http_client=mock_http)
    cfg = LLMConfig(
        base_url="https://relay.example.com/v1",
        api_key="sk-test",
        model="claude-relay",
        api_format="anthropic",
        default_effort="",
        default_temperature=0.7,
        max_retries=1,
    )
    client = LLMClient(cfg, http_transport=transport)
    try:
        r1 = await client.complete([{"role": "user", "content": "hi"}])
        assert r1.content == "OK"
        assert bodies[0].get("temperature") == 0.7
        assert "temperature" not in bodies[1]
    finally:
        await client.close()
        await mock_http.aclose()
