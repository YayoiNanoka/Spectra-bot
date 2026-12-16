"""Unit tests for PR #58: unified model HTTP transport & Director fixes."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from tenacity import wait_none

from spectra.bot import SpectraBot
from spectra.config import (
    HOT_RELOAD_DIRECTOR_FIELDS,
    DirectorConfig,
    EmbeddingConfig,
    JevConfig,
)
from spectra.db import Database
from spectra.director import DirectorClient
from spectra.embedding import EmbeddingClient
from spectra.jev import JevClient
from spectra.model_transport import (
    ModelCallEvent,
    ModelHttpTransport,
    RetryPolicy,
    TokenUsage,
    build_httpx_timeout,
    emit_model_call,
    model_call_scope,
    parse_token_usage,
    sanitize_payload_for_trace,
    set_global_model_call_observer,
)
from spectra.usage import USAGE_KINDS, UsageRecord, UsageStore


def _dir_resp(
    obj: dict[str, Any],
    *,
    reasoning_key: str = "reasoning_content",
    reasoning_text: str = "",
) -> httpx.Response:
    msg: dict[str, Any] = {"role": "assistant", "content": json.dumps(obj)}
    if reasoning_text:
        msg[reasoning_key] = reasoning_text
    return httpx.Response(
        200,
        json={
            "model": "kimi-k2.5",
            "choices": [{"index": 0, "finish_reason": "stop", "message": msg}],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 40,
                "prompt_tokens_details": {"cached_tokens": 120},
                "completion_tokens_details": {"reasoning_tokens": 15},
            },
        },
    )


def test_parse_token_usage_all_provider_formats() -> None:
    assert parse_token_usage(
        {
            "prompt_tokens": 500,
            "completion_tokens": 80,
            "prompt_tokens_details": {"cached_tokens": 300},
            "completion_tokens_details": {"reasoning_tokens": 25},
        }
    ) == TokenUsage(500, 300, 80, 25, 580)
    assert parse_token_usage(
        {
            "prompt_tokens": 1200,
            "completion_tokens": 90,
            "prompt_cache_hit_tokens": 1024,
            "reasoning_tokens": 42,
        }
    ) == TokenUsage(1200, 1024, 90, 42, 1290)
    assert parse_token_usage(
        {
            "input_tokens": 800,
            "output_tokens": 120,
            "cache_read_input_tokens": 600,
        }
    ) == TokenUsage(800, 600, 120, 0, 920)
    sdk_obj = SimpleNamespace(
        input_tokens=300,
        output_tokens=50,
        input_tokens_details=SimpleNamespace(cached_tokens=150),
        output_tokens_details=SimpleNamespace(reasoning_tokens=12),
        total_tokens=350,
    )
    assert parse_token_usage(sdk_obj) == TokenUsage(300, 150, 50, 12, 350)
    # Slotted / @dataclass(slots=True) objects without __dict__
    assert parse_token_usage(TokenUsage(400, 120, 60, 15, 460)) == TokenUsage(
        400, 120, 60, 15, 460
    )

    class _SlottedDetails:
        __slots__ = ("cached_tokens", "reasoning_tokens")

        def __init__(self, cached: int = 0, reasoning: int = 0) -> None:
            self.cached_tokens = cached
            self.reasoning_tokens = reasoning

    class _SlottedUsage:
        __slots__ = (
            "prompt_tokens",
            "completion_tokens",
            "prompt_tokens_details",
            "completion_tokens_details",
        )

        def __init__(self) -> None:
            self.prompt_tokens = 250
            self.completion_tokens = 50
            self.prompt_tokens_details = _SlottedDetails(cached=100)
            self.completion_tokens_details = _SlottedDetails(reasoning=20)

    assert parse_token_usage(_SlottedUsage()) == TokenUsage(250, 100, 50, 20, 300)
    assert parse_token_usage(None) == TokenUsage()
    assert parse_token_usage("not-usage") == TokenUsage()
    assert parse_token_usage([1, 2, 3]) == TokenUsage()
    assert (
        parse_token_usage({"prompt_tokens": True, "cached_tokens": -5}) == TokenUsage()
    )


def test_sanitize_payload_sensitive_keys_depth_and_cycles() -> None:
    payload = {
        "api_key": "plain-secret-xyz",
        "access_token": "tok-123",
        "X-Auth-Token": "hdr-456",
        "client_secret": "cs-789",
        "password": "pw-000",
        "nested": {"refresh-token": "ref-111", "safe": "ok"},
    }
    redacted = sanitize_payload_for_trace(payload)
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["access_token"] == "[REDACTED]"
    assert redacted["X-Auth-Token"] == "[REDACTED]"
    assert redacted["client_secret"] == "[REDACTED]"
    assert redacted["password"] == "[REDACTED]"
    assert redacted["nested"]["refresh-token"] == "[REDACTED]"
    assert redacted["nested"]["safe"] == "ok"

    deep: dict[str, Any] = {"leaf": "ok"}
    for _ in range(100):
        deep = {"child": deep}
    safe_deep = sanitize_payload_for_trace(deep, max_depth=8)
    cur: Any = safe_deep
    for _ in range(8):
        cur = cur["child"]
    assert cur == "<truncated: max depth exceeded>"

    cyc_dict: dict[str, Any] = {"name": "root"}
    cyc_dict["self"] = cyc_dict
    safe_cyc = sanitize_payload_for_trace(cyc_dict)
    assert safe_cyc["name"] == "root"
    assert safe_cyc["self"] == "<circular reference>"

    cyc_list: list[Any] = ["ok"]
    cyc_list.append(cyc_list)
    assert sanitize_payload_for_trace(cyc_list) == ["ok", "<circular reference>"]


def test_sanitize_payload_for_trace() -> None:
    img_b64 = base64.b64encode(b"\xff" * 4096).decode("ascii")
    secret = "custom-opencode-key-987654321"
    orig = {
        "Authorization": f"Bearer {secret}",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"leak {secret} sk-abc1234567890"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                    },
                ],
            }
        ],
        "long": "A" * 120,
    }
    out = sanitize_payload_for_trace(orig, secrets=(secret,), max_str_len=50)
    assert secret in orig["messages"][0]["content"][0]["text"]
    assert out["Authorization"] == "[REDACTED]"
    txt = out["messages"][0]["content"][0]["text"]
    assert secret not in txt and "sk-abc1234567890" not in txt
    assert "[REDACTED]" in txt and "sk-***" in txt
    img_url = out["messages"][0]["content"][1]["image_url"]["url"]
    assert (
        img_url.startswith("<omitted base64 image: image/jpeg, ~") and "KB>" in img_url
    )
    assert out["long"].startswith("A" * 50) and "original_len=120" in out["long"]


@pytest.mark.asyncio
async def test_model_call_scope_nested_and_exception_safe() -> None:
    outer: list[ModelCallEvent] = []
    inner: list[ModelCallEvent] = []
    glob: list[ModelCallEvent] = []

    async def boom(_ev: ModelCallEvent) -> None:
        raise RuntimeError("observer boom")

    ev = ModelCallEvent(
        "director",
        "director",
        "openai_chat",
        "opencode.ai",
        "/inference/go/openai/v1/chat/completions",
        "kimi-k2.5",
        "ok",
        200,
        1000.0,
        42.0,
        TokenUsage(10, 0, 5, 0, 15),
        {"model": "kimi-k2.5"},
        {"id": "1"},
        "",
        "{}",
        "",
        "",
    )
    prev = set_global_model_call_observer(lambda e: glob.append(e))
    try:
        with model_call_scope(trace_id="t-out", session_key="g:1", sink=outer):
            with model_call_scope(sink=boom):
                with model_call_scope(trace_id="t-in", sink=inner):
                    await emit_model_call(ev)
            await emit_model_call(ev)
    finally:
        set_global_model_call_observer(prev)

    assert len(inner) == 1 and inner[0].trace_id == "t-in"
    assert inner[0].session_key == "g:1"
    assert [e.trace_id for e in outer] == ["t-in", "t-out"]
    assert len(glob) == 2


def test_timeout_and_director_config_defaults() -> None:
    t = build_httpx_timeout(30.0)
    assert (t.connect, t.read, t.write, t.pool) == (10.0, 30.0, 10.0, 5.0)
    t_short = build_httpx_timeout(3.0)
    assert (t_short.connect, t_short.read, t_short.write, t_short.pool) == (
        3.0,
        3.0,
        3.0,
        5.0,
    )
    cfg = DirectorConfig()
    assert cfg.timeout_sec == 30.0
    assert cfg.max_tokens == 2048
    assert cfg.reasoning_effort == "none"
    assert DirectorConfig(max_tokens=8192).max_tokens == 8192
    assert "reasoning_effort" in HOT_RELOAD_DIRECTOR_FIELDS
    assert DirectorConfig(reasoning_effort=" HIGH ").reasoning_effort == "high"
    assert DirectorConfig(reasoning_effort="").reasoning_effort == ""
    for bad in (
        {"timeout_sec": 0.5},
        {"timeout_sec": 121.0},
        {"max_tokens": 8193},
        {"reasoning_effort": "x"},
    ):
        with pytest.raises(ValidationError):
            DirectorConfig(**bad)


@pytest.mark.asyncio
async def test_usage_store_accepts_director_kind(tmp_path: Path) -> None:
    assert "director" in USAGE_KINDS
    async with Database(tmp_path / "usage.db") as db:
        store = UsageStore(db)
        await store.init()
        await store.record(
            UsageRecord(
                "director", "director", "kimi-k2.5", True, False, 300, 100, 50, 10
            )
        )
        summary = await store.query_summary(window="today", kind="director")
        assert summary["totals"]["request_count"] == 1
        assert summary["totals"]["reasoning_tokens"] == 10


@pytest.mark.asyncio
async def test_director_opencode_go_headers_reasoning_400_retry_and_error_body(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reqs: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    secret = "sk-opencode-director-secret-42"

    def handler(req: httpx.Request) -> httpx.Response:
        reqs.append(
            (
                str(req.url),
                {k.lower(): v for k, v in req.headers.items()},
                json.loads(req.content.decode("utf-8")),
            )
        )
        if len(reqs) == 1:
            return httpx.Response(400, text='{"error":"response_format not supported"}')
        if len(reqs) == 2:
            return _dir_resp(
                {"message_updates": [], "decision": {"action": "wait"}},
                reasoning_text="brief thought",
            )
        return httpx.Response(400, text=f"bad request echoing {secret}")

    cfg = DirectorConfig(
        base_url="https://opencode.ai/inference/go/openai/v1",
        api_key=secret,
        model="kimi-k2.5",
    )
    events: list[ModelCallEvent] = []
    with caplog.at_level(logging.WARNING, logger="spectra.model_transport"):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
            async with DirectorClient(cfg, http_client=hc) as client:
                with model_call_scope(trace_id="t-dir", sink=events):
                    ok_res = await client.evaluate(
                        pending_messages=[{"id": 1, "content": "a"}]
                    )
                    err_res = await client.evaluate(
                        pending_messages=[{"id": 2, "content": "b"}]
                    )

    assert len(reqs) == 3
    assert reqs[0][0] == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    assert reqs[0][1]["x-opencode-session"] == "spectra:director"
    assert reqs[0][2]["reasoning_effort"] == "none"
    assert "response_format" in reqs[0][2] and "response_format" not in reqs[1][2]

    assert not ok_res.degraded and ok_res.decision.action == "wait"
    assert ok_res.reasoning_tokens == 15 and ok_res.reasoning_content == "brief thought"
    assert err_res.degraded and err_res.error == "http_400"
    assert secret not in err_res.error_body and "[REDACTED]" in err_res.error_body

    log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert secret not in log_text and "400" in log_text
    assert [e.status for e in events] == ["ok", "http_error"]

    ser = SpectraBot._serialize_director_payload(err_res)
    assert ser["error"] == "http_400" and "[REDACTED]" in ser["error_body"]
    assert ser["input_payload"] is not None and ser["reasoning_tokens"] == 0


@pytest.mark.asyncio
async def test_director_openrouter_reasoning_key() -> None:
    captured: list[tuple[dict[str, str], dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(
            (
                {k.lower(): v for k, v in req.headers.items()},
                json.loads(req.content.decode("utf-8")),
            )
        )
        return _dir_resp(
            {"message_updates": [], "decision": {"action": "ignore"}},
            reasoning_key="reasoning",
            reasoning_text="or-thought",
        )

    cfg = DirectorConfig(
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-or-test",
        model="google/gemini-2.5-flash",
        reasoning_effort="minimal",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        async with DirectorClient(cfg, http_client=hc) as client:
            res = await client.evaluate(pending_messages=[{"id": 1, "content": "yo"}])

    assert not res.degraded and res.reasoning_content == "or-thought"
    assert "http-referer" in captured[0][0]
    assert captured[0][1]["reasoning"] == {"effort": "minimal"}
    assert "reasoning_effort" not in captured[0][1]


@pytest.mark.asyncio
async def test_jev_three_protocols_and_embedding_emit_events() -> None:
    events: list[ModelCallEvent] = []
    opencode_hdrs: dict[str, str] = {}

    def h_sys(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "jev-1.0",
                "answers": {
                    "should_reply": {"noul": 0.9},
                    "effort": {"choice": "default", "confidence": 0.8},
                },
                "usage": {"input_tokens": 11, "output_tokens": 2},
            },
        )

    def h_dec(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-decision",
                "answers": [
                    {"type": "predicate", "name": "should_reply", "probability": 0.85},
                    {
                        "type": "choice",
                        "name": "effort",
                        "choice": "default",
                        "confidence": 0.9,
                        "probabilities": [
                            {"value": "default", "probability": 0.9},
                            {"value": "high", "probability": 0.1},
                        ],
                    },
                ],
                "usage": {"input_tokens": 22, "output_tokens": 3},
            },
        )

    def h_chat(req: httpx.Request) -> httpx.Response:
        opencode_hdrs.update({k.lower(): v for k, v in req.headers.items()})
        content = json.dumps(
            {
                "answers": {
                    "should_reply": {"probability": 0.8},
                    "effort": {"choice": "default", "confidence": 0.85},
                }
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "kimi-k2.5",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 33, "completion_tokens": 4},
            },
        )

    def h_emb(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "text-embedding-v4",
                "data": [{"index": 0, "embedding": [0.6, 0.8]}],
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            },
        )

    with model_call_scope(trace_id="t-multi", sink=events):
        for cfg, hfn in (
            (
                JevConfig(
                    base_url="https://api.typesafe.ai",
                    api_key="sk-1",
                    model="jev-1.0",
                    protocol="system_one",
                ),
                h_sys,
            ),
            (
                JevConfig(
                    base_url="https://api.openai.com/v1/decisions",
                    api_key="sk-2",
                    model="gpt-decision",
                    protocol="openai_decision",
                ),
                h_dec,
            ),
            (
                JevConfig(
                    base_url="https://opencode.ai/zen/go/v1",
                    api_key="sk-3",
                    model="kimi-k2.5",
                    protocol="openai_chat",
                ),
                h_chat,
            ),
        ):
            async with httpx.AsyncClient(transport=httpx.MockTransport(hfn)) as hc:
                async with JevClient(cfg, http_client=hc) as jev:
                    assert not (
                        await jev.evaluate({"m": "hi"}, include_should_reply=True)
                    ).degraded

        async with httpx.AsyncClient(transport=httpx.MockTransport(h_emb)) as hc:
            async with EmbeddingClient(
                EmbeddingConfig(
                    base_url="https://api.openai.com/v1",
                    api_key="sk-e",
                    model="text-embedding-v4",
                ),
                http_client=hc,
                retry_wait=wait_none(),
            ) as emb:
                assert (
                    await emb.embed_one("hello", scene="embedding_memory") is not None
                )

    assert opencode_hdrs.get("x-opencode-session") == "spectra:jev"
    assert [e.protocol for e in events] == [
        "system_one",
        "openai_decision",
        "openai_chat",
        "openai_embeddings",
    ]
    assert all(e.status == "ok" and e.trace_id == "t-multi" for e in events)


@pytest.mark.asyncio
async def test_model_http_transport_retries_and_usage_callback() -> None:
    attempts = 0
    recorded: list[UsageRecord] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(
            200,
            json={
                "model": "m1",
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        async with ModelHttpTransport(http_client=hc) as transport:
            resp = await transport.post_json(
                "https://api.example.com/v1/chat/completions",
                {"model": "m1", "messages": []},
                {"Authorization": "Bearer sk-secret-transport"},
                timeout_sec=5.0,
                retry_policy=RetryPolicy(max_retries=2, wait=wait_none()),
                scene="unit_test",
                model="m1",
                usage_kind="director",
                usage_callback=recorded.append,
            )

    assert resp.ok and attempts == 3 and len(recorded) == 1
    assert recorded[0].kind == "director" and recorded[0].input_tokens == 12


@pytest.mark.asyncio
@pytest.mark.parametrize("transient_kind", ["connect_timeout", "http_503"])
async def test_director_retries_transient_errors_once_and_does_not_double_count(
    transient_kind: str,
) -> None:
    attempts = 0
    usages: list[UsageRecord] = []
    events: list[ModelCallEvent] = []

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            if transient_kind == "connect_timeout":
                raise httpx.ConnectTimeout("connect timed out", request=req)
            return httpx.Response(503, text="service unavailable")
        return _dir_resp({"message_updates": [], "decision": {"action": "ignore"}})

    cfg = DirectorConfig(
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="kimi-k2.5",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        async with DirectorClient(
            cfg,
            http_client=hc,
            retry_wait=wait_none(),
            usage_callback=usages.append,
        ) as client:
            with model_call_scope(trace_id="t-retry", sink=events):
                res = await client.evaluate(
                    pending_messages=[{"id": 1, "content": "hi"}]
                )

    assert attempts == 2
    assert not res.degraded and res.decision.action == "ignore"
    assert res.finish_reason == "stop"
    assert len(usages) == 1 and usages[0].ok is True
    assert len(events) == 1 and events[0].status == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 403])
async def test_director_does_not_retry_auth_errors(status_code: int) -> None:
    attempts = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code, text="unauthorized")

    cfg = DirectorConfig(
        base_url="https://api.example.com/v1",
        api_key="sk-bad",
        model="kimi-k2.5",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        async with DirectorClient(
            cfg, http_client=hc, retry_wait=wait_none()
        ) as client:
            res = await client.evaluate(pending_messages=[{"id": 1, "content": "hi"}])

    assert attempts == 1
    assert res.degraded and res.error == f"http_{status_code}"


@pytest.mark.asyncio
async def test_director_does_not_retry_read_timeout() -> None:
    attempts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("read timed out", request=req)

    cfg = DirectorConfig(
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="kimi-k2.5",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        async with DirectorClient(
            cfg, http_client=hc, retry_wait=wait_none()
        ) as client:
            res = await client.evaluate(pending_messages=[{"id": 1, "content": "hi"}])

    assert attempts == 1
    assert res.degraded and res.error == "timeout:ReadTimeout"


@pytest.mark.asyncio
async def test_director_degraded_preserves_usage_and_finish_reason() -> None:
    usages: list[UsageRecord] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "kimi-k2.5",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "long reasoning truncated",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 3000,
                    "completion_tokens": 768,
                    "prompt_tokens_details": {"cached_tokens": 2000},
                    "completion_tokens_details": {"reasoning_tokens": 768},
                },
            },
        )

    cfg = DirectorConfig(
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="kimi-k2.5",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        async with DirectorClient(
            cfg,
            http_client=hc,
            retry_wait=wait_none(),
            usage_callback=usages.append,
        ) as client:
            res = await client.evaluate(pending_messages=[{"id": 1, "content": "hi"}])

    assert res.degraded and res.error == "missing_assistant_content"
    assert res.finish_reason == "length"
    assert res.input_tokens == 3000
    assert res.cached_tokens == 2000
    assert res.output_tokens == 768
    assert res.reasoning_tokens == 768
    assert res.reasoning_content == "long reasoning truncated"

    assert len(usages) == 1
    assert usages[0].ok is False
    assert usages[0].input_tokens == 3000
    assert usages[0].cached_tokens == 2000
    assert usages[0].output_tokens == 768
    assert usages[0].reasoning_tokens == 768

    ser = SpectraBot._serialize_director_payload(res)
    assert ser["finish_reason"] == "length"
    assert ser["input_tokens"] == 3000
    assert ser["cached_tokens"] == 2000
    assert ser["output_tokens"] == 768
    assert ser["reasoning_tokens"] == 768
