"""Unit tests for spectra.jev."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from spectra.config import (
    DEFAULT_JEV_CONTINUITY_INSTRUCTIONS,
    DEFAULT_JEV_EFFORT_HIGH_CRITERIA,
    DEFAULT_JEV_REPLY_INSTRUCTIONS,
    DEFAULT_JEV_RERANK_INSTRUCTIONS,
    JevConfig,
    JevPromptsConfig,
)
from spectra.jev import (
    JevClient,
    _build_continuity_questions,
    _build_questions,
    _build_rerank_questions,
    resolve_jev_endpoint,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "https://opencode.ai/inference/go/systemone/v1/systemone",
            "https://opencode.ai/inference/go/systemone/v1/systemone",
        ),
        (
            "  https://opencode.ai/inference/go/systemone/v1/systemone/  ",
            "https://opencode.ai/inference/go/systemone/v1/systemone",
        ),
        (
            "https://opencode.ai/zen/v1/systemone",
            "https://opencode.ai/zen/v1/systemone",
        ),
        (
            "https://openrouter.ai/api/alpha/decisions",
            "https://openrouter.ai/api/alpha/decisions",
        ),
        (
            "https://api.typesafe.ai/v1",
            "https://api.typesafe.ai/v1/systemone",
        ),
        (
            "https://opencode.ai/zen/v1/",
            "https://opencode.ai/zen/v1/systemone",
        ),
        ("   ", ""),
    ],
)
def test_resolve_jev_endpoint(raw: str, expected: str) -> None:
    assert resolve_jev_endpoint(raw) == expected


async def test_wire_payload_and_response_parsing_with_should_reply() -> None:
    captured: list[tuple[httpx.Request, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((request, body))
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14",
                "usage": {"input_tokens": 128},
                "answers": {
                    "should_reply": {"noul": 0.78},
                    "effort": {
                        "choice": "high",
                        "probabilities": {"default": 0.25, "high": 0.75},
                    },
                },
            },
        )

    cfg = JevConfig(
        base_url="https://opencode.ai/inference/go/systemone/v1/systemone",
        api_key="sk-jev-secret",
        model="jev-1.14",
        timeout_sec=1.5,
        reply_threshold=0.65,
        high_effort_threshold=0.60,
    )
    state = {
        "chat_type": "group",
        "bot_name": "Spectra",
        "recent_messages": ["[Alice]: 大家晚上好"],
        "latest_batch": ["[Bob]: 帮我查一下今天 Python 3.14 发布了没"],
    }

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        decision = await client.evaluate(state, include_should_reply=True)

    assert len(captured) == 1
    req, body = captured[0]
    assert req.method == "POST"
    assert str(req.url) == "https://opencode.ai/inference/go/systemone/v1/systemone"
    assert req.headers["Authorization"] == "Bearer sk-jev-secret"
    assert req.headers["Content-Type"] == "application/json"

    assert body["model"] == "jev-1.14"
    assert body["state"] == state
    assert list(body["questions"].keys()) == ["should_reply", "effort"]

    q_reply = body["questions"]["should_reply"]
    assert q_reply["type"] == "noul"
    assert "recent_messages" in q_reply["instructions"]
    assert "bot_name" in q_reply["instructions"]
    assert "latest_batch" in q_reply["instructions"]
    assert list(q_reply["criteria"].keys()) == ["true", "false"]

    q_effort = body["questions"]["effort"]
    assert q_effort["type"] == "choice"
    assert list(q_effort["criteria"].keys()) == ["default", "high"]
    assert "联网搜索" in q_effort["criteria"]["high"]
    assert "调用工具" in q_effort["criteria"]["high"]

    assert decision.should_reply is True
    assert decision.effort == "high"
    assert decision.reply_probability == pytest.approx(0.78)
    assert decision.high_effort_probability == pytest.approx(0.75)
    assert decision.model == "jev-1.14"
    assert decision.input_tokens == 128
    assert decision.degraded is False


async def test_wire_payload_without_should_reply() -> None:
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14",
                "usage": {"input_tokens": 64},
                "answers": {
                    "effort": {
                        "probabilities": {"default": 0.85, "high": 0.15},
                    }
                },
            },
        )

    cfg = JevConfig(base_url="https://api.typesafe.ai/v1", api_key="sk-test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        decision = await client.evaluate(
            {"bot_name": "Spectra", "recent_messages": [], "latest_batch": ["hi"]},
            include_should_reply=False,
        )

    assert len(captured_bodies) == 1
    assert list(captured_bodies[0]["questions"].keys()) == ["effort"]
    assert decision.should_reply is True
    assert decision.reply_probability is None
    assert decision.effort == "default"
    assert decision.high_effort_probability == pytest.approx(0.15)
    assert decision.degraded is False


@pytest.mark.parametrize(
    ("reply_prob", "high_prob", "expected_reply", "expected_effort"),
    [
        (0.65, 0.60, True, "high"),
        (0.6499, 0.5999, False, "default"),
        (1.5, -0.2, True, "default"),
    ],
)
async def test_threshold_boundaries_and_clamping(
    reply_prob: float,
    high_prob: float,
    expected_reply: bool,
    expected_effort: str,
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answers": {
                    "should_reply": {"noul": reply_prob},
                    "effort": {"probabilities": {"default": 0.5, "high": high_prob}},
                }
            },
        )

    cfg = JevConfig(
        api_key="sk-test",
        reply_threshold=0.65,
        high_effort_threshold=0.60,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        decision = await client.evaluate({}, include_should_reply=True)

    assert decision.degraded is False
    assert decision.should_reply is expected_reply
    assert decision.effort == expected_effort
    assert decision.reply_probability == pytest.approx(max(0.0, min(1.0, reply_prob)))
    assert decision.high_effort_probability == pytest.approx(
        max(0.0, min(1.0, high_prob))
    )


async def test_alternative_answer_formats() -> None:
    responses = iter(
        [
            # probability key + choice/confidence above threshold
            {
                "answers": {
                    "should_reply": {"probability": 0.70},
                    "effort": {"choice": "high", "confidence": 0.65},
                }
            },
            # bare numeric should_reply + choice/confidence below threshold
            {
                "answers": {
                    "should_reply": 0.80,
                    "effort": {"choice": "high", "confidence": 0.50},
                }
            },
            # choice="high" with no probabilities or confidence
            {
                "answers": {
                    "should_reply": {"noul": 0.90},
                    "effort": {"choice": "high"},
                }
            },
            # choice="default" with confidence
            {
                "answers": {
                    "should_reply": {"noul": 0.90},
                    "effort": {"choice": "default", "confidence": 0.95},
                }
            },
        ]
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(responses))

    cfg = JevConfig(api_key="sk-test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        d1 = await client.evaluate({}, include_should_reply=True)
        d2 = await client.evaluate({}, include_should_reply=True)
        d3 = await client.evaluate({}, include_should_reply=True)
        d4 = await client.evaluate({}, include_should_reply=True)

    assert (d1.should_reply, d1.effort, d1.degraded) == (True, "high", False)
    assert (d2.should_reply, d2.effort, d2.degraded) == (True, "default", False)
    assert (d3.should_reply, d3.effort, d3.degraded) == (True, "high", False)
    assert (d4.should_reply, d4.effort, d4.degraded) == (True, "default", False)


async def test_unconfigured_client_degrades_without_http_call() -> None:
    called = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal called
        called += 1
        return httpx.Response(200, json={})

    cfg = JevConfig(api_key="")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        d_group = await client.evaluate({}, include_should_reply=True)
        d_direct = await client.evaluate({}, include_should_reply=False)

    assert called == 0
    assert (d_group.should_reply, d_group.effort, d_group.degraded) == (
        False,
        "default",
        True,
    )
    assert (d_direct.should_reply, d_direct.effort, d_direct.degraded) == (
        True,
        "default",
        True,
    )


async def test_timeout_no_retries_and_graceful_degradation() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out", request=request)

    cfg = JevConfig(api_key="sk-test", timeout_sec=0.5)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        d_group = await client.evaluate({}, include_should_reply=True)
        d_direct = await client.evaluate({}, include_should_reply=False)

    assert calls == 2  # single-shot per evaluate(), zero retries
    assert (d_group.should_reply, d_group.effort, d_group.degraded) == (
        False,
        "default",
        True,
    )
    assert (d_direct.should_reply, d_direct.effort, d_direct.degraded) == (
        True,
        "default",
        True,
    )


@pytest.mark.parametrize(
    ("status_code", "raw_body"),
    [
        (500, b'{"error": "boom"}'),
        (401, b'{"error": "unauthorized"}'),
        (429, b"rate limited"),
        (200, b"not-json"),
        (200, b"[]"),
        (200, b'"ok"'),
        (200, b"{}"),
        (200, b'{"answers": {"effort": {"probabilities": {"high": 0.8}}}}'),
        (
            200,
            b'{"answers": {"should_reply": {"noul": true}, '
            b'"effort": {"probabilities": {"high": 0.2}}}}',
        ),
        (
            200,
            b'{"answers": {"should_reply": {"noul": false}, '
            b'"effort": {"probabilities": {"high": 0.2}}}}',
        ),
        (
            200,
            b'{"answers": {"should_reply": {"noul": true, "probability": 0.9}, '
            b'"effort": {"probabilities": {"high": 0.2}}}}',
        ),
        (
            200,
            b'{"answers": {"should_reply": {"noul": 0.8}, '
            b'"effort": {"probabilities": {"high": false}}}}',
        ),
        (200, b'{"answers": {"should_reply": {"noul": 0.8}}}'),
        (
            200,
            b'{"answers": {"should_reply": {"noul": 0.8}, '
            b'"effort": {"probabilities": {"default": 0.2}}}}',
        ),
        (
            200,
            b'{"answers": {"should_reply": {"noul": 0.8}, '
            b'"effort": {"choice": "ultra"}}}',
        ),
        (
            200,
            b'{"answers": {"should_reply": {"noul": NaN}, '
            b'"effort": {"probabilities": {"high": 0.2}}}}',
        ),
        (
            200,
            b'{"answers": {"should_reply": {"noul": 0.8}, '
            b'"effort": {"probabilities": {"high": Infinity}}}}',
        ),
    ],
)
async def test_http_and_schema_errors_degrade_safely(
    status_code: int,
    raw_body: bytes,
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, content=raw_body)

    cfg = JevConfig(api_key="sk-test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        decision = await client.evaluate({}, include_should_reply=True)

    assert decision.degraded is True
    assert decision.should_reply is False
    assert decision.effort == "default"


async def test_usage_null_bool_tokens_and_deep_json_recursion_error() -> None:
    deep_json = ("[" * 2000 + "]" * 2000).encode("utf-8")
    responses = iter(
        [
            httpx.Response(
                200,
                json={
                    "usage": None,
                    "answers": {
                        "should_reply": {"noul": 0.8},
                        "effort": {"probabilities": {"high": 0.7}},
                    },
                },
            ),
            httpx.Response(
                200,
                json={
                    "usage": {"input_tokens": False},
                    "answers": {
                        "should_reply": {"noul": 0.8},
                        "effort": {"probabilities": {"high": 0.2}},
                    },
                },
            ),
            httpx.Response(200, content=deep_json),
        ]
    )

    cfg = JevConfig(api_key="sk-test")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: next(responses))
    ) as http:
        client = JevClient(cfg, http_client=http)
        d1 = await client.evaluate({}, include_should_reply=True)
        d2 = await client.evaluate({}, include_should_reply=True)
        d3 = await client.evaluate({}, include_should_reply=True)

    assert (d1.degraded, d1.input_tokens, d1.effort) == (False, 0, "high")
    assert (d2.degraded, d2.input_tokens, d2.effort) == (False, 0, "default")
    assert (d3.degraded, d3.should_reply, d3.effort) == (True, False, "default")


async def test_cancelled_error_propagates() -> None:
    started = asyncio.Event()

    async def handler(_: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(10)
        return httpx.Response(200, json={})

    cfg = JevConfig(api_key="sk-test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        task = asyncio.create_task(client.evaluate({}, include_should_reply=True))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_close_is_idempotent_and_respects_ownership() -> None:
    # Owned client is created lazily and closed idempotently.
    cfg = JevConfig(api_key="sk-test")
    client = JevClient(cfg)
    owned_http = client._get_http_client()
    assert owned_http.is_closed is False
    await client.close()
    assert owned_http.is_closed is True
    await client.close()  # idempotent
    # Calling evaluate after close degrades without opening a new client.
    degraded = await client.evaluate({}, include_should_reply=True)
    assert degraded.degraded is True
    assert client._http_client is None

    # Injected client is NOT closed by JevClient.close().
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={}))
    ) as injected:
        async with JevClient(cfg, http_client=injected) as wrapped:
            assert wrapped.endpoint == cfg.base_url
        assert injected.is_closed is False


async def test_openrouter_and_typesafe_model_url_and_header_normalization() -> None:
    captured: list[tuple[httpx.Request, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request, json.loads(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "usage": {"input_tokens": 50},
                "answers": {
                    "effort": {"probabilities": {"default": 0.7, "high": 0.3}},
                },
            },
        )

    # 1) OpenRouter shorthand base_url + .0 patch suffix model -> normalized.
    or_cfg = JevConfig(
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-or-jev",
        model="jev-1.14.0",
        custom_headers={"X-Custom-Jev": "1"},
    )
    # 2) api.typesafe.ai strips typesafe/ prefix.
    ts_cfg = JevConfig(
        base_url="https://api.typesafe.ai/v1",
        api_key="sk-ts-jev",
        model="typesafe/jev-1.14",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        or_client = JevClient(or_cfg, http_client=http)
        assert or_client.protocol == "system_one"
        assert or_client.endpoint == "https://openrouter.ai/api/alpha/decisions"
        d_or = await or_client.evaluate(
            {"latest_batch": ["hi"]}, include_should_reply=False
        )
        assert d_or.degraded is False

        ts_client = JevClient(ts_cfg, http_client=http)
        assert ts_client.protocol == "system_one"
        assert ts_client.endpoint == "https://api.typesafe.ai/v1/systemone"
        d_ts = await ts_client.evaluate(
            {"latest_batch": ["hi"]}, include_should_reply=False
        )
        assert d_ts.degraded is False

    or_req, or_body = captured[0]
    assert str(or_req.url) == "https://openrouter.ai/api/alpha/decisions"
    assert or_body["model"] == "typesafe/jev-1.14"
    assert or_req.headers["user-agent"] == "spectra-bot/0.1.0"
    assert (
        or_req.headers["http-referer"] == "https://github.com/YayoiNanoka/Spectra-bot"
    )
    assert or_req.headers["x-openrouter-title"] == "Spectra-bot"
    assert or_req.headers["x-custom-jev"] == "1"

    ts_req, ts_body = captured[1]
    assert str(ts_req.url) == "https://api.typesafe.ai/v1/systemone"
    assert ts_body["model"] == "jev-1.14"
    assert ts_req.headers["user-agent"] == "spectra-bot/0.1.0"
    assert "http-referer" not in ts_req.headers


async def test_openai_decision_protocol_end_to_end_and_refusal_degradation() -> None:
    captured: list[tuple[httpx.Request, dict[str, Any]]] = []
    responses = iter(
        [
            # Out-of-order answers list matched by name
            httpx.Response(
                200,
                json={
                    "model": "gpt-4.1-mini",
                    "usage": {"input_tokens": 111},
                    "answers": [
                        {
                            "type": "choice",
                            "name": "effort",
                            "choice": "high",
                            "confidence": 0.82,
                            "probabilities": [
                                {"value": "default", "probability": 0.18},
                                {"value": "high", "probability": 0.82},
                            ],
                        },
                        {
                            "type": "predicate",
                            "name": "should_reply",
                            "probability": 0.74,
                        },
                    ],
                },
            ),
            # Refusal degrades safely
            httpx.Response(
                200,
                json={
                    "model": "gpt-4.1-mini",
                    "answers": [
                        {
                            "type": "refusal",
                            "name": "should_reply",
                            "refusal": "policy",
                        },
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
                },
            ),
            # Wrong answer type for should_reply degrades safely
            httpx.Response(
                200,
                json={
                    "model": "gpt-4.1-mini",
                    "answers": [
                        {
                            "type": "choice",
                            "name": "should_reply",
                            "choice": "true",
                            "confidence": 0.9,
                            "probabilities": [
                                {"value": "true", "probability": 0.9},
                                {"value": "false", "probability": 0.1},
                            ],
                        },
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
                },
            ),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request, json.loads(request.content.decode("utf-8"))))
        return next(responses)

    cfg = JevConfig(
        base_url="https://api.openai.com/v1",
        api_key="sk-oa-decision",
        model="gpt-4.1-mini",
        reply_threshold=0.65,
        high_effort_threshold=0.60,
    )
    state = {
        "chat_type": "group",
        "bot_name": "Spectra",
        "recent_messages": ["[Alice]: 有人懂 async 吗"],
        "latest_batch": ["[Bob]: Python 3.14 发布了没"],
    }

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        assert client.protocol == "openai_decision"
        assert client.endpoint == "https://api.openai.com/v1/decisions"

        d_ok = await client.evaluate(state, include_should_reply=True)
        d_refusal = await client.evaluate(state, include_should_reply=True)
        d_wrong_type = await client.evaluate(state, include_should_reply=True)

    req, body = captured[0]
    assert str(req.url) == "https://api.openai.com/v1/decisions"
    assert req.headers["authorization"] == "Bearer sk-oa-decision"
    assert body["model"] == "gpt-4.1-mini"
    assert body["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_json", "data": state}],
        }
    ]
    assert isinstance(body["questions"], list)
    assert [q["name"] for q in body["questions"]] == ["should_reply", "effort"]
    assert body["questions"][0]["type"] == "predicate"
    assert "判定为是的情形：" in body["questions"][0]["instructions"]
    assert "判定为否的情形：" in body["questions"][0]["instructions"]
    assert body["questions"][1]["type"] == "choice"
    assert [c["value"] for c in body["questions"][1]["choices"]] == ["default", "high"]

    assert d_ok.degraded is False
    assert d_ok.should_reply is True
    assert d_ok.effort == "high"
    assert d_ok.reply_probability == pytest.approx(0.74)
    assert d_ok.high_effort_probability == pytest.approx(0.82)
    assert d_ok.model == "gpt-4.1-mini"
    assert d_ok.input_tokens == 111

    assert (d_refusal.degraded, d_refusal.should_reply, d_refusal.effort) == (
        True,
        False,
        "default",
    )
    assert (d_wrong_type.degraded, d_wrong_type.should_reply, d_wrong_type.effort) == (
        True,
        False,
        "default",
    )


@pytest.mark.parametrize(
    ("base_url", "protocol"),
    [
        ("https://openrouter.ai/api/alpha/decisions", "system_one"),
        ("https://api.openai.com/v1", "openai_decision"),
    ],
)
@pytest.mark.parametrize(
    "bad_state",
    [
        {"score": float("nan")},
        {"score": float("inf")},
        {"raw": object()},
    ],
)
async def test_unserializable_or_nan_state_degrades_safely(
    base_url: str,
    protocol: str,
    bad_state: dict[str, Any],
) -> None:
    called = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal called
        called += 1
        return httpx.Response(200, json={})

    cfg = JevConfig(
        base_url=base_url,
        api_key="sk-test",
        protocol=protocol,  # type: ignore[arg-type]
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        d_group = await client.evaluate(bad_state, include_should_reply=True)
        d_direct = await client.evaluate(bad_state, include_should_reply=False)

    assert called == 0
    assert (d_group.degraded, d_group.should_reply, d_group.effort) == (
        True,
        False,
        "default",
    )
    assert (d_direct.degraded, d_direct.should_reply, d_direct.effort) == (
        True,
        True,
        "default",
    )


async def test_rerank_memories_system_one_payload_sorting_and_tiebreak() -> None:
    captured: list[tuple[httpx.Request, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((request, body))
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "usage": {"input_tokens": 210},
                "answers": {
                    "m0": {"noul": 0.49},
                    "m1": {"probability": 0.85},
                    "m2": 0.85,
                    "m3": {"noul": 0.50},
                },
            },
        )

    cfg = JevConfig(
        base_url="https://openrouter.ai/api/alpha/decisions",
        api_key="sk-jev-rerank",
        model="typesafe/jev-1.14",
    )
    candidates = [
        "张三昨天买了键盘",
        "小明喜欢吃拉面",
        "小明对海鲜过敏",
        "小明约了周末去吃日料",
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        result = await client.rerank_memories(
            query="  小明晚上想吃什么？  ",
            candidates=candidates,
            threshold=0.50,
        )

    assert len(captured) == 1
    req, body = captured[0]
    assert req.method == "POST"
    assert body["state"] == {
        "query": "小明晚上想吃什么？",
        "candidates": candidates,
    }
    assert list(body["questions"].keys()) == ["m0", "m1", "m2", "m3"]
    for idx, key in enumerate(["m0", "m1", "m2", "m3"]):
        q = body["questions"][key]
        assert q["type"] == "noul"
        assert f"candidates[{idx}]" in q["instructions"]
        assert "query" in q["instructions"]
        assert set(q["criteria"].keys()) == {"true", "false"}

    assert result.degraded is False
    assert result.model == "typesafe/jev-1.14"
    assert result.input_tokens == 210
    assert result.ranked_indices == (1, 2, 3)
    assert result.scores == {
        0: pytest.approx(0.49),
        1: pytest.approx(0.85),
        2: pytest.approx(0.85),
        3: pytest.approx(0.50),
    }


async def test_rerank_memories_openai_decision_and_refusal_degradation() -> None:
    captured: list[dict[str, Any]] = []
    responses = iter(
        [
            httpx.Response(
                200,
                json={
                    "model": "gpt-4.1-mini",
                    "usage": {"prompt_tokens": 95},
                    "answers": [
                        {"type": "predicate", "name": "m1", "probability": 0.91},
                        {"type": "predicate", "name": "m0", "probability": 0.20},
                    ],
                },
            ),
            httpx.Response(
                200,
                json={
                    "model": "gpt-4.1-mini",
                    "answers": [
                        {"type": "predicate", "name": "m0", "probability": 0.8},
                        {"type": "refusal", "name": "m1", "refusal": "policy"},
                    ],
                },
            ),
            httpx.Response(
                200,
                json={
                    "model": "gpt-4.1-mini",
                    "answers": [
                        {"type": "predicate", "name": "m0", "probability": 0.8},
                        {
                            "type": "choice",
                            "name": "m1",
                            "choice": "yes",
                            "confidence": 0.9,
                            "probabilities": [
                                {"value": "yes", "probability": 0.9},
                                {"value": "no", "probability": 0.1},
                            ],
                        },
                    ],
                },
            ),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return next(responses)

    cfg = JevConfig(
        base_url="https://api.openai.com/v1",
        api_key="sk-oa-rerank",
        model="gpt-4.1-mini",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        r_ok = await client.rerank_memories(
            query="周末打游戏吗",
            candidates=["上周去了公园", "他周末常打 Apex"],
            threshold=0.50,
        )
        r_refusal = await client.rerank_memories(
            query="周末打游戏吗",
            candidates=["a", "b"],
        )
        r_wrong = await client.rerank_memories(
            query="周末打游戏吗",
            candidates=["a", "b"],
        )

    assert [q["name"] for q in captured[0]["questions"]] == ["m0", "m1"]
    assert all(q["type"] == "predicate" for q in captured[0]["questions"])
    assert r_ok.degraded is False
    assert r_ok.ranked_indices == (1,)
    assert r_ok.scores == {0: pytest.approx(0.20), 1: pytest.approx(0.91)}
    assert r_ok.model == "gpt-4.1-mini"
    assert r_ok.input_tokens == 95

    assert r_refusal.degraded is True
    assert r_refusal.ranked_indices == ()
    assert r_refusal.scores == {}
    assert r_wrong.degraded is True
    assert r_wrong.ranked_indices == ()
    assert r_wrong.scores == {}


async def test_rerank_memories_validation_empty_and_degradation() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"answers": {"m0": {"noul": 0.9}}})

    cfg = JevConfig(api_key="sk-test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        for bad_threshold in (-0.1, 1.1, float("nan"), float("inf"), True, False):
            with pytest.raises(ValueError):
                await client.rerank_memories(
                    query="hello",
                    candidates=["a"],
                    threshold=bad_threshold,  # type: ignore[arg-type]
                )

        # Empty query / empty candidates -> zero HTTP calls, non-degraded.
        r_blank_q = await client.rerank_memories(query="   ", candidates=["a"])
        r_no_cand = await client.rerank_memories(query="hello", candidates=[])
        assert (r_blank_q.degraded, r_blank_q.ranked_indices, r_blank_q.scores) == (
            False,
            (),
            {},
        )
        assert (r_no_cand.degraded, r_no_cand.ranked_indices, r_no_cand.scores) == (
            False,
            (),
            {},
        )
        assert calls == 0

        # Missing m1 answer -> degrades safely.
        r_missing = await client.rerank_memories(query="hello", candidates=["a", "b"])
        assert (r_missing.degraded, r_missing.ranked_indices, r_missing.scores) == (
            True,
            (),
            {},
        )
        assert calls == 1

    # Unconfigured and closed clients degrade without HTTP calls.
    unconfigured = JevClient(JevConfig(api_key=""))
    r_unconf = await unconfigured.rerank_memories(query="hello", candidates=["a"])
    assert r_unconf.degraded is True

    closed_client = JevClient(JevConfig(api_key="sk-test"))
    await closed_client.close()
    r_closed = await closed_client.rerank_memories(query="hello", candidates=["a"])
    assert r_closed.degraded is True


async def test_rerank_memories_http_errors_and_cancelled_error() -> None:
    def err_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    cfg = JevConfig(api_key="sk-test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(err_handler)) as http:
        client = JevClient(cfg, http_client=http)
        res = await client.rerank_memories(query="q", candidates=["c0"])
        assert res.degraded is True
        assert res.ranked_indices == ()

    started = asyncio.Event()

    async def slow_handler(_: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(10)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)) as http:
        client = JevClient(cfg, http_client=http)
        task = asyncio.create_task(client.rerank_memories(query="q", candidates=["c0"]))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_evaluate_continuity_system_one_and_openai_decision() -> None:
    captured: list[dict[str, Any]] = []
    responses = iter(
        [
            httpx.Response(
                200,
                json={
                    "model": "typesafe/jev-1.14",
                    "usage": {"input_tokens": 88},
                    "answers": {"should_continue": {"noul": 0.72}},
                },
            ),
            httpx.Response(
                200,
                json={
                    "model": "typesafe/jev-1.14",
                    "usage": {"input_tokens": 80},
                    "answers": {"should_continue": {"noul": 0.40}},
                },
            ),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return next(responses)

    state = {
        "chat_type": "group",
        "idle_minutes": 45.0,
        "previous_tail": ["[Alice(1001) 13:00]: 晚上去吃火锅吗"],
        "new_messages": ["[Bob(1002) 13:45]: 去哪家海底捞？"],
    }
    cfg = JevConfig(
        base_url="https://openrouter.ai/api/alpha/decisions",
        api_key="sk-jev-cont",
        model="typesafe/jev-1.14",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        r_yes = await client.evaluate_continuity(state, threshold=0.55)
        r_no = await client.evaluate_continuity(state, threshold=0.55)

    assert len(captured) == 2
    assert captured[0]["state"] == state
    assert list(captured[0]["questions"].keys()) == ["should_continue"]
    assert captured[0]["questions"]["should_continue"]["type"] == "noul"
    assert r_yes.should_continue is True
    assert r_yes.probability == pytest.approx(0.72)
    assert r_yes.model == "typesafe/jev-1.14"
    assert r_yes.input_tokens == 88
    assert r_yes.degraded is False

    assert r_no.should_continue is False
    assert r_no.probability == pytest.approx(0.40)
    assert r_no.degraded is False

    # OpenAI decision protocol support & refusal degradation.
    oa_responses = iter(
        [
            httpx.Response(
                200,
                json={
                    "model": "gpt-4.1-mini",
                    "usage": {"prompt_tokens": 60},
                    "answers": [
                        {
                            "type": "predicate",
                            "name": "should_continue",
                            "probability": 0.55,
                        }
                    ],
                },
            ),
            httpx.Response(
                200,
                json={
                    "model": "gpt-4.1-mini",
                    "answers": [
                        {
                            "type": "refusal",
                            "name": "should_continue",
                            "refusal": "policy",
                        }
                    ],
                },
            ),
        ]
    )
    oa_cfg = JevConfig(
        base_url="https://api.openai.com/v1",
        api_key="sk-oa-cont",
        model="gpt-4.1-mini",
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: next(oa_responses))
    ) as http:
        oa_client = JevClient(oa_cfg, http_client=http)
        oa_ok = await oa_client.evaluate_continuity(state, threshold=0.55)
        oa_ref = await oa_client.evaluate_continuity(state, threshold=0.55)

    assert (oa_ok.should_continue, oa_ok.degraded, oa_ok.input_tokens) == (
        True,
        False,
        60,
    )
    assert (oa_ref.should_continue, oa_ref.probability, oa_ref.degraded) == (
        False,
        None,
        True,
    )


async def test_evaluate_continuity_validation_degradation_and_cancel() -> None:
    cfg = JevConfig(api_key="sk-test")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(500, text="err"))
    ) as http:
        client = JevClient(cfg, http_client=http)
        for bad_threshold in (-0.1, 1.1, float("nan"), float("inf"), True, False):
            with pytest.raises(ValueError):
                await client.evaluate_continuity(
                    {},
                    threshold=bad_threshold,  # type: ignore[arg-type]
                )
        res = await client.evaluate_continuity({})
        assert (res.should_continue, res.probability, res.degraded) == (
            False,
            None,
            True,
        )

    # Unconfigured and closed clients degrade without HTTP calls.
    unconf = JevClient(JevConfig(api_key=""))
    assert (await unconf.evaluate_continuity({})).degraded is True
    closed = JevClient(cfg)
    await closed.close()
    assert (await closed.evaluate_continuity({})).degraded is True

    # CancelledError must propagate.
    started = asyncio.Event()

    async def slow_handler(_: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(10)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)) as http:
        client = JevClient(cfg, http_client=http)
        task = asyncio.create_task(client.evaluate_continuity({}))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_custom_prompts_literal_braces_and_whitespace_fallback() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        qkeys = set(body["questions"].keys())
        if "should_continue" in qkeys:
            return httpx.Response(
                200, json={"answers": {"should_continue": {"noul": 0.8}}}
            )
        if "m0" in qkeys:
            return httpx.Response(
                200,
                json={"answers": {"m0": {"noul": 0.9}, "m1": {"noul": 0.2}}},
            )
        return httpx.Response(
            200,
            json={
                "answers": {
                    "should_reply": {"noul": 0.9},
                    "effort": {"probabilities": {"default": 0.2, "high": 0.8}},
                }
            },
        )

    custom_prompts = JevPromptsConfig(
        reply_instructions="自定义插话指令",
        reply_true_criteria="自定义插话正判据",
        reply_false_criteria="自定义插话负判据",
        effort_instructions="自定义推理强度指令",
        effort_default_criteria="自定义默认推理判据",
        effort_high_criteria="自定义高强度推理判据",
        continuity_instructions="自定义连续性指令",
        continuity_true_criteria="自定义连续性正判据",
        continuity_false_criteria="自定义连续性负判据",
        # Contains literal `{}` and `{unknown}` braces alongside `{index}`:
        # must safely substitute only `{index}` without str.format() errors!
        rerank_instructions=(
            "检查候选 #{index}（保留字面量 {} 与 {unknown} 以及 {0}）是否匹配 query"
        ),
        rerank_true_criteria="自定义精排正判据",
        rerank_false_criteria="自定义精排负判据",
    )
    cfg = JevConfig(api_key="sk-jev-custom", prompts=custom_prompts)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = JevClient(cfg, http_client=http)
        ev = await client.evaluate({"latest_batch": ["hi"]}, include_should_reply=True)
        assert ev.degraded is False
        cont = await client.evaluate_continuity({"new_messages": ["续聊"]})
        assert cont.degraded is False
        rr = await client.rerank_memories(
            query="找记忆", candidates=["记忆A", "记忆B"], threshold=0.5
        )
        assert rr.degraded is False
        assert rr.ranked_indices == (0,)

    assert len(captured) == 3
    q_eval = captured[0]["questions"]
    assert q_eval["should_reply"]["instructions"] == "自定义插话指令"
    assert q_eval["should_reply"]["criteria"] == {
        "true": "自定义插话正判据",
        "false": "自定义插话负判据",
    }
    assert q_eval["effort"]["instructions"] == "自定义推理强度指令"
    assert q_eval["effort"]["criteria"] == {
        "default": "自定义默认推理判据",
        "high": "自定义高强度推理判据",
    }

    q_cont = captured[1]["questions"]["should_continue"]
    assert q_cont["instructions"] == "自定义连续性指令"
    assert q_cont["criteria"] == {
        "true": "自定义连续性正判据",
        "false": "自定义连续性负判据",
    }

    q_rr = captured[2]["questions"]
    assert (
        q_rr["m0"]["instructions"]
        == "检查候选 #0（保留字面量 {} 与 {unknown} 以及 {0}）是否匹配 query"
    )
    assert (
        q_rr["m1"]["instructions"]
        == "检查候选 #1（保留字面量 {} 与 {unknown} 以及 {0}）是否匹配 query"
    )
    assert q_rr["m0"]["criteria"] == {
        "true": "自定义精排正判据",
        "false": "自定义精排负判据",
    }

    # Whitespace-only fields fall back to canonical defaults, and calling helpers
    # without `prompts` stays backwards-compatible.
    blank_prompts = JevPromptsConfig(
        reply_instructions="   ",
        effort_high_criteria="\n\t",
        continuity_instructions="",
        rerank_instructions="  ",
    )
    q_fb = _build_questions(include_should_reply=True, prompts=blank_prompts)
    assert q_fb["should_reply"]["instructions"] == DEFAULT_JEV_REPLY_INSTRUCTIONS
    assert q_fb["effort"]["criteria"]["high"] == DEFAULT_JEV_EFFORT_HIGH_CRITERIA
    assert (
        _build_continuity_questions(blank_prompts)["should_continue"]["instructions"]
        == DEFAULT_JEV_CONTINUITY_INSTRUCTIONS
    )
    assert _build_rerank_questions(1, prompts=blank_prompts)["m0"][
        "instructions"
    ] == DEFAULT_JEV_RERANK_INSTRUCTIONS.replace("{index}", "0")
    assert (
        _build_questions(include_should_reply=True)["should_reply"]["instructions"]
        == DEFAULT_JEV_REPLY_INSTRUCTIONS
    )
    assert (
        _build_continuity_questions()["should_continue"]["instructions"]
        == DEFAULT_JEV_CONTINUITY_INSTRUCTIONS
    )
    assert _build_rerank_questions(1)["m0"][
        "instructions"
    ] == DEFAULT_JEV_RERANK_INSTRUCTIONS.replace("{index}", "0")


async def test_select_sticker_choice_none_and_degraded() -> None:
    cands = [
        {"description": "小猫开心鼓掌", "emotion_tags": ["开心"]},
        {"description": "摸头温柔安慰抱抱", "emotion_tags": ["安慰"]},
    ]
    s1_cfg = JevConfig(
        base_url="https://opencode.ai/zen/v1/systemone",
        api_key="sk-test",
        model="jev-1.14",
    )
    oa_cfg = JevConfig(
        base_url="https://openrouter.ai/api/alpha/decisions",
        api_key="sk-test",
        model="typesafe/jev-1.14",
        protocol="openai_decision",
    )

    s1_body = {
        "model": "jev-1.14",
        "usage": {"input_tokens": 90},
        "answers": {
            "selected": {
                "choice": "c1",
                "probabilities": {"c0": 0.1, "c1": 0.8, "none": 0.1},
            }
        },
    }
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=s1_body))
    ) as http:
        client = JevClient(s1_cfg, http_client=http)
        empty = await client.select_sticker(
            query="抱抱", reply_text="没事", candidates=[]
        )
        assert empty.selected_index is None and empty.selected_key == "none"

        res = await client.select_sticker(
            query="摸头安慰",
            reply_text="别难过啦，抱抱你",
            candidates=cands,
            recent_messages=["[小明]: 今天好累"],
        )
        assert res.selected_index == 1 and res.selected_key == "c1"
        assert res.probability == pytest.approx(0.8) and res.degraded is False

    oa_body = {
        "model": "typesafe/jev-1.14",
        "usage": {"prompt_tokens": 75},
        "answers": [
            {
                "name": "selected",
                "type": "choice",
                "choice": "none",
                "confidence": 0.9,
                "probabilities": [
                    {"value": "c0", "probability": 0.05},
                    {"value": "c1", "probability": 0.05},
                    {"value": "none", "probability": 0.9},
                ],
            }
        ],
    }
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=oa_body))
    ) as http:
        res_none = await JevClient(oa_cfg, http_client=http).select_sticker(
            query="严肃排障", reply_text="请检查配置", candidates=cands
        )
        assert res_none.selected_index is None and res_none.selected_key == "none"
        assert res_none.degraded is False

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="boom"))
    ) as http:
        res_deg = await JevClient(s1_cfg, http_client=http).select_sticker(
            query="抱抱", reply_text="摸摸头", candidates=cands
        )
        assert res_deg.selected_index is None and res_deg.selected_key == "none"
        assert res_deg.degraded is True

    res_unconf = await JevClient(JevConfig(api_key="")).select_sticker(
        query="抱抱", reply_text="摸摸头", candidates=cands
    )
    assert res_unconf.selected_index is None and res_unconf.selected_key == "none"
    assert res_unconf.degraded is True
