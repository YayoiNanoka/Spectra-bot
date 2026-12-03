"""Regression tests for PR #48: generic OpenAI Chat -> Jev protocol adapter."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from spectra.config import AppConfig, JevConfig
from spectra.jev import (
    JevClient,
    _coerce_openai_chat_probability,
    _normalize_openai_chat_answers,
    _parse_json_object_from_text,
)
from spectra.providers import resolve_decision_endpoint, resolve_decision_profile
from spectra.usage import UsageRecord
from spectra.webui import mask_config_secrets


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("https://api.deepseek.com", "https://api.deepseek.com/v1/chat/completions"),
        ("https://api.deepseek.com/", "https://api.deepseek.com/v1/chat/completions"),
        ("https://api.deepseek.com/v1", "https://api.deepseek.com/v1/chat/completions"),
        (
            "https://api.deepseek.com/v1/",
            "https://api.deepseek.com/v1/chat/completions",
        ),
        (
            "https://api.deepseek.com/chat/completions",
            "https://api.deepseek.com/chat/completions",
        ),
        (
            "https://api.deepseek.com/v1/chat/completions",
            "https://api.deepseek.com/v1/chat/completions",
        ),
        (
            "https://api.deepseek.com/v1/chat/completions/",
            "https://api.deepseek.com/v1/chat/completions",
        ),
        ("https://openrouter.ai", "https://openrouter.ai/api/v1/chat/completions"),
        (
            "https://openrouter.ai/api/v1",
            "https://openrouter.ai/api/v1/chat/completions",
        ),
        (
            "https://api.z.ai/api/paas/v4",
            "https://api.z.ai/api/paas/v4/chat/completions",
        ),
        (
            "https://proxy.example.com/compatible-mode/v1/",
            "https://proxy.example.com/compatible-mode/v1/chat/completions",
        ),
        (
            "https://proxy.example.com/openai",
            "https://proxy.example.com/openai/v1/chat/completions",
        ),
    ],
)
def test_openai_chat_endpoint_resolution_and_idempotency(
    raw_url: str,
    expected: str,
) -> None:
    resolved = resolve_decision_endpoint(raw_url, protocol="openai_chat")
    assert resolved == expected
    assert "/v1/v1" not in resolved
    assert "/chat/completions/chat/completions" not in resolved
    assert resolve_decision_endpoint(resolved, protocol="openai_chat") == expected


def test_openai_chat_profile_headers_and_config_schema_and_masking() -> None:
    cfg = JevConfig(
        base_url="https://api.deepseek.com",
        api_key="sk-deepseek-secret-123",
        model="deepseek-chat",
        protocol="openai_chat",
        timeout_sec=6.0,
        openai_chat_max_tokens=256,
        openai_chat_temperature=0.0,
        openai_chat_extra_body={"thinking": {"type": "disabled"}},
    )
    profile = resolve_decision_profile(cfg)
    assert profile.protocol == "openai_chat"
    assert profile.endpoint_url == "https://api.deepseek.com/v1/chat/completions"
    assert profile.model == "deepseek-chat"
    assert profile.headers["Authorization"] == "Bearer sk-deepseek-secret-123"
    assert "X-Secret" not in profile.headers
    assert "x-secret" not in {k.lower() for k in profile.headers}

    schema = AppConfig.model_json_schema()
    jev_props = schema["$defs"]["JevConfig"]["properties"]
    assert "openai_chat" in jev_props["protocol"]["enum"]
    assert "deepseek-chat" in jev_props["protocol"]["description"]
    assert "5.0~8.0" in jev_props["protocol"]["description"]
    assert "5.0~8.0" in jev_props["timeout_sec"]["description"]

    app_cfg = AppConfig(jev=cfg)
    masked = mask_config_secrets(app_cfg.model_dump(mode="json"))
    assert masked["jev"]["api_key"] != "sk-deepseek-secret-123"
    assert masked["jev"]["protocol"] == "openai_chat"
    assert masked["jev"]["openai_chat_extra_body"] == {"thinking": {"type": "disabled"}}


def test_probability_coercion_and_json_extraction_variants() -> None:
    assert _coerce_openai_chat_probability({"probability": 0.8}) == pytest.approx(0.8)
    assert _coerce_openai_chat_probability(
        {"answer": True, "probability": 0.8}
    ) == pytest.approx(0.8)
    assert _coerce_openai_chat_probability({"answer": False}) == pytest.approx(0.0)
    assert _coerce_openai_chat_probability(0.8) == pytest.approx(0.8)
    assert _coerce_openai_chat_probability(80) == pytest.approx(0.8)
    assert _coerce_openai_chat_probability("75%") == pytest.approx(0.75)
    assert _coerce_openai_chat_probability(True) == pytest.approx(1.0)
    assert _coerce_openai_chat_probability(False) == pytest.approx(0.0)
    assert _coerce_openai_chat_probability(150) == pytest.approx(1.0)
    assert _coerce_openai_chat_probability(-0.4) == pytest.approx(0.0)
    assert _coerce_openai_chat_probability(float("nan")) is None

    bare = '{"answers": {"q1": {"probability": 0.7}}}'
    fenced = '好的，结果如下：\n```json\n{"answers": {"q1": {"probability": 0.7}}}\n```'
    embedded = '思考完毕 -> {"answers": {"q1": {"probability": 0.7}}} 完毕'
    for text in (bare, fenced, embedded):
        parsed = _parse_json_object_from_text(text)
        assert parsed == {"answers": {"q1": {"probability": 0.7}}}

    assert _parse_json_object_from_text("not json at all") is None
    assert _parse_json_object_from_text("[]") is None
    assert _parse_json_object_from_text("") is None


def test_normalize_openai_chat_answers_boolean_and_enum_variants() -> None:
    questions = {
        "flag_obj": {"type": "boolean", "instructions": "check"},
        "flag_pct": {"type": "noul", "instructions": "check"},
        "flag_bool": {"type": "predicate", "instructions": "check"},
        "mode": {"type": "enum", "options": ["default", "high"]},
        "bad_enum": {"type": "enum", "options": ["a", "b"]},
    }
    parsed = {
        "answers": {
            "flag_obj": {"answer": True, "probability": 0.82},
            "flag_pct": 65,
            "flag_bool": False,
            "mode": {"choice": "HIGH", "confidence": 0.9},
            "bad_enum": {"choice": "invalid_opt"},
        }
    }
    normalized = _normalize_openai_chat_answers(parsed, questions)
    assert normalized["flag_obj"] == {
        "probability": pytest.approx(0.82),
        "answer": True,
    }
    assert normalized["flag_pct"] == {
        "probability": pytest.approx(0.65),
        "answer": True,
    }
    assert normalized["flag_bool"] == {
        "probability": pytest.approx(0.0),
        "answer": False,
    }
    assert normalized["mode"] == {"choice": "high", "confidence": pytest.approx(0.9)}
    assert "bad_enum" not in normalized


def _make_chat_response(
    content: str,
    *,
    model: str = "deepseek-chat",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": usage or {},
    }


@pytest.mark.asyncio
async def test_openai_chat_evaluate_prefix_cache_usage_trace_and_extra_body() -> None:
    captured_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    usage_records: list[UsageRecord] = []

    responses = [
        _make_chat_response(
            '```json\n{"answers":{"should_reply":{"answer":true,"probability":0.84},'
            '"effort":{"choice":"HIGH","confidence":0.76}}}\n```',
            model="deepseek-chat",
            usage={
                "prompt_tokens": 500,
                "completion_tokens": 32,
                "prompt_cache_hit_tokens": 384,
            },
        ),
        _make_chat_response(
            '{"should_reply": 25, "effort": "default"}',
            model="gpt-4o-mini",
            usage={
                "prompt_tokens": 520,
                "completion_tokens": 18,
                "prompt_tokens_details": {"cached_tokens": 400},
            },
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), dict(request.headers), body))
        return httpx.Response(200, json=responses[len(captured_requests) - 1])

    cfg = JevConfig(
        base_url="https://api.deepseek.com",
        api_key="sk-secret-key-999",
        model="deepseek-chat",
        protocol="openai_chat",
        timeout_sec=6.0,
        openai_chat_max_tokens=200,
        openai_chat_temperature=0.1,
        openai_chat_extra_body={
            "thinking": {"type": "disabled"},
            "model": "must-not-override",
            "messages": [],
        },
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        client = JevClient(cfg, http_client=hc, usage_callback=usage_records.append)
        d1 = await client.evaluate(
            {
                "bot_name": "小光谱",
                "recent_messages": ["hi"],
                "latest_batch": ["帮我排查报错"],
            },
            include_should_reply=True,
        )
        d2 = await client.evaluate(
            {"bot_name": "小光谱", "recent_messages": ["yo"], "latest_batch": ["哈哈"]},
            include_should_reply=True,
        )

    assert d1.degraded is False
    assert d1.should_reply is True
    assert d1.reply_probability == pytest.approx(0.84)
    assert d1.effort == "high"
    assert d1.high_effort_probability == pytest.approx(0.76)
    assert d1.model == "deepseek-chat"
    assert d1.input_tokens == 500
    assert d1.input_payload is not None
    assert d1.raw_response is not None
    assert "sk-secret-key-999" not in json.dumps(d1.input_payload)
    assert "sk-secret-key-999" not in json.dumps(d1.raw_response)

    assert d2.degraded is False
    assert d2.should_reply is False
    assert d2.reply_probability == pytest.approx(0.25)
    assert d2.effort == "default"

    # Prefix Cache verification: system prompt is byte-identical across calls
    url1, headers1, body1 = captured_requests[0]
    _, _, body2 = captured_requests[1]
    assert url1 == "https://api.deepseek.com/v1/chat/completions"
    assert headers1["authorization"] == "Bearer sk-secret-key-999"
    assert body1["model"] == "deepseek-chat"
    assert body1["temperature"] == pytest.approx(0.1)
    assert body1["max_tokens"] == 200
    assert body1["response_format"] == {"type": "json_object"}
    assert body1["thinking"] == {"type": "disabled"}
    assert body1["messages"][0]["role"] == "system"
    assert body1["messages"][0]["content"] == body2["messages"][0]["content"]
    assert body1["messages"][1]["role"] == "user"
    assert body1["messages"][1]["content"] != body2["messages"][1]["content"]
    assert json.loads(body1["messages"][1]["content"])["latest_batch"] == [
        "帮我排查报错"
    ]

    # Usage & cache token reporting (DeepSeek + OpenAI standard)
    assert len(usage_records) == 2
    assert usage_records[0].kind == "jev"
    assert usage_records[0].scene == "jev_gate"
    assert usage_records[0].ok is True
    assert usage_records[0].input_tokens == 500
    assert usage_records[0].cached_tokens == 384
    assert usage_records[0].output_tokens == 32

    assert usage_records[1].kind == "jev"
    assert usage_records[1].ok is True
    assert usage_records[1].input_tokens == 520
    assert usage_records[1].cached_tokens == 400
    assert usage_records[1].output_tokens == 18


@pytest.mark.asyncio
async def test_openai_chat_rerank_continuity_sticker_and_diary_worth() -> None:
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        idx = len(captured_bodies) - 1
        if idx == 0:
            # rerank_memories (8 candidates -> max_tokens scales above 256)
            return httpx.Response(
                200,
                json=_make_chat_response(
                    json.dumps(
                        {
                            "answers": {
                                "m0": 0.2,
                                "m1": {"probability": 0.91},
                                "m2": 75,
                                "m3": False,
                                "m4": 0.55,
                                "m5": {"answer": True, "probability": 0.75},
                                "m6": 0.1,
                                "m7": 0.0,
                            }
                        }
                    )
                ),
            )
        if idx == 1:
            # evaluate_continuity
            return httpx.Response(
                200,
                json=_make_chat_response('{"answers": {"should_continue": 0.78}}'),
            )
        if idx == 2:
            # select_sticker
            return httpx.Response(
                200,
                json=_make_chat_response(
                    '{"answers": {"selected": {"choice": "C1", "confidence": 0.88}}}'
                ),
            )
        # evaluate_diary_worth
        return httpx.Response(
            200,
            json=_make_chat_response(
                '{"answers": {"s0": {"probability": 0.85}, '
                '"s1": {"probability": 0.12}}}'
            ),
        )

    cfg = JevConfig(
        base_url="https://api.deepseek.com/v1",
        api_key="sk-test",
        model="deepseek-chat",
        protocol="openai_chat",
        timeout_sec=6.0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        client = JevClient(cfg, http_client=hc)

        debug_rerank: dict[str, Any] = {}
        rerank = await client.rerank_memories(
            query="小明喜欢喝什么",
            candidates=[f"候选记忆 {i}" for i in range(8)],
            threshold=0.5,
            debug_out=debug_rerank,
        )
        assert rerank.degraded is False
        assert rerank.ranked_indices == (1, 2, 5, 4)
        assert rerank.scores[1] == pytest.approx(0.91)
        assert rerank.scores[2] == pytest.approx(0.75)
        assert captured_bodies[0]["max_tokens"] == 8 * 48 + 32
        assert "input_payload" in debug_rerank
        assert "raw_response" in debug_rerank

        cont = await client.evaluate_continuity(
            {
                "chat_type": "group",
                "idle_minutes": 5,
                "previous_tail": ["上次聊到拿铁"],
                "new_messages": ["对了冰美式也不错"],
            },
            threshold=0.55,
        )
        assert cont.degraded is False
        assert cont.should_continue is True
        assert cont.probability == pytest.approx(0.78)

        sticker = await client.select_sticker(
            query="开心摸头",
            reply_text="辛苦啦抱抱你",
            candidates=[
                {"description": "生气拍桌"},
                {"description": "温柔摸头抱抱"},
            ],
        )
        assert sticker.degraded is False
        assert sticker.selected_index == 1
        assert sticker.selected_key == "c1"
        assert sticker.probability == pytest.approx(0.88)

        diary = await client.evaluate_diary_worth(
            [{"session": "s0"}, {"session": "s1"}],
            instructions="判断 sessions[{index}] 是否值得写日记",
            true_desc="有意义",
            false_desc="无意义",
        )
        assert diary == {0: pytest.approx(0.85), 1: pytest.approx(0.12)}


@pytest.mark.asyncio
async def test_openai_chat_response_format_400_fallback_retry() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {"message": "response_format json_object is not supported"}
                },
            )
        return httpx.Response(
            200,
            json=_make_chat_response(
                '{"answers": {"should_reply": 0.9, "effort": "default"}}'
            ),
        )

    cfg = JevConfig(
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="custom-model",
        protocol="openai_chat",
        timeout_sec=5.0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        client = JevClient(cfg, http_client=hc)
        decision = await client.evaluate(
            {"bot_name": "bot", "recent_messages": [], "latest_batch": ["hello"]},
            include_should_reply=True,
        )

    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]
    assert decision.degraded is False
    assert decision.should_reply is True
    assert decision.effort == "default"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response_factory",
    [
        lambda: httpx.Response(200, json=_make_chat_response("完全不是JSON")),
        lambda: httpx.Response(200, json=_make_chat_response("")),
        lambda: httpx.Response(200, json={"choices": []}),
        lambda: httpx.Response(200, text="<html>502 Bad Gateway</html>"),
        lambda: httpx.Response(500, json={"error": "server error"}),
        lambda: httpx.Response(
            200,
            json=_make_chat_response(
                '{"answers": {"should_reply": 0.9, "effort": "not_a_valid_option"}}'
            ),
        ),
    ],
)
async def test_openai_chat_invalid_responses_fail_closed(response_factory: Any) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return response_factory()

    cfg = JevConfig(
        base_url="https://api.deepseek.com",
        api_key="sk-test",
        model="deepseek-chat",
        protocol="openai_chat",
        timeout_sec=5.0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        client = JevClient(cfg, http_client=hc)
        decision = await client.evaluate(
            {"bot_name": "bot", "recent_messages": [], "latest_batch": ["hi"]},
            include_should_reply=True,
        )

    assert decision.degraded is True
    assert decision.should_reply is False
    assert decision.effort == "default"


@pytest.mark.asyncio
async def test_existing_system_one_and_openai_decision_zero_regression() -> None:
    # Default JevConfig protocol remains "auto" -> system_one on OpenRouter
    default_cfg = JevConfig(api_key="sk-or")
    assert default_cfg.protocol == "auto"
    assert resolve_decision_profile(default_cfg).protocol == "system_one"

    # Explicit system_one
    def s1_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "answers": {
                    "should_reply": {"noul": 0.72},
                    "effort": {"choice": "default", "confidence": 0.9},
                },
                "usage": {"input_tokens": 120, "cached_tokens": 40},
            },
        )

    s1_cfg = JevConfig(
        base_url="https://openrouter.ai/api/alpha/decisions",
        api_key="sk-or",
        protocol="system_one",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(s1_handler)) as hc:
        s1_client = JevClient(s1_cfg, http_client=hc)
        res = await s1_client.evaluate(
            {"bot_name": "bot", "recent_messages": [], "latest_batch": ["hello"]},
            include_should_reply=True,
        )
    assert res.degraded is False
    assert res.should_reply is True
    assert res.effort == "default"

    # Explicit openai_decision
    def od_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-decision",
                "answers": [
                    {"name": "should_reply", "type": "predicate", "probability": 0.8},
                    {
                        "name": "effort",
                        "type": "choice",
                        "choice": "high",
                        "confidence": 0.85,
                        "probabilities": [
                            {"value": "default", "probability": 0.15},
                            {"value": "high", "probability": 0.85},
                        ],
                    },
                ],
                "usage": {"input_tokens": 100},
            },
        )

    od_cfg = JevConfig(
        base_url="https://api.openai.com/v1",
        api_key="sk-openai",
        model="gpt-decision",
        protocol="openai_decision",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(od_handler)) as hc:
        od_client = JevClient(od_cfg, http_client=hc)
        res2 = await od_client.evaluate(
            {"bot_name": "bot", "recent_messages": [], "latest_batch": ["debug"]},
            include_should_reply=True,
        )
    assert res2.degraded is False
    assert res2.should_reply is True
    assert res2.effort == "high"
