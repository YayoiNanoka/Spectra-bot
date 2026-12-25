"""Tests for PR #40: usage metrics, uptime, mute summary, and WebUI APIs."""

from __future__ import annotations

import base64
import io
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import openai
import pytest
from PIL import Image
from tenacity import wait_none

from spectra.bot import SpectraBot
from spectra.config import (
    AppConfig,
    EmbeddingConfig,
    JevConfig,
    LLMConfig,
    VisionConfig,
    WebUIConfig,
    save_config,
)
from spectra.db import Database
from spectra.embedding import EmbeddingClient
from spectra.jev import JevClient
from spectra.llm import LLMClient, _extract_usage
from spectra.messages import MessageStore
from spectra.napcat import GroupMuteState, NapCatAdapter
from spectra.usage import UsageRecord, UsageStore
from spectra.vision import ImageCaptioner
from spectra.webui import create_webui_app


def _make_png_data_uri() -> tuple[bytes, str]:
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color=(80, 120, 200)).save(buf, format="PNG")
    raw = buf.getvalue()
    return raw, f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"


async def test_usage_store_idempotent_upsert_cache_hit_and_windows() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    now_ts = datetime(2026, 6, 15, 14, 30, tzinfo=tz).timestamp()

    async with Database(":memory:") as db:
        store = UsageStore(db)
        await store.init()
        await store.init()  # Idempotent

        t1 = datetime(2026, 6, 15, 10, 15, tzinfo=tz).timestamp()
        t2 = datetime(2026, 6, 15, 10, 45, tzinfo=tz).timestamp()
        await store.record(
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="gpt-5",
                input_tokens=1000,
                cached_tokens=400,
                output_tokens=200,
                reasoning_tokens=50,
                latency_ms=800.0,
                timestamp=t1,
            )
        )
        await store.record(
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="gpt-5",
                ok=False,
                input_tokens=100,
                cached_tokens=500,  # clamped to input_tokens=100
                output_tokens=-20,
                reasoning_tokens=-5,
                latency_ms=400.0,
                timestamp=t2,
            )
        )
        await store.record(
            UsageRecord(
                kind="vision",
                scene="vision_inbound",
                model="gpt-4o-mini",
                input_tokens=300,
                output_tokens=50,
                latency_ms=500.0,
                timestamp=t1,
            )
        )
        for _ in range(3):
            await store.record(
                UsageRecord(
                    kind="vision",
                    scene="vision_inbound",
                    model="gpt-4o-mini",
                    local_cache_hit=True,
                    latency_ms=9999.0,
                    input_tokens=9999,
                    timestamp=t2,
                )
            )

        # Cross-day boundary: 06-14 23:30 CST (yesterday) vs 06-15 00:30 CST (today)
        for rec in (
            UsageRecord(
                kind="jev",
                scene="jev_gate",
                model="jev-v1",
                input_tokens=80,
                latency_ms=50.0,
                timestamp=datetime(2026, 6, 15, 0, 30, tzinfo=tz).timestamp(),
            ),
            UsageRecord(
                kind="embedding",
                scene="embedding_memory",
                model="text-emb-3",
                input_tokens=200,
                latency_ms=120.0,
                timestamp=datetime(2026, 6, 14, 23, 30, tzinfo=tz).timestamp(),
            ),
            UsageRecord(
                kind="llm",
                scene="diary_summary",
                model="gpt-5",
                input_tokens=600,
                output_tokens=300,
                latency_ms=1000.0,
                timestamp=datetime(2026, 6, 5, 12, 0, tzinfo=tz).timestamp(),
            ),
            UsageRecord(
                kind="llm",
                scene="signature",
                model="gpt-5",
                input_tokens=500,
                output_tokens=100,
                latency_ms=900.0,
                timestamp=datetime(2026, 5, 6, 12, 0, tzinfo=tz).timestamp(),
            ),
        ):
            await store.record(rec)

        await store.record_safe(kind="invalid_kind", scene="x", model="m")
        with pytest.raises(ValueError):
            await store.query_summary(window="99d", now=now_ts)
        with pytest.raises(ValueError):
            await store.query_summary(kind="bogus", now=now_ts)

        today = await store.query_summary(
            window="today", kind="all", tz_name="Asia/Shanghai", now=now_ts
        )
        assert len(today["series"]) == 15
        assert today["series"][0]["label"] == "00:00"
        assert today["series"][-1]["label"] == "14:00"
        assert today["series"][0]["request_count"] == 1
        assert today["series"][10]["request_count"] == 3
        assert today["series"][10]["local_cache_hits"] == 3

        totals = today["totals"]
        assert totals["request_count"] == 4
        assert totals["success_count"] == 3
        assert totals["error_count"] == 1
        assert totals["local_cache_hits"] == 3
        assert totals["input_tokens"] == 1980
        assert totals["cached_tokens"] == 900
        assert totals["output_tokens"] == 250
        assert totals["reasoning_tokens"] == 50
        assert totals["total_tokens"] == 2230
        assert totals["cache_hit_rate"] == round(900 / 1980, 4)
        assert totals["avg_latency_ms"] == round((800 + 400 + 500 + 50) / 4, 1)

        vis = await store.query_summary(
            window="today", kind="vision", tz_name="Asia/Shanghai", now=now_ts
        )
        assert vis["totals"]["request_count"] == 1
        assert vis["totals"]["local_cache_hits"] == 3
        assert vis["totals"]["avg_latency_ms"] == 500.0

        assert [m["model"] for m in today["by_model"]] == [
            "gpt-5",
            "gpt-4o-mini",
            "jev-v1",
        ]
        assert [s["scene"] for s in today["by_scene"]] == [
            "chat_reply",
            "vision_inbound",
            "jev_gate",
        ]

        w7 = await store.query_summary(window="7d", tz_name="Asia/Shanghai", now=now_ts)
        assert len(w7["series"]) == 7 and w7["totals"]["request_count"] == 5
        assert w7["series"][-2]["label"] == "06-14"
        assert w7["series"][-1]["label"] == "06-15"

        w30 = await store.query_summary(
            window="30d", tz_name="Asia/Shanghai", now=now_ts
        )
        assert len(w30["series"]) == 30 and w30["totals"]["request_count"] == 6

        wall = await store.query_summary(
            window="all", tz_name="Asia/Shanghai", now=now_ts
        )
        assert wall["totals"]["request_count"] == 7
        assert wall["series"][0]["label"] == "2026-05-06"
        assert wall["series"][-1]["label"] == "2026-06-15"


def test_extract_usage_supports_anthropic_cache_and_reasoning_tokens() -> None:
    u1 = _extract_usage(
        {
            "prompt_tokens": 500,
            "completion_tokens": 120,
            "cache_read_input_tokens": 200,
            "completion_tokens_details": {"reasoning_tokens": 45},
        }
    )
    assert (
        u1.total_input,
        u1.input_cached,
        u1.input_other,
        u1.output,
        u1.reasoning,
    ) == (
        500,
        200,
        300,
        120,
        45,
    )
    u2 = _extract_usage(
        {
            "input_tokens": 300,
            "output_tokens": 80,
            "prompt_tokens_details": {"cached_tokens": 0},
            "cache_read_input_tokens": 150,
            "output_tokens_details": {"reasoning_tokens": 30},
        }
    )
    assert (u2.input_cached, u2.reasoning) == (150, 30)


async def test_llm_client_usage_success_fallback_and_scene() -> None:
    records: list[UsageRecord] = []

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            if kwargs["model"] == "primary-model":
                raise openai.APIConnectionError(
                    request=httpx.Request("POST", "https://example.test/v1/chat")
                )
            return SimpleNamespace(
                model="fallback-model-actual",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="你好呀", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage={
                    "prompt_tokens": 240,
                    "completion_tokens": 60,
                    "prompt_tokens_details": {"cached_tokens": 100},
                    "completion_tokens_details": {"reasoning_tokens": 15},
                },
            )

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        api_key="sk-test",
        model="primary-model",
        fallback_model="fallback-model",
        max_retries=1,
    )
    client = LLMClient(
        cfg,
        openai_client=fake_openai,  # type: ignore[arg-type]
        retry_wait=wait_none(),
        usage_callback=records.append,
    )

    res = await client.run_tool_loop(
        [{"role": "user", "content": "hi"}],
        session_key="group:123",
        scene="chat_reply",
    )
    assert res.content == "你好呀"
    assert res.model == "fallback-model-actual"
    assert res.usage.reasoning == 15
    assert len(records) == 2
    assert (records[0].model, records[0].ok, records[0].scene) == (
        "primary-model",
        False,
        "chat_reply",
    )
    assert (
        records[1].model,
        records[1].ok,
        records[1].input_tokens,
        records[1].cached_tokens,
        records[1].output_tokens,
        records[1].reasoning_tokens,
    ) == ("fallback-model-actual", True, 240, 100, 60, 15)

    records.clear()
    await client.complete([{"role": "user", "content": "hi"}], session_key="private:42")
    assert records[-1].scene == "chat_reply"


async def test_vision_captioner_usage_remote_cache_hit_and_sticker_scene() -> None:
    records: list[UsageRecord] = []
    raw_png, data_uri = _make_png_data_uri()
    calls = 0

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return SimpleNamespace(
                model="vision-model-v2",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"category":"meme","summary":"小猫","ocr_text":""}'
                        )
                    )
                ],
                usage={
                    "prompt_tokens": 512,
                    "completion_tokens": 48,
                    "prompt_tokens_details": {"cached_tokens": 64},
                },
            )

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = VisionConfig(
        enabled=True,
        api_key="sk-vision",
        model="vision-model",
        enable_typed_classification=True,
    )
    async with Database(":memory:") as db:
        captioner = ImageCaptioner(
            db,
            cfg,
            openai_client=fake_openai,  # type: ignore[arg-type]
            retry_wait=wait_none(),
            usage_callback=records.append,
        )
        await captioner.init()

        r1 = await captioner.analyze_inbound_image(data_uri)
        r2 = await captioner.analyze_inbound_image(data_uri)
        s1 = await captioner.analyze_image_bytes(raw_png, prompt="describe sticker")

    assert r1 is not None and r2 == r1 and s1 is not None and calls == 2
    assert [(r.kind, r.scene, r.local_cache_hit) for r in records] == [
        ("vision", "vision_inbound", False),
        ("vision", "vision_inbound", True),
        ("vision", "vision_sticker", False),
    ]
    assert (
        records[0].model,
        records[0].input_tokens,
        records[0].cached_tokens,
        records[0].output_tokens,
    ) == ("vision-model-v2", 512, 64, 48)


async def test_embedding_client_usage_success_and_error() -> None:
    records: list[UsageRecord] = []
    responses: list[httpx.Response] = [
        # First call: transient 503 then 200 -> must emit only ONE ok=True record!
        httpx.Response(503, text="temporary outage"),
        httpx.Response(
            200,
            json={
                "model": "text-embedding-3-small",
                "data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}],
                "usage": {"prompt_tokens": 42, "total_tokens": 42},
            },
        ),
        # Second call: 2x 503 exhausts retries -> must emit only ONE ok=False record!
        httpx.Response(503, text="still down"),
        httpx.Response(503, text="still down"),
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    cfg = EmbeddingConfig(
        api_key="sk-emb",
        base_url="https://api.example.test/v1",
        model="text-embedding-3-small",
        max_retries=1,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        client = EmbeddingClient(
            cfg, http_client=http, retry_wait=wait_none(), usage_callback=records.append
        )
        assert await client.embed_one("hello", scene="embedding_memory") is not None
        assert await client.embed_one("fail", scene="embedding_sticker") is None

    assert [(r.kind, r.scene, r.ok, r.input_tokens) for r in records] == [
        ("embedding", "embedding_memory", True, 42),
        ("embedding", "embedding_sticker", False, 0),
    ]


async def test_jev_client_usage_all_five_operations_and_error() -> None:
    records: list[UsageRecord] = []
    fail_next = False

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal fail_next
        if fail_next:
            fail_next = False
            return httpx.Response(503, text="unavailable")
        q_keys = set((json.loads(request.content)["questions"] or {}).keys())
        if "should_reply" in q_keys:
            ans: dict[str, Any] = {
                "should_reply": {"noul": 0.9},
                "effort": {
                    "choice": "default",
                    "probabilities": {"default": 0.8, "high": 0.2},
                },
            }
        elif "should_continue" in q_keys:
            ans = {"should_continue": {"noul": 0.8}}
        elif "m0" in q_keys:
            ans = {"m0": {"noul": 0.9}}
        elif "selected" in q_keys:
            ans = {"selected": {"choice": "c0", "confidence": 0.9}}
        else:
            ans = {"s0": {"noul": 0.85}}
        return httpx.Response(
            200,
            json={
                "model": "jev-mini-v1",
                "answers": ans,
                "usage": {"input_tokens": 75, "output_tokens": 12},
            },
        )

    cfg = JevConfig(
        enabled=True,
        api_key="sk-jev",
        base_url="https://jev.example.test",
        model="jev-mini",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        client = JevClient(cfg, http_client=http, usage_callback=records.append)
        assert not (
            await client.evaluate({"bot_name": "Spectra"}, include_should_reply=True)
        ).degraded
        assert not (await client.evaluate_continuity({"chat_type": "group"})).degraded
        assert not (
            await client.rerank_memories(query="coffee", candidates=["likes coffee"])
        ).degraded
        assert not (
            await client.select_sticker(
                query="happy",
                reply_text="yay",
                candidates=[{"description": "happy cat"}],
            )
        ).degraded
        assert await client.evaluate_diary_worth(
            [{"session_key": "group:1", "digest": "fun"}],
            instructions="worth?",
            true_desc="yes",
            false_desc="no",
        ) == {0: 0.85}
        fail_next = True
        assert (
            await client.evaluate({"bot_name": "Spectra"}, include_should_reply=True)
        ).degraded

    assert [
        (r.scene, r.ok, r.model, r.input_tokens, r.output_tokens) for r in records
    ] == [
        ("jev_gate", True, "jev-mini-v1", 75, 12),
        ("jev_continuity", True, "jev-mini-v1", 75, 12),
        ("jev_rerank", True, "jev-mini-v1", 75, 12),
        ("jev_sticker", True, "jev-mini-v1", 75, 12),
        ("jev_diary", True, "jev-mini-v1", 75, 12),
        ("jev_gate", False, "jev-mini", 0, 0),
    ]


async def test_bot_uptime_and_usage_store_wiring(tmp_path: Path) -> None:
    clock = [1_700_000_000.0]
    cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        vision={"enabled": False},
        memory={"enabled": False},
        stickers={"enabled": False},
        proactive={"enabled": False},
        diary={"enabled": False},
        signature={"enabled": False},
        web_search={"enabled": False},
        trace={"enabled": False},
        session={"prompts_dir": tmp_path / "prompts"},
    )
    bot = SpectraBot(cfg, wall_clock_fn=lambda: clock[0])
    assert bot.started_at is None and bot.get_uptime_seconds() is None

    await bot.start()
    try:
        assert bot.started_at == 1_700_000_000.0
        assert bot.get_uptime_seconds() == 0.0
        assert bot.usage_store is not None
        assert bot.llm_client is not None
        assert bot.llm_client._usage_callback == bot._record_usage_with_context
        assert bot.jev_client is not None
        assert bot.jev_client._usage_callback == bot._record_usage_with_context
        assert bot.embedding_client is not None
        assert bot.embedding_client._usage_callback == bot._record_usage_with_context
        clock[0] += 123.5
        assert bot.get_uptime_seconds() == 123.5
    finally:
        await bot.close()

    assert bot.started_at is None and bot.get_uptime_seconds() is None


async def test_napcat_get_muted_groups_summary() -> None:
    now_ts = 1_700_001_000.0
    async with Database(":memory:") as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        adapter = NapCatAdapter(AppConfig(), msg_store, wall_clock_fn=lambda: now_ts)
        adapter._group_name_cache["20002"] = "测试二群"
        adapter._group_name_cache["10001"] = "测试一群"
        adapter._self_muted_groups["20002"] = GroupMuteState(
            group_id="20002",
            kind="self",
            muted_until=now_ts + 305.9,
            operator_id="999",
            operator_name="管理员A",
            duration_sec=600,
            muted_at=now_ts - 294.1,
        )
        adapter._whole_muted_groups["10001"] = GroupMuteState(
            group_id="10001",
            kind="whole",
            muted_until=None,
            operator_id="888",
            operator_name="群主",
            duration_sec=0,
            muted_at=now_ts - 60.0,
        )

        summary = adapter.get_muted_groups_summary(now=now_ts)
        assert [item["group_id"] for item in summary] == ["10001", "20002"]
        assert summary[0]["group_name"] == "测试一群"
        assert summary[0]["kind"] == "whole" and summary[0]["remaining_sec"] is None
        assert summary[1]["group_name"] == "测试二群"
        assert summary[1]["kind"] == "self" and summary[1]["remaining_sec"] == 305

        # Explicit now past self mute expiry filters it out (or falls back to whole)
        expired_summary = adapter.get_muted_groups_summary(now=now_ts + 400.0)
        assert [item["group_id"] for item in expired_summary] == ["10001"]
        adapter._whole_muted_groups["20002"] = GroupMuteState(
            group_id="20002", kind="whole", muted_until=None, muted_at=now_ts
        )
        fallback_summary = adapter.get_muted_groups_summary(now=now_ts + 400.0)
        assert [
            (i["group_id"], i["kind"], i["remaining_sec"]) for i in fallback_summary
        ] == [
            ("10001", "whole", None),
            ("20002", "whole", None),
        ]


async def test_webui_usage_and_overview_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "webui_usage.db"
    cfg_path = tmp_path / "config.json"
    save_config(
        AppConfig(
            db={"path": db_path},
            webui={"enabled": True, "auth_token": "secret-tok"},
            session={"prompts_dir": tmp_path / "prompts", "timezone": "Asia/Shanghai"},
            trace={"enabled": False},
        ),
        cfg_path,
    )

    async with Database(db_path) as db:
        usage_store = UsageStore(db)
        await usage_store.init()
        await usage_store.record(
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="gpt-5",
                input_tokens=400,
                cached_tokens=100,
                output_tokens=100,
                reasoning_tokens=20,
                latency_ms=350.0,
            )
        )
        await usage_store.record(
            UsageRecord(
                kind="jev",
                scene="jev_gate",
                model="jev-v1",
                input_tokens=50,
                latency_ms=40.0,
            )
        )

        class _StubAdapter:
            def get_connection_status(self) -> dict[str, Any]:
                return {"ws_connected": True, "qq_online": True}

            def get_muted_groups_summary(self) -> list[dict[str, Any]]:
                return [
                    {
                        "group_id": "10001",
                        "group_name": "禁言测试群",
                        "kind": "self",
                        "remaining_sec": 120,
                        "duration_sec": 300,
                        "muted_at": 1700000000.0,
                        "muted_until": 1700000300.0,
                        "operator_id": "999",
                        "operator_name": "Admin",
                    }
                ]

        app = create_webui_app(
            WebUIConfig(auth_token="secret-tok"),
            config_path=cfg_path,
            bot_running=True,
            usage_store=usage_store,
            uptime_provider=lambda: (1700000000.0, 3661.25),
            adapter=_StubAdapter(),  # type: ignore[arg-type]
        )
        headers = {"Authorization": "Bearer secret-tok"}

        async with app.test_app():
            c = app.test_client()
            assert (await c.get("/api/usage")).status_code == 401
            assert (
                await c.get("/api/usage?window=invalid", headers=headers)
            ).status_code == 400
            assert (
                await c.get("/api/usage?kind=invalid", headers=headers)
            ).status_code == 400

            for w in ("today", "7d", "30d", "all"):
                resp = await c.get(f"/api/usage?window={w}", headers=headers)
                assert resp.status_code == 200
                data = await resp.get_json()
                assert data["window"] == w
                assert data["totals"]["request_count"] == 2
                assert data["totals"]["total_tokens"] == 550

            jev = await (
                await c.get("/api/usage?window=today&kind=jev", headers=headers)
            ).get_json()
            assert jev["kind"] == "jev" and jev["totals"]["request_count"] == 1

            ov = await (await c.get("/api/overview", headers=headers)).get_json()
            assert ov["started_at"] == 1700000000.0 and ov["uptime_sec"] == 3661.2
            assert ov["muted_groups"][0]["group_name"] == "禁言测试群"
            assert ov["status"]["uptime_sec"] == 3661.2
            assert ov["status"]["muted_groups"] == ov["muted_groups"]
            assert ov["today_usage"]["total_tokens"] == 550

    # Standalone --webui-only mode lazily opens UsageStore from DB
    standalone = create_webui_app(
        WebUIConfig(auth_token=""), config_path=cfg_path, bot_running=False
    )
    async with standalone.test_app():
        sc = standalone.test_client()
        s_data = await (await sc.get("/api/usage?window=all")).get_json()
        assert s_data["totals"]["request_count"] == 2
        s_ov = await (await sc.get("/api/overview")).get_json()
        assert s_ov["uptime_sec"] is None and s_ov["muted_groups"] == []
        assert s_ov["today_usage"]["request_count"] == 2
