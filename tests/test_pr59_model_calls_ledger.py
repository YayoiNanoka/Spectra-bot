"""Regression tests for PR #59: model_calls ledger, LLM/Vision, and WebUI APIs."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import io
import json
import time
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI
from PIL import Image
from tenacity import wait_none

from spectra.bot import SpectraBot
from spectra.config import AppConfig, LLMConfig, VisionConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.director import DirectorClient
from spectra.llm import LLMClient, ToolSpec
from spectra.messages import MessageStore
from spectra.model_calls import ModelCallStore, capture_model_call_ids
from spectra.model_transport import (
    ModelCallEvent,
    TokenUsage,
    get_global_model_call_observer,
    model_call_scope,
    serialize_sdk_object,
)
from spectra.napcat import NapCatAdapter
from spectra.trace import TraceEntry, TracePayloadStore
from spectra.vision import ImageCaptioner
from spectra.webui import create_webui_app


def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (120, 40, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def _cmpl(content: Any, model: str = "deepseek-chat", **kw: Any) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    for src, dst in (("reasoning", "reasoning_content"), ("tool_calls", "tool_calls")):
        if kw.get(src):
            msg[dst] = kw[src]
    choice = {"index": 0, "message": msg, "finish_reason": kw.get("finish", "stop")}
    usage = kw.get("usage", {"prompt_tokens": 20, "completion_tokens": 10})
    return {
        "id": "cmpl",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [choice],
        "usage": usage,
    }


def _ev(**kw: Any) -> ModelCallEvent:
    base = ModelCallEvent(
        "chat_reply",
        "chat_reply",
        "openai_chat",
        "api.example.invalid",
        "/v1/chat/completions",
        "deepseek-chat",
        "ok",
        200,
        time.time(),
        42.5,
        TokenUsage(120, 80, 30, 10, 150),
        {"model": "deepseek-chat", "messages": []},
        None,
        "",
        "hi",
        "",
        "",
        "t1",
        "group:100",
    )
    return dataclasses.replace(base, **kw) if kw else base


def _mk_sdk(
    handler: Any,
    *,
    api_key: str = "sk-test",
    base_url: str = "https://api.example.invalid/v1",
) -> tuple[httpx.AsyncClient, AsyncOpenAI]:
    hc = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sdk = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=hc, max_retries=0)
    return hc, sdk


def test_model_call_store_roundtrip_sanitize_prune_badges_and_filters(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    store = ModelCallStore(db_path, max_rows=3, prune_every=1)
    try:
        b64 = base64.b64encode(_jpeg()).decode("ascii")
        cid1 = store.record(
            _ev(
                scene="vision_inbound",
                role_label="vision",
                trace_id=None,
                request_payload={
                    "api_key": "sk-secret-123456",
                    "image": f"data:image/jpeg;base64,{b64}",
                },
                response_payload={"choices": [{"message": {"content": "cat"}}]},
                output_text="cat",
                reasoning_content="saw a cat",
            )
        )
        assert isinstance(cid1, int) and cid1 > 0
        assert store.attach_trace_id([cid1], "trace-a", "group:100") == 1
        det = store.get_call_detail(cid1)
        assert det is not None and det["trace_id"] == "trace-a"
        assert det["request"]["api_key"] == "[REDACTED]"
        assert "<omitted base64 image: image/jpeg" in det["request"]["image"]
        assert det["reasoning_content"] == "saw a cat" and det["output_text"] == "cat"

        cid2 = store.record(
            _ev(
                scene="memory_extract",
                trace_id=None,
                status="http_error",
                http_status=500,
                error_code="http_500",
                error_body="boom",
            )
        )
        cid3 = store.record(_ev(scene="chat_reply", trace_id="trace-a"))
        assert cid2 and cid3
        badges = store.get_badges_by_trace_ids(["trace-a", "missing"])
        assert [b["id"] for b in badges["trace-a"]] == [cid1, cid3]
        assert badges["missing"] == [] and "request" not in badges["trace-a"][0]
        assert [r["id"] for r in store.list_calls(background_only=True)] == [cid2]
        assert [r["id"] for r in store.list_calls(errors_only=True)] == [cid2]
        assert [r["id"] for r in store.list_calls(before_id=cid3)] == [cid2, cid1]

        assert store.record(_ev(scene="signature", trace_id=None, session_key="sig"))
        # Protected rows (cid2, signature) live in the protected bucket; adding 2 more
        # normal rows (total 4 > max_rows=3) evicts the oldest normal row (cid1).
        assert store.record(_ev(scene="director", trace_id="trace-b"))
        assert store.record(_ev(scene="chat_reply", trace_id="trace-b"))
        assert store.get_call_detail(cid1) is None
        assert store.get_call_detail(cid2) is not None
        assert store.get_call_detail(cid3) is not None
    finally:
        store.close()


async def test_llm_tool_loop_deepseek_cache_and_error_events() -> None:
    events: list[ModelCallEvent] = []
    step = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if json.loads(req.content)["model"] == "bad-model":
            return httpx.Response(502, json={"error": {"message": "sk-leak999999999"}})
        if step == 1:
            tc = {
                "id": "tc_1",
                "type": "function",
                "function": {"name": "ping", "arguments": "{}"},
            }
            u = {
                "prompt_tokens": 100,
                "prompt_cache_hit_tokens": 75,
                "completion_tokens": 20,
            }
            return httpx.Response(
                200,
                json=_cmpl(
                    None,
                    reasoning="think",
                    finish="tool_calls",
                    tool_calls=[tc],
                    usage=u,
                ),
            )
        u2 = {
            "prompt_tokens": 150,
            "prompt_cache_hit_tokens": 120,
            "completion_tokens": 10,
        }
        return httpx.Response(200, json=_cmpl("pong done", usage=u2))

    hc, sdk = _mk_sdk(
        handler, api_key="sk-leak999999999", base_url="https://api.deepseek.com/v1"
    )
    try:
        llm = LLMClient(
            LLMConfig(
                api_key="sk-leak999999999",
                base_url="https://api.deepseek.com/v1",
                model="deepseek-chat",
                max_retries=1,
            ),
            openai_client=sdk,
            retry_wait=wait_none(),
        )
        tool = ToolSpec("ping", "p", {"type": "object", "properties": {}}, lambda: "ok")
        with model_call_scope(trace_id="tr-loop", session_key="group:7", sink=events):
            res = await llm.run_tool_loop(
                [{"role": "user", "content": "hi"}], tools=[tool], scene="chat_reply"
            )
        assert res.content == "pong done"
        assert (res.usage.input_cached, res.usage.input_other) == (195, 55)
        assert [e.role_label for e in events] == [
            "chat_reply:step1",
            "chat_reply:step2",
        ]
        assert events[0].usage.cached_tokens == 75 and events[0].tool_calls is not None
        assert (
            events[0].reasoning_content == "think"
            and events[1].output_text == "pong done"
        )
        assert all(e.trace_id == "tr-loop" for e in events)

        errs: list[ModelCallEvent] = []
        llm2 = LLMClient(
            LLMConfig(
                api_key="sk-leak999999999",
                model="bad-model",
                fallback_model="deepseek-chat",
                max_retries=1,
            ),
            openai_client=sdk,
            retry_wait=wait_none(),
        )
        with model_call_scope(trace_id="tr-fb", session_key="group:7", sink=errs):
            assert (
                await llm2.complete([{"role": "user", "content": "hi"}])
            ).content == "pong done"
        assert (
            len(errs) == 2
            and errs[0].status == "http_error"
            and errs[0].http_status == 502
        )
        assert "sk-leak" not in errs[0].error_body and errs[1].role_label.endswith(
            ":fallback"
        )
    finally:
        await hc.aclose()


async def test_vision_emits_sanitized_event_and_defaults_low_effort() -> None:
    bodies, events = [], []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        u = {
            "prompt_tokens": 80,
            "prompt_cache_hit_tokens": 20,
            "completion_tokens": 12,
        }
        return httpx.Response(200, json=_cmpl("紫色方块", model="vlm-t", usage=u))

    assert VisionConfig().reasoning_effort == "none"
    db = Database(":memory:")
    await db.connect()
    hc, sdk = _mk_sdk(handler, api_key="sk-vis")
    try:
        cap = ImageCaptioner(
            db,
            VisionConfig(enabled=True, api_key="sk-vis", model="vlm-t"),
            openai_client=sdk,
            retry_wait=wait_none(),
        )
        await cap.init()
        src = "base64://" + base64.b64encode(_jpeg()).decode("ascii")
        with model_call_scope(session_key="group:9", sink=events):
            assert await cap.caption(src) == "紫色方块"
        assert bodies[0]["reasoning_effort"] == "none"
        assert len(events) == 1 and events[0].usage.cached_tokens == 20
        url = events[0].request_payload["messages"][0]["content"][1]["image_url"]["url"]
        assert url.startswith("<omitted base64 image: image/jpeg")
        await cap.close()
    finally:
        await hc.aclose()
        await db.close()


async def test_inbound_vision_director_speaker_share_trace_and_bg_clears_trace(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    cfg = AppConfig()
    cfg.db.path, cfg.trace.path = str(db_path), tmp_path / "traces.jsonl"
    cfg.trace.enabled = cfg.trace.capture_payloads = cfg.vision.enabled = True
    cfg.access.group_whitelist = ["100"]
    cfg.vision.api_key, cfg.vision.model = "sk-v", "vlm-1"
    cfg.director.api_key, cfg.director.model = "sk-d", "dir-1"
    cfg.director.base_url = "https://dir.example.invalid/v1"
    cfg.llm.api_key, cfg.llm.model = "sk-l", "llm-1"
    cfg.memory.enabled = cfg.diary.enabled = cfg.proactive.enabled = False
    cfg.stickers.enabled = False

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        m = body.get("model", "")
        if m == "vlm-1":
            txt = '{"category":"other","summary":"一只猫","ocr_text":""}'
        elif m == "dir-1":
            mid = json.loads(body["messages"][-1]["content"])["pending_messages"][0][
                "id"
            ]
            ann = {
                "msg_id": mid,
                "completeness": "complete",
                "addressee": "open_to_group",
                "topic_op": {"op": "none"},
            }
            dec = {
                "action": "reply",
                "target_msg_id": mid,
                "should_quote": False,
                "effort": "default",
                "reply_aspects": ["猫"],
                "reason": "ok",
            }
            txt = json.dumps({"annotations": [ann], "decision": dec})
        else:
            txt = "好可爱的猫！"
        return httpx.Response(200, json=_cmpl(txt, model=m))

    hc, sdk = _mk_sdk(handler)
    db = Database(db_path)
    await db.connect()
    cap = ImageCaptioner(db, cfg.vision, openai_client=sdk, retry_wait=wait_none())
    llm = LLMClient(cfg.llm, openai_client=sdk, retry_wait=wait_none())
    director = DirectorClient(cfg.director, http_client=hc)
    msg_store = MessageStore(db)
    await msg_store.init()

    class _StubAdapter(NapCatAdapter):
        def __init__(self) -> None:
            super().__init__(cfg, msg_store, captioner=cap)
            self.sent: list[str] = []

        async def send_reply(self, text: str, *args: Any, **kwargs: Any) -> int | None:
            self.sent.append(str(text))
            return 1

    adapter, prev_obs = _StubAdapter(), get_global_model_call_observer()
    bot = SpectraBot(
        cfg,
        db=db,
        captioner=cap,
        llm_client=llm,
        director_client=director,
        adapter=adapter,
    )
    try:
        await bot.start()
        assert bot.model_call_store is not None
        assert get_global_model_call_observer() == bot.model_call_store.record
        src = "base64://" + base64.b64encode(_jpeg()).decode("ascii")
        evt = {
            "post_type": "message",
            "message_type": "group",
            "self_id": "999",
            "group_id": "100",
            "user_id": "200",
            "message_id": "m-u1",
            "time": 1700000100,
            "sender": {"nickname": "Alice"},
            "message": [{"type": "image", "data": {"url": src}}],
        }
        inbound = await adapter.handle_event(evt)
        assert inbound is not None and len(inbound.vision_call_ids) == 1
        for w in list(bot._director_workers.values()):
            await w
        assert adapter.sent == ["好可爱的猫！"]
        calls = bot.model_call_store.list_calls(session_key="group:100", limit=10)
        tids = {c["trace_id"] for c in calls}
        assert len(calls) == 4 and len(tids) == 1
        tid = next(iter(tids))
        assert isinstance(tid, str)
        scenes = [c["scene"] for c in bot.model_call_store.get_calls_by_trace_id(tid)]
        assert scenes == ["vision_inbound", "director", "chat_reply", "critic_gate"]
        with model_call_scope(trace_id=tid, session_key="group:100"):
            with model_call_scope(trace_id=None, session_key="group:100"):
                await llm.complete(
                    [{"role": "user", "content": "bg"}], scene="memory_extract"
                )
        bg = bot.model_call_store.list_calls(background_only=True)
        assert (
            len(bg) == 1
            and bg[0]["scene"] == "memory_extract"
            and bg[0]["trace_id"] is None
        )
    finally:
        await bot.close()
        assert get_global_model_call_observer() is prev_obs
        for obj in (director, cap, llm):
            await obj.close()
        await hc.aclose()
        await db.close()


async def test_webui_model_calls_and_trace_endpoints(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path, cfg.trace.path = str(tmp_path / "bot.db"), tmp_path / "traces.jsonl"
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)
    db = Database(tmp_path / "bot.db")
    await db.connect()
    msg_store, tp_store = MessageStore(db), TracePayloadStore(db)
    await msg_store.init()
    await tp_store.init()
    mc = ModelCallStore(tmp_path / "bot.db")

    try:
        uid = await msg_store.append_message(
            group_id="100",
            user_id="200",
            sender_name="Alice",
            role="user",
            content="hi",
            created_at=1700000000,
        )
        rid = await msg_store.append_message(
            group_id="100",
            user_id="999",
            sender_name="Bot",
            role="assistant",
            content="yo",
            created_at=1700000001,
        )
        entry = TraceEntry(
            "2026-01-01T00:00:01+00:00",
            "group:100",
            "100",
            "200",
            1,
            [uid],
            True,
            True,
            False,
            "reply",
            "default",
            10.0,
            trace_id="tr-web-1",
            reply_db_id=rid,
            has_payload=True,
        )
        await tp_store.save_payload(entry, {"gate": {"reason": "reply"}})
        c1 = mc.record(_ev(scene="director", trace_id="tr-web-1"))
        c2 = mc.record(_ev(scene="chat_reply", trace_id="tr-web-1"))
        c3 = mc.record(
            _ev(
                scene="diary_summary",
                trace_id=None,
                session_key="diary:1",
                status="http_error",
                http_status=500,
                error_code="http_500",
                error_body="err",
            )
        )
        assert c1 and c2 and c3
        app = create_webui_app(
            WebUIConfig(auth_token="tok-s"),
            config_path=cfg_path,
            message_store=msg_store,
            trace_payload_store=tp_store,
            model_call_store=mc,
        )
        cl, hdr = app.test_client(), {"Authorization": "Bearer tok-s"}

        async def _j(url: str) -> Any:
            r = await cl.get(url, headers=hdr)
            assert r.status_code == 200
            return await r.get_json()

        assert (await cl.get("/api/model-calls")).status_code == 401
        assert (await cl.get(f"/api/model-calls/{c1}")).status_code == 401
        m_full = (await _j("/api/chats/group:100/messages"))["messages"][-1]
        assert [b["id"] for b in m_full["call_badges"]] == [c1, c2]
        m_inc = (await _j(f"/api/chats/group:100/messages?after_id={uid}"))["messages"][
            0
        ]
        assert [b["id"] for b in m_inc["call_badges"]] == [c1, c2]
        d_noop = await _j(
            f"/api/chats/group:100/messages?after_id={rid}&since_msg_id={uid}"
        )
        assert d_noop["messages"] == []
        assert [b["id"] for b in d_noop["call_badges_by_trace_id"]["tr-web-1"]] == [
            c1,
            c2,
        ]
        d_tr = await _j("/api/traces/tr-web-1")
        assert [c["id"] for c in d_tr["model_calls"]] == [c1, c2]
        assert d_tr["model_calls"][0]["request"] is not None
        d_bg = await _j("/api/model-calls?background_only=1&errors_only=true")
        assert [c["id"] for c in d_bg["calls"]] == [c3] and not d_bg["has_more"]
        d_pg = await _j("/api/model-calls?limit=2")
        assert len(d_pg["calls"]) == 2 and d_pg["has_more"]
        assert d_pg["next_before_id"] == d_pg["calls"][-1]["id"]
        assert (await _j(f"/api/model-calls/{c3}"))["error_body"] == "err"
        assert (await cl.get("/api/model-calls/999999", headers=hdr)).status_code == 404
    finally:
        mc.close()
        await db.close()


async def test_review_edge_cases_openrouter_chunking_isolation_and_cycle_guard(
    tmp_path: Path,
) -> None:
    # 1. Vision on OpenRouter sends extra_body["reasoning"] without reasoning_effort.
    bodies, events = [], []

    def _or_handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json=_cmpl("openrouter猫", model="openai/gpt-4o"))

    db = Database(":memory:")
    await db.connect()
    hc, sdk = _mk_sdk(
        _or_handler, api_key="sk-or", base_url="https://openrouter.ai/api/v1"
    )
    try:
        cap = ImageCaptioner(
            db,
            VisionConfig(
                enabled=True,
                base_url="https://openrouter.ai/api/v1",
                api_key="sk-or",
                model="openai/gpt-4o",
            ),
            openai_client=sdk,
            retry_wait=wait_none(),
        )
        await cap.init()
        src = "base64://" + base64.b64encode(_jpeg()).decode("ascii")
        with model_call_scope(session_key="group:1", sink=events):
            assert await cap.caption(src) == "openrouter猫"
        assert "reasoning_effort" not in bodies[0]
        assert bodies[0]["reasoning"] == {"effort": "none"}
        assert "reasoning_effort" not in events[0].request_payload
        assert events[0].request_payload["reasoning"] == {"effort": "none"}
        await cap.close()
    finally:
        await hc.aclose()
        await db.close()

    # 2. >1000 trace_ids chunking, bool guard, and concurrent capture isolation.
    store = ModelCallStore(tmp_path / "chunk.db")
    c_first = store.record(_ev(trace_id="tid-0000"))
    c_last = store.record(_ev(trace_id="tid-1199"))
    assert c_first and c_last
    assert store.attach_trace_id([True], "tid-bool") == 0  # type: ignore[list-item]
    tids = [f"tid-{i:04d}" for i in range(1200)]
    badges = store.get_badges_by_trace_ids(tids)
    assert len(badges) == 1200
    assert [b["id"] for b in badges["tid-0000"]] == [c_first]
    assert [b["id"] for b in badges["tid-1199"]] == [c_last]

    async def _worker(tag: str) -> list[int]:
        bucket: list[int] = []
        with capture_model_call_ids(bucket):
            store.record(_ev(scene=f"vis-{tag}", trace_id=None))
            await asyncio.sleep(0)
            store.record(_ev(scene=f"vis-{tag}-2", trace_id=None))
        return bucket

    b1, b2 = await asyncio.gather(_worker("a"), _worker("b"))
    assert len(b1) == 2 and len(b2) == 2 and set(b1).isdisjoint(b2)
    store.close()

    # 3. serialize_sdk_object handles cycles and deep nesting safely.
    cyc: dict[str, Any] = {}
    cyc["self"] = cyc
    assert serialize_sdk_object(cyc) == {"self": "<circular reference>"}
    deep: Any = "leaf"
    for _ in range(30):
        deep = [deep]
    assert "<truncated: max depth exceeded>" in json.dumps(
        serialize_sdk_object(deep, max_depth=8)
    )
