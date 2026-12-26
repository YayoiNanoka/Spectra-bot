"""Tests for PR #132: SSE timeout fix, concurrent read-only tools & vision speedup."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import spectra.webui as webui_mod
from spectra.config import AppConfig, LLMConfig, StickerConfig, WebUIConfig
from spectra.db import Database
from spectra.llm import LLMResponse, ToolCall
from spectra.sticker_agent import (
    _READ_ONLY_TOOLS,
    MAX_VISION_IMAGES_PER_TURN,
    STICKER_AGENT_SYSTEM_PROMPT,
    VISION_CONCURRENCY,
    StickerAgentStore,
    StickerCopilotAgent,
)
from spectra.stickers import StickerStore
from spectra.webui import STICKER_AGENT_TURN_TIMEOUT_SEC, create_webui_app


def _make_png_bytes(seed: int) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (36, 36), color=(120, 140, 160))
    px = img.load()
    assert px is not None
    state = (seed + 1) * 0x9E3779B9
    for by in range(8):
        for bx in range(9):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            lum = (state >> 24) & 0xFF
            for dy in range(4):
                for dx in range(4):
                    px[bx * 4 + dx, by * 4 + dy] = (
                        lum,
                        (lum + seed * 17) % 256,
                        (lum + seed * 31) % 256,
                    )
    img.save(buf, format="PNG")
    return buf.getvalue()


async def _seed_sticker(
    store: StickerStore,
    *,
    seed: int,
    description: str = "",
    category: str = "daily",
) -> Any:
    rec, status = await store.add_sticker_bytes(
        _make_png_bytes(seed),
        description=description or f"测试表情包 #{seed}",
        category=category,
        ocr_text="",
        emotion_tags=["开心"],
        usage_scenarios=["日常"],
        source="manual",
    )
    assert status == "added"
    return rec


class _FakeLLMClient:
    def __init__(
        self,
        responses: list[LLMResponse],
        *,
        delay_sec: float = 0.0,
    ) -> None:
        self._responses = list(responses)
        self._delay_sec = delay_sec
        self.config = LLMConfig(
            api_key="sk-test",
            model="gpt-test",
            api_format="openai",
            default_max_tokens=4096,
        )
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = (),
        scene: str = "",
        role_label: str = "",
        session_key: str | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        if self._delay_sec > 0:
            await asyncio.sleep(self._delay_sec)
        self.calls.append(
            {
                "messages": list(messages),
                "tool_names": [t.name for t in tools],
                "max_tokens": max_tokens,
            }
        )
        if not self._responses:
            return LLMResponse(content="完成。", model=self.config.model)
        return self._responses.pop(0)


class _TrackingCaptioner:
    """Fake ImageCaptioner tracking concurrency, total calls, and per-call delay."""

    def __init__(
        self,
        *,
        delay_by_hint: dict[str, float] | None = None,
        default_delay: float = 0.04,
    ) -> None:
        self.config = LLMConfig(
            api_key="sk-vision",
            model="vision-test",
            api_format="openai",
        )
        self._delay_by_hint = dict(delay_by_hint or {})
        self._default_delay = default_delay
        self.active = 0
        self.max_active = 0
        self.total_calls = 0

    async def analyze_image_bytes(
        self,
        raw_bytes: bytes,
        *,
        prompt: str = "",
        include_montage_note: bool = False,
        scene: str = "",
    ) -> str:
        self.total_calls += 1
        self.active += 1
        if self.active > self.max_active:
            self.max_active = self.active
        delay = self._default_delay
        for hint, hint_delay in self._delay_by_hint.items():
            if hint in prompt:
                delay = hint_delay
                break
        try:
            await asyncio.sleep(delay)
            return f"视觉观察({scene})"
        finally:
            self.active -= 1


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.split("\n\n"):
        lines = [ln for ln in block.splitlines() if ln and not ln.startswith(":")]
        if not lines:
            continue
        ev_name = ""
        ev_data_parts: list[str] = []
        for ln in lines:
            if ln.startswith("event:"):
                ev_name = ln.split(":", 1)[1].strip()
            elif ln.startswith("data:"):
                ev_data_parts.append(ln.split(":", 1)[1].strip())
        if ev_name and ev_data_parts:
            events.append((ev_name, json.loads("\n".join(ev_data_parts))))
    return events


@pytest.mark.asyncio
async def test_chat_sse_response_timeout_disabled_and_survives_quart_response_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    cfg_path = tmp_path / "config.toml"
    cfg = AppConfig(
        stickers=StickerConfig(storage_dir=storage_dir),
        webui=WebUIConfig(host="127.0.0.1", port=8765, auth_token=""),
    )

    monkeypatch.setattr(webui_mod, "STICKER_AGENT_SSE_HEARTBEAT_SEC", 0.03)

    async with Database(db_path) as db:
        s_store = StickerStore(db, cfg.stickers)
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()
        sess = await a_store.create_session()
        sid = sess["session_id"]

        slow_llm = _FakeLLMClient(
            [LLMResponse(content="长任务顺利完成。", model="gpt-test")],
            delay_sec=0.14,
        )
        app = create_webui_app(
            cfg.webui,
            config_path=cfg_path,
            sticker_store=s_store,
            llm_client=slow_llm,  # type: ignore[arg-type]
        )
        # Set an aggressively short Quart RESPONSE_TIMEOUT (0.04s < 0.14s turn)
        # to verify response.timeout = None prevents Quart from killing the SSE stream.
        app.config["RESPONSE_TIMEOUT"] = 0.04

        observed_timeouts: list[Any] = []

        @app.after_request
        async def _capture_timeout(response: Any) -> Any:
            observed_timeouts.append(response.timeout)
            return response

        async with app.test_app() as test_app:
            client = test_app.test_client()
            resp = await client.post(
                f"/api/sticker-agent/sessions/{sid}/chat",
                json={"content": "请分析整批表情包"},
            )
            assert resp.status_code == 200
            assert observed_timeouts == [None]
            raw_body = await resp.get_data(as_text=True)
            assert ": ping\n\n" in raw_body
            events = _parse_sse_events(raw_body)
            event_names = [name for name, _ in events]
            assert "message" in event_names
            assert "done" in event_names
            assert "error" not in event_names
            assert "长任务顺利完成。" in raw_body


@pytest.mark.asyncio
async def test_chat_sse_turn_timeout_emits_504_and_cleans_up_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert STICKER_AGENT_TURN_TIMEOUT_SEC == 420.0

    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    cfg_path = tmp_path / "config.toml"
    cfg = AppConfig(
        stickers=StickerConfig(storage_dir=storage_dir),
        webui=WebUIConfig(host="127.0.0.1", port=8765, auth_token=""),
    )

    monkeypatch.setattr(webui_mod, "STICKER_AGENT_TURN_TIMEOUT_SEC", 0.06)
    monkeypatch.setattr(webui_mod, "STICKER_AGENT_SSE_HEARTBEAT_SEC", 0.02)

    async with Database(db_path) as db:
        s_store = StickerStore(db, cfg.stickers)
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()
        sess = await a_store.create_session()
        sid = sess["session_id"]

        stuck_llm = _FakeLLMClient(
            [LLMResponse(content="永远不会及时返回", model="gpt-test")],
            delay_sec=2.0,
        )
        app = create_webui_app(
            cfg.webui,
            config_path=cfg_path,
            sticker_store=s_store,
            llm_client=stuck_llm,  # type: ignore[arg-type]
        )
        async with app.test_app() as test_app:
            client = test_app.test_client()
            resp = await client.post(
                f"/api/sticker-agent/sessions/{sid}/chat",
                json={"content": "触发兜底超时"},
            )
            assert resp.status_code == 200
            raw_body = await resp.get_data(as_text=True)
            events = _parse_sse_events(raw_body)
            error_events = [data for name, data in events if name == "error"]
            assert len(error_events) == 1
            assert error_events[0]["status_code"] == 504
            assert "超时" in error_events[0]["detail"]
            assert "7 分钟" in error_events[0]["detail"]

        # Ensure no lingering worker tasks remain after SSE finishes
        await asyncio.sleep(0)
        lingering = [
            t
            for t in asyncio.all_tasks()
            if not t.done() and t.get_name().startswith("spectra-sticker-agent-")
        ]
        assert lingering == []


@pytest.mark.asyncio
async def test_concurrent_read_only_tools_semaphore_order_and_atomic_quota(
    tmp_path: Path,
) -> None:
    assert VISION_CONCURRENCY == 4
    assert MAX_VISION_IMAGES_PER_TURN == 16
    assert _READ_ONLY_TOOLS == frozenset(
        {
            "get_library_overview",
            "search_stickers",
            "get_stickers",
            "inspect_sticker_images",
        }
    )

    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()

        # Seed 20 stickers for 5 concurrent inspect_sticker_images calls (4 each = 20)
        recs = [await _seed_sticker(s_store, seed=i) for i in range(1, 21)]
        ids = [r.id for r in recs]
        sess = await a_store.create_session()
        sid = sess["session_id"]

        # Make earlier batches slower than later batches to verify strict ordering
        captioner = _TrackingCaptioner(
            delay_by_hint={
                "batch-0": 0.08,
                "batch-1": 0.06,
                "batch-2": 0.04,
                "batch-3": 0.02,
                "batch-4": 0.01,
            },
            default_delay=0.04,
        )

        # 5 concurrent inspect calls (20 images requested) + 1 get_stickers call
        tool_calls = (
            ToolCall(
                id="tc_inspect_0",
                name="inspect_sticker_images",
                arguments=json.dumps({"ids": ids[0:4], "question": "batch-0"}),
            ),
            ToolCall(
                id="tc_inspect_1",
                name="inspect_sticker_images",
                arguments=json.dumps({"ids": ids[4:8], "question": "batch-1"}),
            ),
            ToolCall(
                id="tc_inspect_2",
                name="inspect_sticker_images",
                arguments=json.dumps({"ids": ids[8:12], "question": "batch-2"}),
            ),
            ToolCall(
                id="tc_inspect_3",
                name="inspect_sticker_images",
                arguments=json.dumps({"ids": ids[12:16], "question": "batch-3"}),
            ),
            ToolCall(
                id="tc_inspect_4",
                name="inspect_sticker_images",
                arguments=json.dumps({"ids": ids[16:20], "question": "batch-4"}),
            ),
            ToolCall(
                id="tc_get_meta",
                name="get_stickers",
                arguments=json.dumps({"ids": ids[0:2]}),
            ),
        )

        llm = _FakeLLMClient(
            [
                LLMResponse(
                    content="",
                    tool_calls=tool_calls,
                    finish_reason="tool_calls",
                    model="gpt-test",
                ),
                LLMResponse(
                    content="并发看图与元数据读取已完成。",
                    finish_reason="stop",
                    model="gpt-test",
                ),
            ]
        )

        emitted_steps: list[dict[str, Any]] = []

        async def _collect_event(ev_name: str, ev_data: dict[str, Any]) -> None:
            if ev_name == "step":
                emitted_steps.append(dict(ev_data))

        agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=llm,  # type: ignore[arg-type]
            captioner=captioner,  # type: ignore[arg-type]
            storage_dir=storage_dir,
        )
        result = await agent.run_turn(
            sid,
            content="并发核实 20 张表情包",
            on_event=_collect_event,
        )

        # 1. Shared semaphore: ran up to VISION_CONCURRENCY (4) and never exceeded 4
        assert captioner.max_active == VISION_CONCURRENCY
        # 2. Atomic quota guard: 20 requested across 5 calls -> strictly capped at 16
        assert captioner.total_calls == MAX_VISION_IMAGES_PER_TURN

        # 3. Strict ordering of tool_result messages in llm_messages sent to round 2
        assert len(llm.calls) == 2
        round2_tool_msgs = [
            m for m in llm.calls[1]["messages"] if m.get("role") == "tool"
        ]
        expected_tc_ids = [tc.id for tc in tool_calls]
        assert [m["tool_call_id"] for m in round2_tool_msgs] == expected_tc_ids

        # 5th inspect call must hit the 16-image turn limit error (not overshoot)
        fifth_payload = json.loads(round2_tool_msgs[4]["content"])
        assert "error" in fifth_payload
        assert "16" in fifth_payload["error"]
        # 6th call (get_stickers) succeeded
        sixth_payload = json.loads(round2_tool_msgs[5]["content"])
        assert len(sixth_payload["items"]) == 2

        # 4. Strict ordering of persisted tool_steps matching resp.tool_calls
        persisted_steps = result.assistant_message["tool_steps"]
        assert [s["tool"] for s in persisted_steps] == [tc.name for tc in tool_calls]
        assert persisted_steps[4]["status"] == "error"
        assert persisted_steps[5]["status"] == "done"

        # 5. Real-time step events emitted running and terminal states for every tool
        running_events = [e for e in emitted_steps if e["status"] == "running"]
        terminal_events = [e for e in emitted_steps if e["status"] in {"done", "error"}]
        assert len(running_events) == len(tool_calls)
        assert len(terminal_events) == len(tool_calls)


@pytest.mark.asyncio
async def test_round_with_proposal_write_tool_executes_sequentially(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()

        rec = await _seed_sticker(s_store, seed=99, description="旧描述")
        sess = await a_store.create_session(auto_apply=False)
        sid = sess["session_id"]

        llm = _FakeLLMClient(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="tc_read",
                            name="get_stickers",
                            arguments=json.dumps({"ids": [rec.id]}),
                        ),
                        ToolCall(
                            id="tc_write",
                            name="propose_sticker_edits",
                            arguments=json.dumps(
                                {
                                    "edits": [
                                        {
                                            "id": rec.id,
                                            "patch": {"description": "串行更新描述"},
                                            "reason": "核对修正",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                    model="gpt-test",
                ),
                LLMResponse(
                    content="已生成修改提案。",
                    finish_reason="stop",
                    model="gpt-test",
                ),
            ]
        )

        event_timeline: list[tuple[str, str]] = []

        async def _record_event(ev_name: str, ev_data: dict[str, Any]) -> None:
            if ev_name == "step":
                event_timeline.append((ev_data["tool"], ev_data["status"]))

        agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=llm,  # type: ignore[arg-type]
            storage_dir=storage_dir,
        )
        result = await agent.run_turn(
            sid,
            content=f"检查并修改 #{rec.id}",
            on_event=_record_event,
        )

        # Strictly sequential: tool 1 finishes completely before tool 2 starts
        assert event_timeline == [
            ("get_stickers", "running"),
            ("get_stickers", "done"),
            ("propose_sticker_edits", "running"),
            ("propose_sticker_edits", "done"),
        ]
        assert len(result.assistant_message["proposals"]) == 1


def test_system_prompt_includes_smart_sampling_guidance() -> None:
    assert "2~4 张" in STICKER_AGENT_SYSTEM_PROMPT
    assert "抽检" in STICKER_AGENT_SYSTEM_PROMPT
    assert "inspect_sticker_images" in STICKER_AGENT_SYSTEM_PROMPT
    assert "16 张" in STICKER_AGENT_SYSTEM_PROMPT
