"""Tests for PR #130: Sticker Copilot reliability, overflow fix & batch UX."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import spectra.webui as webui_mod
from spectra.config import AppConfig, LLMConfig, StickerConfig, WebUIConfig
from spectra.db import Database
from spectra.llm import LLMResponse, ToolCall
from spectra.sticker_agent import (
    ANTHROPIC_MIN_MAX_TOKENS,
    MAX_LENGTH_RECOVERY_RETRIES,
    MAX_REFERENCED_DETAIL_CONTEXT,
    MAX_REFERENCED_IDS,
    MAX_TOOL_ROUNDS,
    OPENAI_MIN_MAX_TOKENS,
    STICKER_AGENT_SYSTEM_PROMPT,
    StickerAgentStore,
    StickerCopilotAgent,
)
from spectra.stickers import StickerStore
from spectra.webui import create_webui_app


def _make_png_bytes(
    color: tuple[int, int, int] = (180, 120, 90), seed: int = 0
) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (36, 36), color=color)
    px = img.load()
    assert px is not None
    # Encode deterministic high-entropy 9x8 block brightness pattern from seed
    # so dhash64 never collides across dozens of seeded stickers.
    state = (seed + 1) * 0x9E3779B9
    for by in range(8):
        for bx in range(9):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            lum = (state >> 24) & 0xFF
            for dy in range(4):
                for dx in range(4):
                    px[bx * 4 + dx, by * 4 + dy] = (
                        lum,
                        (lum + color[1]) % 256,
                        (lum + color[2]) % 256,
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
        _make_png_bytes(
            color=((seed * 37) % 255, (seed * 73) % 255, (seed * 113) % 255),
            seed=seed,
        ),
        description=description or f"测试表情包 #{seed}",
        category=category,
        ocr_text="",
        emotion_tags=["开心"],
        usage_scenarios=["日常"],
        source="manual",
    )
    assert status == "added"
    return rec


class _RecordingLLMClient:
    """Fake LLM client recording kwargs (including max_tokens)."""

    def __init__(
        self,
        responses: list[LLMResponse],
        *,
        config: LLMConfig | None = None,
        delay_sec: float = 0.0,
    ) -> None:
        self._responses = list(responses)
        self.config = config or LLMConfig(
            api_key="sk-test",
            model="gpt-test",
            api_format="openai",
            default_max_tokens=4096,
        )
        self._delay_sec = delay_sec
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
                "scene": scene,
                "role_label": role_label,
                "session_key": session_key,
                "max_tokens": max_tokens,
            }
        )
        if not self._responses:
            return LLMResponse(content="默认完成。", model=self.config.model)
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_max_tokens_boost_per_protocol_and_respects_higher_preset(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()
        sess = await a_store.create_session()
        sid = sess["session_id"]

        # 1. Anthropic with default_max_tokens=4096 -> boosted to >= 16384
        anth_llm = _RecordingLLMClient(
            [LLMResponse(content="ok", model="claude-sonnet-4")],
            config=LLMConfig(
                api_key="sk-anth",
                model="claude-sonnet-4",
                api_format="anthropic",
                default_max_tokens=4096,
            ),
        )
        agent_anth = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=anth_llm,  # type: ignore[arg-type]
            storage_dir=storage_dir,
        )
        await agent_anth.run_turn(sid, content="你好")
        assert anth_llm.calls[0]["max_tokens"] == ANTHROPIC_MIN_MAX_TOKENS
        assert anth_llm.calls[0]["max_tokens"] >= 16384

        # 2. OpenAI with default_max_tokens=4096 -> boosted to >= 8192
        oai_llm = _RecordingLLMClient(
            [LLMResponse(content="ok", model="gpt-4o")],
            config=LLMConfig(
                api_key="sk-oai",
                model="gpt-4o",
                api_format="openai",
                default_max_tokens=4096,
            ),
        )
        agent_oai = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=oai_llm,  # type: ignore[arg-type]
            storage_dir=storage_dir,
        )
        await agent_oai.run_turn(sid, content="你好")
        assert oai_llm.calls[0]["max_tokens"] == OPENAI_MIN_MAX_TOKENS
        assert oai_llm.calls[0]["max_tokens"] >= 8192

        # 3. Respects higher preset default_max_tokens (e.g. 32768)
        high_llm = _RecordingLLMClient(
            [LLMResponse(content="ok", model="claude-opus-4")],
            config=LLMConfig(
                api_key="sk-anth",
                model="claude-opus-4",
                api_format="anthropic",
                default_max_tokens=32768,
            ),
        )
        agent_high = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=high_llm,  # type: ignore[arg-type]
            storage_dir=storage_dir,
        )
        await agent_high.run_turn(sid, content="你好")
        assert high_llm.calls[0]["max_tokens"] == 32768


@pytest.mark.asyncio
async def test_length_finish_reason_auto_recovery_and_truncation_notice(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()

        rec = await _seed_sticker(s_store, seed=1, description="旧描述")
        sess = await a_store.create_session(auto_apply=False)
        sid = sess["session_id"]

        # Case A: Round 1 truncated, round 2 recovers & submits proposal
        events: list[tuple[str, dict[str, Any]]] = []
        edit_args = json.dumps(
            {
                "edits": [
                    {
                        "id": rec.id,
                        "patch": {"description": "续写修复后的描述"},
                        "reason": "分批提交",
                    }
                ]
            },
            ensure_ascii=False,
        )
        llm_recover = _RecordingLLMClient(
            [
                LLMResponse(
                    content="正在整理修改...",
                    tool_calls=(),
                    finish_reason="length",
                    model="gpt-test",
                ),
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="tc_recover",
                            name="propose_sticker_edits",
                            arguments=edit_args,
                        ),
                    ),
                    finish_reason="tool_calls",
                    model="gpt-test",
                ),
                LLMResponse(
                    content=f"已补交 #{rec.id} 的修改提案，请确认。",
                    finish_reason="stop",
                    model="gpt-test",
                ),
            ]
        )
        agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=llm_recover,  # type: ignore[arg-type]
            storage_dir=storage_dir,
        )
        res = await agent.run_turn(
            sid,
            content="帮我修改描述",
            on_event=lambda name, data: events.append((name, data)),
        )
        assert len(llm_recover.calls) == 3
        # Verify auto-continue user prompt was injected on round 2
        round2_last_msg = llm_recover.calls[1]["messages"][-1]
        assert round2_last_msg["role"] == "user"
        assert "15" in round2_last_msg["content"]
        # Verify step progress emitted for auto-continue
        assert any(n == "step" and d.get("tool") == "auto_continue" for n, d in events)
        assert len(res.assistant_message["proposals"]) == 1
        assert (
            res.assistant_message["proposals"][0]["items"][0]["patch"]["description"]
            == "续写修复后的描述"
        )
        assert "⚠️" not in res.assistant_message["content"]

        # Case B: Truncated > MAX_LENGTH_RECOVERY_RETRIES -> stops with notice
        llm_always_trunc = _RecordingLLMClient(
            [
                LLMResponse(
                    content=f"截断文本第{i}次",
                    tool_calls=(),
                    finish_reason="length",
                    model="gpt-test",
                )
                for i in range(MAX_LENGTH_RECOVERY_RETRIES + 2)
            ]
        )
        agent_trunc = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=llm_always_trunc,  # type: ignore[arg-type]
            storage_dir=storage_dir,
        )
        res_trunc = await agent_trunc.run_turn(sid, content="全部改一遍")
        # Initial call + 2 automatic recovery retries = 3 calls total
        assert len(llm_always_trunc.calls) == MAX_LENGTH_RECOVERY_RETRIES + 1
        assert "截断" in res_trunc.assistant_message["content"]
        assert "⚠️" in res_trunc.assistant_message["content"]


@pytest.mark.asyncio
async def test_multi_batch_proposals_and_prompt_constraints(tmp_path: Path) -> None:
    assert MAX_TOOL_ROUNDS == 12
    assert "15" in STICKER_AGENT_SYSTEM_PROMPT

    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()

        recs = [await _seed_sticker(s_store, seed=i + 10) for i in range(6)]
        sess = await a_store.create_session(auto_apply=False)
        sid = sess["session_id"]

        # 3 sequential batches of propose_sticker_edits in a single turn
        responses = []
        for batch_idx in range(3):
            batch_recs = recs[batch_idx * 2 : (batch_idx + 1) * 2]
            batch_payload = json.dumps(
                {
                    "edits": [
                        {
                            "id": r.id,
                            "patch": {"description": f"批次{batch_idx + 1}-#{r.id}"},
                            "reason": f"第{batch_idx + 1}批",
                        }
                        for r in batch_recs
                    ]
                },
                ensure_ascii=False,
            )
            responses.append(
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id=f"tc_b{batch_idx}",
                            name="propose_sticker_edits",
                            arguments=batch_payload,
                        ),
                    ),
                    finish_reason="tool_calls",
                    model="gpt-test",
                )
            )
        responses.append(LLMResponse(content="三批提案已全部生成。", model="gpt-test"))

        llm = _RecordingLLMClient(responses)
        agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=llm,  # type: ignore[arg-type]
            storage_dir=storage_dir,
        )
        res = await agent.run_turn(sid, content="分三批整理这 6 张图")
        assert len(res.assistant_message["proposals"]) == 3
        persisted = await a_store.list_messages(sid)
        assert len(persisted[-1]["proposals"]) == 3
        all_proposed_ids = [
            it["id"] for p in persisted[-1]["proposals"] for it in p["items"]
        ]
        assert all_proposed_ids == [r.id for r in recs]


@pytest.mark.asyncio
async def test_max_referenced_ids_100_and_detail_context_cap(tmp_path: Path) -> None:
    assert MAX_REFERENCED_IDS == 100
    assert MAX_REFERENCED_DETAIL_CONTEXT == 24

    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()

        recs = [await _seed_sticker(s_store, seed=i + 100) for i in range(30)]
        ref_ids = [r.id for r in recs]
        sess = await a_store.create_session()
        sid = sess["session_id"]

        llm = _RecordingLLMClient(
            [LLMResponse(content="收到 30 张。", model="gpt-test")]
        )
        agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=llm,  # type: ignore[arg-type]
            storage_dir=storage_dir,
        )
        res = await agent.run_turn(
            sid,
            content="请帮我统一检查这些表情包",
            referenced_ids=ref_ids,
        )

        # All 30 referenced IDs persisted on user message
        assert res.user_message["referenced_ids"] == ref_ids
        # User prompt includes full ID list + first 24 details + get_stickers hint
        user_prompt = llm.calls[0]["messages"][-1]["content"]
        assert f"#{ref_ids[0]}" in user_prompt
        assert f"#{ref_ids[-1]}" in user_prompt
        assert "get_stickers" in user_prompt
        # 25th sticker's description must NOT be expanded in initial JSON context
        assert f"测试表情包 #{100 + 24}" not in user_prompt
        assert f"测试表情包 #{100 + 23}" in user_prompt


@pytest.mark.asyncio
async def test_sse_heartbeat_ping_keeps_stream_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(webui_mod, "STICKER_AGENT_SSE_HEARTBEAT_SEC", 0.04)

    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    cfg_path = tmp_path / "config.toml"
    cfg = AppConfig(
        llm=LLMConfig(api_key="sk-test", model="gpt-test"),
        stickers=StickerConfig(storage_dir=storage_dir),
        webui=WebUIConfig(host="127.0.0.1", port=8765, auth_token=""),
    )

    slow_llm = _RecordingLLMClient(
        [LLMResponse(content="慢速看图完成。", model="gpt-test")],
        delay_sec=0.14,
    )
    async with Database(db_path) as db:
        s_store = StickerStore(db, cfg.stickers)
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()
        sess = await a_store.create_session()
        sid = sess["session_id"]

        app = create_webui_app(
            cfg.webui,
            config_path=cfg_path,
            sticker_store=s_store,
            llm_client=slow_llm,  # type: ignore[arg-type]
        )
        async with app.test_app() as test_app:
            client = test_app.test_client()
            resp = await client.post(
                f"/api/sticker-agent/sessions/{sid}/chat",
                json={"content": "慢慢看图"},
            )
            assert resp.status_code == 200
            raw_body = await resp.get_data(as_text=True)
            assert ": ping\n\n" in raw_body
            assert "event: message" in raw_body
            assert "event: done" in raw_body
            assert "慢速看图完成。" in raw_body


@pytest.mark.asyncio
async def test_batch_update_stickers_api_and_guards(tmp_path: Path) -> None:
    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    cfg_path = tmp_path / "config.toml"
    cfg = AppConfig(
        stickers=StickerConfig(storage_dir=storage_dir),
        webui=WebUIConfig(host="127.0.0.1", port=8765, auth_token="secret-token"),
    )

    async with Database(db_path) as db:
        s_store = StickerStore(db, cfg.stickers)
        await s_store.init()
        r1 = await _seed_sticker(s_store, seed=201, category="catA")
        r2 = await _seed_sticker(s_store, seed=202, category="catB")
        await s_store.record_sticker_observation("g_hot", r1.sha256, "u1")
        await s_store.record_sticker_observation("g_hot", r1.sha256, "u2")

        app = create_webui_app(
            cfg.webui,
            config_path=cfg_path,
            sticker_store=s_store,
        )
        async with app.test_app() as test_app:
            client = test_app.test_client()
            auth_headers = {"Authorization": "Bearer secret-token"}
            # 1. Auth guard (401 without token)
            res_unauth = await client.post(
                "/api/stickers/batch-update",
                json={"ids": [r1.id], "pinned": True},
            )
            assert res_unauth.status_code == 401

            # 2. CSRF guard (403 on cross-origin)
            res_csrf = await client.post(
                "/api/stickers/batch-update",
                json={"ids": [r1.id], "pinned": True},
                headers={**auth_headers, "Origin": "https://evil.example.com"},
            )
            assert res_csrf.status_code == 403

            # 3. Replay read-only guard (403)
            res_replay = await client.post(
                "/api/stickers/batch-update?run_id=replay_1",
                json={"ids": [r1.id], "pinned": True},
                headers=auth_headers,
            )
            assert res_replay.status_code == 403

            # 4. Validation errors (422)
            for bad_body in [
                {"ids": [], "pinned": True},
                {"ids": list(range(1, 202)), "pinned": True},
                {"ids": [r1.id]},
                {"ids": [r1.id], "pinned": "yes"},
                {"ids": [r1.id], "enabled": 1},
                {"ids": [True], "pinned": True},
            ]:
                res_bad = await client.post(
                    "/api/stickers/batch-update",
                    json=bad_body,
                    headers=auth_headers,
                )
                assert res_bad.status_code == 422, f"Expected 422 for {bad_body}"

            # 5. Batch pin
            res_pin = await client.post(
                "/api/stickers/batch-update",
                json={"ids": [r1.id, r2.id], "pinned": True},
                headers=auth_headers,
            )
            assert res_pin.status_code == 200
            data_pin = await res_pin.get_json()
            assert data_pin["ok"] is True
            assert data_pin["updated_count"] == 2
            assert len(data_pin["stickers"]) == 2
            assert all(s["pinned"] is True for s in data_pin["stickers"])
            assert data_pin["categories"] == ["catA", "catB"]
            # Preserve PR #129 group observation heat badges on in-place update
            s1_pin = next(s for s in data_pin["stickers"] if s["id"] == r1.id)
            assert s1_pin["group_seen_count"] == 2
            assert s1_pin["group_speaker_count"] == 2

            # 6. Batch disable + unpin
            res_upd = await client.post(
                "/api/stickers/batch-update",
                json={"ids": [r1.id], "pinned": False, "enabled": False},
                headers=auth_headers,
            )
            assert res_upd.status_code == 200
            data_upd = await res_upd.get_json()
            assert data_upd["updated_count"] == 1
            assert data_upd["stickers"][0]["pinned"] is False
            assert data_upd["stickers"][0]["enabled"] is False
            # Verify r2 remained pinned & enabled
            r2_after = await s_store.get_sticker(r2.id)
            assert r2_after is not None
            assert r2_after.pinned is True
            assert r2_after.enabled is True


def test_frontend_static_and_node_contracts() -> None:
    root = Path(__file__).resolve().parent.parent
    js_path = root / "spectra" / "static" / "webui.js"
    css_path = root / "spectra" / "static" / "webui.css"
    html_path = root / "spectra" / "static" / "webui.html"

    js_text = js_path.read_text(encoding="utf-8")
    css_text = css_path.read_text(encoding="utf-8")
    html_text = html_path.read_text(encoding="utf-8")

    # 1. Zero innerHTML in webui.js
    assert "innerHTML" not in js_text

    # 2. CSS overflow governance
    assert "minmax(245px, 1fr)" in css_text
    assert ".sticker-card {" in css_text
    card_block = css_text.split(".sticker-card {", 1)[1].split("}", 1)[0]
    assert "min-width: 0;" in card_block
    assert "overflow: hidden;" in card_block

    actions_block = css_text.split(".sticker-actions {", 1)[1].split("}", 1)[0]
    assert "flex-wrap: wrap;" in actions_block
    assert "width: 100%;" in actions_block

    foot_block = css_text.split(".sticker-foot {", 1)[1].split("}", 1)[0]
    assert "flex-direction: column;" in foot_block

    # 3. HTML batch bar controls
    for elem_id in (
        "btn-sticker-batch-copilot",
        "btn-sticker-batch-pin",
        "btn-sticker-batch-unpin",
        "btn-sticker-batch-enable",
        "btn-sticker-batch-disable",
        "btn-sticker-batch-delete",
        "btn-sticker-batch-cancel",
    ):
        assert elem_id in html_text

    # 4. JS contracts: direct select button, batch-update endpoint, max refs = 100
    assert "sticker-select-btn" in js_text
    assert "/api/stickers/batch-update" in js_text
    assert "STICKER_COPILOT_MAX_REFS = 100" in js_text

    # 5. Node runtime verification of exported pure helpers
    node_script = f"""
    import {{
      computeStickerShiftRangeIds,
      evaluateStickerCopilotStreamCompletion,
      parseSseChunkBuffer,
      shouldReplaceMessagesAfterCopilotEofRefresh,
    }} from {json.dumps(js_path.as_uri())};

    const rendered = [10, 20, 30, 40, 50];
    const fwd = computeStickerShiftRangeIds(rendered, 20, 40);
    if (JSON.stringify(fwd) !== JSON.stringify([20, 30, 40])) {{
      throw new Error("Forward shift range failed: " + JSON.stringify(fwd));
    }}
    const rev = computeStickerShiftRangeIds(rendered, 40, 10);
    if (JSON.stringify(rev) !== JSON.stringify([10, 20, 30, 40])) {{
      throw new Error("Reverse shift range failed: " + JSON.stringify(rev));
    }}
    const fallback = computeStickerShiftRangeIds(rendered, 999, 30);
    if (JSON.stringify(fallback) !== JSON.stringify([30])) {{
      throw new Error("Missing anchor fallback failed: " + JSON.stringify(fallback));
    }}

    const eof = evaluateStickerCopilotStreamCompletion({{
      receivedDone: false,
      receivedMessage: false,
      receivedError: false,
      aborted: false,
    }});
    if (!eof.unexpectedEof || !eof.message.includes("重试")) {{
      throw new Error("Unexpected EOF detection failed: " + JSON.stringify(eof));
    }}
    const okDone = evaluateStickerCopilotStreamCompletion({{ receivedDone: true }});
    if (okDone.unexpectedEof) {{
      throw new Error("Done should not be unexpected EOF");
    }}
    const okAbort = evaluateStickerCopilotStreamCompletion({{ aborted: true }});
    if (okAbort.unexpectedEof) {{
      throw new Error("Abort should not be unexpected EOF");
    }}

    // Verify EOF refresh only replaces local error bubble with NEW assistant reply
    const oldHistory = [
      {{ id: 1, role: "user", content: "old q" }},
      {{ id: 2, role: "assistant", content: "old a" }},
    ];
    if (shouldReplaceMessagesAfterCopilotEofRefresh(oldHistory, 2)) {{
      throw new Error("Old assistant message must NOT overwrite local EOF error");
    }}
    const newHistory = [
      ...oldHistory,
      {{ id: 3, role: "user", content: "new q" }},
      {{ id: 4, role: "assistant", content: "new a" }},
    ];
    if (!shouldReplaceMessagesAfterCopilotEofRefresh(newHistory, 2)) {{
      throw new Error("New assistant message SHOULD replace local EOF error");
    }}
    const pendingUserOnly = [
      ...oldHistory,
      {{ id: 3, role: "user", content: "new q" }},
    ];
    if (shouldReplaceMessagesAfterCopilotEofRefresh(pendingUserOnly, 2)) {{
      throw new Error("Trailing user message must NOT overwrite local EOF error");
    }}

    // Verify SSE ping comment frames are cleanly ignored
    const sseRaw = ": ping\\n\\nevent: done\\ndata: {{\\"ok\\":true}}\\n\\n";
    const parsed = parseSseChunkBuffer(sseRaw);
    if (parsed.events.length !== 1 || parsed.events[0].event !== "done") {{
      throw new Error("SSE ping parsing failed: " + JSON.stringify(parsed));
    }}
    console.log("NODE_CONTRACT_OK");
    """
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stderr}\n{proc.stdout}"
    assert "NODE_CONTRACT_OK" in proc.stdout
