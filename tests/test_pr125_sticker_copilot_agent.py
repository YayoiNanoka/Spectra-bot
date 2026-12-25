"""Comprehensive tests for PR #125: Sticker Copilot ReAct Agent & SQLite sessions."""

from __future__ import annotations

import io
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from spectra.config import (
    AppConfig,
    LLMConfig,
    ModelPresetConfig,
    StickerConfig,
    WebUIConfig,
)
from spectra.db import Database
from spectra.llm import LLMResponse, TokenUsage, ToolCall
from spectra.model_calls import (
    BACKGROUND_TRACE_PREFIXES,
    PROTECTED_BACKGROUND_SCENES,
    ModelCallStore,
    is_background_trace_id,
)
from spectra.sticker_agent import (
    MAX_TOOL_ROUNDS,
    MAX_VISION_IMAGES_PER_TURN,
    StickerAgentError,
    StickerAgentStore,
    StickerCopilotAgent,
    extract_sticker_ids_from_text,
    generate_session_title,
)
from spectra.stickers import StickerStore, compute_sticker_metadata_revision
from spectra.usage import (
    GLOBAL_USAGE_SCENES,
    USAGE_AGENTS,
    UsageStore,
    is_global_usage_scene,
    resolve_usage_agent,
)
from spectra.webui import create_webui_app


def _make_png_bytes(
    color: tuple[int, int, int] = (220, 120, 80), seed: int = 0
) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (32, 32), color=color)
    px = img.load()
    assert px is not None
    # Draw deterministic unique pattern so sha256 & dhash never collide
    for y in range(32):
        for x in range(32):
            if ((x * 7 + y * 13 + seed * 17) % 11) == 0:
                px[x, y] = (
                    (color[0] + x * 5 + seed * 31) % 256,
                    (color[1] + y * 7 + seed * 19) % 256,
                    (color[2] + (x + y) * 3 + seed * 11) % 256,
                )
    img.save(buf, format="PNG")
    return buf.getvalue()


async def _seed_sticker(
    store: StickerStore,
    *,
    color: tuple[int, int, int],
    description: str,
    category: str = "daily",
    ocr_text: str = "",
    emotion_tags: list[str] | None = None,
    usage_scenarios: list[str] | None = None,
    source: str = "manual",
    seed: int = 0,
) -> Any:
    rec, status = await store.add_sticker_bytes(
        _make_png_bytes(color, seed=seed),
        description=description,
        category=category,
        ocr_text=ocr_text,
        emotion_tags=emotion_tags or ["开心"],
        usage_scenarios=usage_scenarios or ["打招呼"],
        source=source,
    )
    assert status == "added"
    return rec


class _ScriptedLLMClient:
    """Deterministic fake LLM client returning scripted tool calls / replies."""

    def __init__(self, responses: list[LLMResponse], model: str = "gpt-test") -> None:
        self._responses = list(responses)
        self._model = model
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = (),
        scene: str = "",
        role_label: str = "",
        session_key: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tool_names": [t.name for t in tools],
                "scene": scene,
                "role_label": role_label,
                "session_key": session_key,
            }
        )
        if not self._responses:
            return LLMResponse(content="默认回复", model=self._model)
        return self._responses.pop(0)


class _FakeCaptioner:
    """Fake vision captioner recording calls and returning observations."""

    def __init__(self, reply: str = "画面是一只戴墨镜的柴犬，配字：太酷了") -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    async def analyze_image_bytes(
        self,
        raw_bytes: bytes,
        *,
        prompt: str = "",
        include_montage_note: bool = False,
        scene: str = "",
    ) -> str:
        self.calls.append(
            {
                "size": len(raw_bytes),
                "prompt": prompt,
                "scene": scene,
            }
        )
        return self.reply


@pytest.mark.asyncio
async def test_sqlite_session_persistence_and_readonly_replay_safety(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    async with Database(db_path) as db:
        store = StickerAgentStore(db)
        await store.init()

        sess = await store.create_session(model_preset_id="fast", auto_apply=True)
        sid = sess["session_id"]
        assert sess["title"] == "新对话"
        assert sess["model_preset_id"] == "fast"
        assert sess["auto_apply"] is True

        # First user message auto-generates concise <=24 char title
        long_prompt = (
            "请帮我检查图库里所有柴犬相关表情包的描述和标签是否准确无误并且统一分类"
        )
        u_msg, updated_sess = await store.append_message(
            sid,
            role="user",
            content=long_prompt,
            referenced_ids=[1, 2],
            auto_title_if_first=True,
        )
        assert updated_sess is not None
        assert len(updated_sess["title"]) <= 24
        assert updated_sess["title"] != "新对话"
        assert u_msg["referenced_ids"] == [1, 2]

        # Assistant message with proposal + persistent status update
        a_msg, _ = await store.append_message(
            sid,
            role="assistant",
            content="建议更新 #1",
            tool_steps=[{"step_id": "s1", "tool": "get_stickers", "status": "done"}],
            proposals=[
                {
                    "proposal_id": "prop_abc123",
                    "type": "edit",
                    "status": "pending",
                    "items": [{"id": 1, "patch": {"description": "新描述"}}],
                }
            ],
            trace_id=f"sticker_agent:{sid}:aaaa1111",
            model="gpt-test",
        )
        assert a_msg["id"] > u_msg["id"]

        updated_prop = await store.update_proposal(
            sid,
            "prop_abc123",
            status="applied",
            result={"applied": [1], "conflicts": []},
        )
        assert updated_prop is not None
        assert updated_prop["status"] == "applied"
        assert updated_prop["result"]["applied"] == [1]

        msgs = await store.list_messages(sid)
        assert len(msgs) == 2
        assert msgs[1]["proposals"][0]["status"] == "applied"

        # Read-only immutable DB opens safely and reads persisted sessions
    async with Database(db_path, read_only=True, immutable=True) as ro_db:
        ro_store = StickerAgentStore(ro_db)
        await ro_store.init()  # must be a safe no-op
        ro_sessions = await ro_store.list_sessions()
        assert len(ro_sessions) == 1
        assert ro_sessions[0]["session_id"] == sid
        ro_msgs = await ro_store.list_messages(sid)
        assert len(ro_msgs) == 2

    # Legacy read-only DB without sticker_agent_* tables must degrade gracefully
    legacy_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_path)
    conn.execute("CREATE TABLE dummy (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    async with Database(legacy_path, read_only=True, immutable=True) as legacy_db:
        legacy_store = StickerAgentStore(legacy_db)
        await legacy_store.init()
        assert await legacy_store.list_sessions() == []
        assert await legacy_store.get_session("nonexistent") is None
        assert await legacy_store.list_messages("nonexistent") == []

    # Cascade delete removes session + messages
    async with Database(db_path) as db:
        store = StickerAgentStore(db)
        assert await store.delete_session(sid) is True
        assert await store.get_session(sid) is None
        assert await store.list_messages(sid) == []


@pytest.mark.asyncio
async def test_react_multi_tool_chain_and_guardrails(tmp_path: Path) -> None:
    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()

        rec = await _seed_sticker(
            s_store,
            color=(250, 200, 100),
            description="一只模糊的狗",
            category="daily",
            ocr_text="",
        )
        sess = await a_store.create_session(auto_apply=False)
        sid = sess["session_id"]

        fake_cap = _FakeCaptioner("画面是一只戴墨镜的柴犬，配字：太酷了")
        llm = _ScriptedLLMClient(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="tc1",
                            name="get_library_overview",
                            arguments="{}",
                        ),
                    ),
                    model="gpt-test",
                    usage=TokenUsage(input_other=50, output=10),
                ),
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="tc2",
                            name="search_stickers",
                            arguments=json.dumps({"query": "狗"}),
                        ),
                    ),
                    model="gpt-test",
                ),
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="tc3",
                            name="inspect_sticker_images",
                            arguments=json.dumps(
                                {"ids": [rec.id], "question": "确认角色和配字"}
                            ),
                        ),
                    ),
                    model="gpt-test",
                ),
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="tc4",
                            name="propose_sticker_edits",
                            arguments=json.dumps(
                                {
                                    "edits": [
                                        {
                                            "id": rec.id,
                                            "patch": {
                                                "description": "戴墨镜的柴犬",
                                                "ocr_text": "太酷了",
                                            },
                                            "reason": "看图核实后修正品种和配字",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    ),
                    model="gpt-test",
                ),
                LLMResponse(
                    content=f"已核实 #{rec.id}，建议更新描述和配字，请确认提案卡片。",
                    model="gpt-test",
                ),
            ]
        )

        events: list[tuple[str, dict[str, Any]]] = []
        agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=llm,
            captioner=fake_cap,  # type: ignore[arg-type]
            storage_dir=storage_dir,
        )
        res = await agent.run_turn(
            sid,
            content=f"帮我看看 #{rec.id} 描述准不准",
            trace_id=f"sticker_agent:{sid}:turn01",
            on_event=lambda name, data: events.append((name, data)),
        )

        assert len(llm.calls) == 5
        assert all(c["scene"] == "sticker_agent" for c in llm.calls)
        assert all(c["session_key"] == "" for c in llm.calls)
        assert len(fake_cap.calls) == 1
        assert fake_cap.calls[0]["scene"] == "sticker_agent_vision"
        assert len(res.assistant_message["tool_steps"]) == 4
        assert len(res.assistant_message["proposals"]) == 1
        prop = res.assistant_message["proposals"][0]
        assert prop["type"] == "edit"
        assert prop["status"] == "pending"
        assert prop["items"][0]["patch"]["description"] == "戴墨镜的柴犬"
        # Step SSE events emitted (running + done for each of 4 tools)
        assert sum(1 for n, _ in events if n == "step") == 8

        # Guardrail 1: MAX_TOOL_ROUNDS = 8
        loop_responses = [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id=f"loop_{i}", name="get_library_overview", arguments="{}"
                    ),
                ),
                model="gpt-test",
            )
            for i in range(MAX_TOOL_ROUNDS + 2)
        ]
        loop_responses.append(LLMResponse(content="强制总结完成。", model="gpt-test"))
        loop_llm = _ScriptedLLMClient(loop_responses)
        loop_agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=loop_llm,
            storage_dir=storage_dir,
        )
        loop_res = await loop_agent.run_turn(sid, content="一直查概览")
        # 8 tool rounds + 1 final summary call without tools
        assert len(loop_llm.calls) == MAX_TOOL_ROUNDS + 1
        assert loop_llm.calls[-1]["tool_names"] == []
        assert len(loop_res.assistant_message["tool_steps"]) == MAX_TOOL_ROUNDS

        # Guardrail 2: MAX_VISION_IMAGES_PER_TURN = 16
        extra_recs = [rec]
        for idx in range(17):
            extra_recs.append(
                await _seed_sticker(
                    s_store,
                    color=(10 + idx * 10, 50, 90),
                    description=f"测试图 {idx}",
                    seed=idx + 1,
                )
            )
        vision_cap = _FakeCaptioner("核实OK")
        vision_calls = [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id=f"vis_{b}",
                        name="inspect_sticker_images",
                        arguments=json.dumps(
                            {
                                "ids": [r.id for r in extra_recs[b * 4 : (b + 1) * 4]],
                                "question": "看图",
                            }
                        ),
                    ),
                ),
                model="gpt-test",
            )
            for b in range(5)
        ]
        vision_calls.append(LLMResponse(content="看图上限测试完成。", model="gpt-test"))
        vision_llm = _ScriptedLLMClient(vision_calls)
        vision_agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=vision_llm,
            captioner=vision_cap,  # type: ignore[arg-type]
            storage_dir=storage_dir,
        )
        v_res = await vision_agent.run_turn(sid, content="把图全看一遍")
        assert len(vision_cap.calls) == MAX_VISION_IMAGES_PER_TURN
        assert v_res.assistant_message["tool_steps"][-1]["status"] == "error"


@pytest.mark.asyncio
async def test_proposal_apply_cas_overrides_and_auto_apply_delete_safety(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()

        rec1 = await _seed_sticker(
            s_store, color=(20, 120, 220), description="旧描述1", category="catA"
        )
        rec2 = await _seed_sticker(
            s_store,
            color=(220, 20, 120),
            description="旧描述2",
            category="catB",
            seed=2,
        )

        # 1) auto_apply=False: edit proposal with inline override + double-apply 409
        sess = await a_store.create_session(auto_apply=False)
        sid = sess["session_id"]
        llm = _ScriptedLLMClient(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="e1",
                            name="propose_sticker_edits",
                            arguments=json.dumps(
                                {
                                    "edits": [
                                        {
                                            "id": rec1.id,
                                            "patch": {"description": "AI建议描述1"},
                                            "reason": "修正描述",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    ),
                ),
                LLMResponse(content="请确认修改。"),
            ]
        )
        agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=llm,
            storage_dir=storage_dir,
        )
        turn = await agent.run_turn(sid, content=f"修改 #{rec1.id}")
        prop_id = turn.assistant_message["proposals"][0]["proposal_id"]

        # Apply with inline override from UI
        apply_res = await agent.apply_proposal(
            sid,
            prop_id,
            selected_ids=[rec1.id],
            patch_overrides={str(rec1.id): {"description": "用户微调后描述1"}},
        )
        assert apply_res["applied"] == [rec1.id]
        assert apply_res["proposal"]["status"] == "applied"
        refreshed1 = await s_store.get_sticker(rec1.id)
        assert refreshed1 is not None
        assert refreshed1.description == "用户微调后描述1"

        # Second apply must fail with 409 to prevent duplicate submission
        with pytest.raises(StickerAgentError) as exc_info:
            await agent.apply_proposal(sid, prop_id)
        assert exc_info.value.status_code == 409

        # 2) CAS 409 conflict when sticker changed before apply
        llm_cas = _ScriptedLLMClient(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="e2",
                            name="propose_sticker_edits",
                            arguments=json.dumps(
                                {
                                    "edits": [
                                        {
                                            "id": rec2.id,
                                            "patch": {"description": "提案描述2"},
                                            "reason": "更新",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    ),
                ),
                LLMResponse(content="请确认 #2。"),
            ]
        )
        cas_agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=llm_cas,
            storage_dir=storage_dir,
        )
        cas_turn = await cas_agent.run_turn(sid, content=f"修改 #{rec2.id}")
        cas_prop_id = cas_turn.assistant_message["proposals"][0]["proposal_id"]
        # External concurrent edit bumps revision
        await s_store.apply_metadata_patch(
            rec2.id,
            patch={"description": "别人先改了"},
            expected_revision=compute_sticker_metadata_revision(rec2),
        )
        cas_res = await cas_agent.apply_proposal(sid, cas_prop_id)
        assert cas_res["conflicts"] == [rec2.id]
        assert cas_res["proposal"]["status"] == "pending"

        # Dismiss proposal -> persisted & blocks apply
        dismissed = await cas_agent.dismiss_proposal(sid, cas_prop_id)
        assert dismissed["status"] == "dismissed"
        with pytest.raises(StickerAgentError) as exc_d:
            await cas_agent.apply_proposal(sid, cas_prop_id)
        assert exc_d.value.status_code == 409

        # 3) auto_apply=True: edits & pin execute directly, delete STILL pending!
        auto_sess = await a_store.create_session(auto_apply=True)
        auto_sid = auto_sess["session_id"]
        auto_llm = _ScriptedLLMClient(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="a1",
                            name="propose_sticker_edits",
                            arguments=json.dumps(
                                {
                                    "edits": [
                                        {
                                            "id": rec1.id,
                                            "patch": {"category": "meme"},
                                            "reason": "归入 meme",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        ),
                        ToolCall(
                            id="a2",
                            name="propose_sticker_actions",
                            arguments=json.dumps(
                                {
                                    "action": "pin",
                                    "items": [{"id": rec1.id, "reason": "常用置顶"}],
                                },
                                ensure_ascii=False,
                            ),
                        ),
                        ToolCall(
                            id="a3",
                            name="propose_sticker_actions",
                            arguments=json.dumps(
                                {
                                    "action": "delete",
                                    "items": [{"id": rec2.id, "reason": "重复清理"}],
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    ),
                ),
                LLMResponse(content="已自动修改并置顶 #1，删除 #2 请手动确认。"),
            ]
        )
        auto_agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=auto_llm,
            storage_dir=storage_dir,
        )
        auto_turn = await auto_agent.run_turn(auto_sid, content="整理图库")
        props = auto_turn.assistant_message["proposals"]
        assert len(props) == 3

        # Edit & pin were auto-applied
        assert props[0]["type"] == "edit"
        assert props[0]["status"] == "auto_applied"
        assert props[1]["type"] == "action"
        assert props[1]["action"] == "pin"
        assert props[1]["status"] == "auto_applied"
        r1_after = await s_store.get_sticker(rec1.id)
        assert r1_after is not None
        assert r1_after.category == "meme"
        assert r1_after.pinned is True

        # Delete MUST remain pending even under auto_apply=True
        del_prop = props[2]
        assert del_prop["type"] == "action"
        assert del_prop["action"] == "delete"
        assert del_prop["status"] == "pending"
        assert "黑名单" in del_prop.get("warning", "")
        assert await s_store.get_sticker(rec2.id) is not None

        # 4) Long session (>30 msgs) keeps most recent window & finds latest proposal
        long_sess = await a_store.create_session(auto_apply=False)
        long_sid = long_sess["session_id"]
        for i in range(40):
            await a_store.append_message(
                long_sid,
                role="user" if i % 2 == 0 else "assistant",
                content=f"msg-{i}",
            )
        recent_30 = await a_store.list_messages(long_sid, limit=30)
        assert len(recent_30) == 30
        assert recent_30[0]["content"] == "msg-10"
        assert recent_30[-1]["content"] == "msg-39"

        # 5) Partial proposal status blocks duplicate apply with 409
        rec3 = await _seed_sticker(
            s_store,
            color=(100, 100, 240),
            description="部分冲突A",
            category="catP",
            seed=3,
        )
        rec4 = await _seed_sticker(
            s_store,
            color=(240, 100, 100),
            description="部分冲突B",
            category="catP",
            seed=4,
        )
        part_llm = _ScriptedLLMClient(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="p1",
                            name="propose_sticker_edits",
                            arguments=json.dumps(
                                {
                                    "edits": [
                                        {
                                            "id": rec3.id,
                                            "patch": {"description": "更新A"},
                                            "reason": "更新A",
                                        },
                                        {
                                            "id": rec4.id,
                                            "patch": {"description": "更新B"},
                                            "reason": "更新B",
                                        },
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    ),
                ),
                LLMResponse(content="请确认两项修改。"),
            ]
        )
        part_agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=part_llm,
            storage_dir=storage_dir,
        )
        part_turn = await part_agent.run_turn(long_sid, content="修改两张")
        # Also verifies long-session prompt saw recent msg-39, not stale msg-0
        sent_contents = [m["content"] for m in part_llm.calls[0]["messages"]]
        assert any("msg-39" in c for c in sent_contents)
        assert not any("msg-0" in c for c in sent_contents)

        part_prop_id = part_turn.assistant_message["proposals"][0]["proposal_id"]
        # Bump rec4 revision to force partial apply (rec3 succeeds, rec4 conflicts)
        await s_store.apply_metadata_patch(
            rec4.id,
            patch={"description": "并发改了B"},
            expected_revision=compute_sticker_metadata_revision(rec4),
        )
        part_res = await part_agent.apply_proposal(long_sid, part_prop_id)
        assert part_res["applied"] == [rec3.id]
        assert part_res["conflicts"] == [rec4.id]
        assert part_res["proposal"]["status"] == "partial"

        with pytest.raises(StickerAgentError) as exc_partial:
            await part_agent.apply_proposal(long_sid, part_prop_id)
        assert exc_partial.value.status_code == 409

        # Explicit user confirmation deletes sticker & blacklists sha256
        del_res = await auto_agent.apply_proposal(auto_sid, del_prop["proposal_id"])
        assert del_res["deleted_ids"] == [rec2.id]
        assert del_res["proposal"]["status"] == "applied"
        assert await s_store.get_sticker(rec2.id) is None
        assert await s_store.is_rejected_candidate(rec2.sha256) is True


def test_usage_bucket_and_model_calls_protected_bucket() -> None:
    assert "sticker_agent" in USAGE_AGENTS
    assert len(USAGE_AGENTS) == 9
    for scene, kind in (
        ("sticker_agent", "llm"),
        ("sticker_agent_vision", "vision"),
        ("sticker_ai_edit", "llm"),
        ("sticker_ai_edit_vision", "vision"),
    ):
        assert resolve_usage_agent(scene, kind) == "sticker_agent"
        assert is_global_usage_scene(scene) is True
        assert scene in GLOBAL_USAGE_SCENES

    assert "sticker_agent" in PROTECTED_BACKGROUND_SCENES
    assert "sticker_agent_vision" in PROTECTED_BACKGROUND_SCENES
    assert "sticker_agent:" in BACKGROUND_TRACE_PREFIXES
    assert is_background_trace_id("sticker_agent:sess1:abcd") is True


def test_scoped_model_call_preserves_parent_persona_when_omitted() -> None:
    from spectra.model_transport import get_current_persona_id, model_call_scope

    with model_call_scope(trace_id="parent:1", persona_id="persona_chat"):
        # Omitting persona_id preserves parent scope
        with model_call_scope(sink=None):
            assert get_current_persona_id() == "persona_chat"
        # Explicit persona_id="" clears it for global sticker_agent calls
        with model_call_scope(sink=None, persona_id=""):
            assert get_current_persona_id() == ""
        assert get_current_persona_id() == "persona_chat"


@pytest.mark.asyncio
async def test_webui_sticker_agent_routes_sse_auth_csrf_replay_and_presets(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "bot.db"
    storage_dir = tmp_path / "stickers"
    cfg = AppConfig(
        llm=LLMConfig(
            api_key="sk-main-test-key",
            model="gpt-main",
            presets={
                "fast_preset": ModelPresetConfig(
                    name="快速预设",
                    model="gpt-fast",
                    api_key="sk-fast-test-key",
                )
            },
        ),
        stickers=StickerConfig(storage_dir=storage_dir),
    )
    cfg.db.path = db_path
    cfg_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await s_store.init()
        u_store = UsageStore(db)
        await u_store.init()
        mc_store = ModelCallStore(db_path)
        rec = await _seed_sticker(
            s_store, color=(80, 180, 90), description="原描述", category="daily"
        )

        fake_llm = _ScriptedLLMClient(
            [
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="w1",
                            name="propose_sticker_edits",
                            arguments=json.dumps(
                                {
                                    "edits": [
                                        {
                                            "id": rec.id,
                                            "patch": {"description": "SSE更新描述"},
                                            "reason": "按指令修改",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    ),
                    model="gpt-main",
                ),
                LLMResponse(content=f"已为 #{rec.id} 生成修改提案。", model="gpt-main"),
            ]
        )

        app = create_webui_app(
            WebUIConfig(auth_token="secret-token"),
            config_path=cfg_path,
            sticker_store=s_store,
            usage_store=u_store,
            model_call_store=mc_store,
            llm_client=fake_llm,  # type: ignore[arg-type]
        )
        client = app.test_client()
        auth_headers = {"Authorization": "Bearer secret-token"}

        try:
            # 1) Auth 401
            r_unauth = await client.get("/api/sticker-agent/sessions")
            assert r_unauth.status_code == 401

            # 2) CSRF cross-origin 403
            r_csrf = await client.post(
                "/api/sticker-agent/sessions",
                headers={**auth_headers, "Origin": "https://evil.example.com"},
                json={},
            )
            assert r_csrf.status_code == 403

            # 3) Replay read-only 403 on write routes
            r_replay = await client.post(
                "/api/sticker-agent/sessions?run_id=replay_1",
                headers=auth_headers,
                json={},
            )
            assert r_replay.status_code == 403

            # 4) Create session
            r_create = await client.post(
                "/api/sticker-agent/sessions",
                headers=auth_headers,
                json={"auto_apply": False},
            )
            assert r_create.status_code == 201
            session_id = (await r_create.get_json())["session"]["session_id"]

            # 5) Invalid preset returns 400 cleanly
            r_patch_bad = await client.patch(
                f"/api/sticker-agent/sessions/{session_id}",
                headers=auth_headers,
                json={"model_preset_id": "nonexistent_preset"},
            )
            assert r_patch_bad.status_code == 200
            r_chat_bad = await client.post(
                f"/api/sticker-agent/sessions/{session_id}/chat",
                headers=auth_headers,
                json={"content": "你好"},
            )
            assert r_chat_bad.status_code == 400

            # Reset preset to default ("")
            r_patch_ok = await client.patch(
                f"/api/sticker-agent/sessions/{session_id}",
                headers=auth_headers,
                json={"model_preset_id": ""},
            )
            assert r_patch_ok.status_code == 200

            # 6) SSE chat turn
            r_chat = await client.post(
                f"/api/sticker-agent/sessions/{session_id}/chat",
                headers=auth_headers,
                json={"content": f"帮我改一下 #{rec.id}", "referenced_ids": [rec.id]},
            )
            assert r_chat.status_code == 200
            assert "text/event-stream" in (r_chat.content_type or "")
            raw_sse = (await r_chat.get_data()).decode("utf-8")
            assert "event: step\n" in raw_sse
            assert "event: message\n" in raw_sse
            assert "event: done\n" in raw_sse

            # 7) Fetch session detail & apply proposal
            r_detail = await client.get(
                f"/api/sticker-agent/sessions/{session_id}",
                headers=auth_headers,
            )
            assert r_detail.status_code == 200
            detail_data = await r_detail.get_json()
            assert len(detail_data["messages"]) == 2
            prop_id = detail_data["messages"][1]["proposals"][0]["proposal_id"]

            r_apply = await client.post(
                f"/api/sticker-agent/sessions/{session_id}/proposals/{prop_id}/apply",
                headers=auth_headers,
                json={"selected_ids": [rec.id]},
            )
            assert r_apply.status_code == 200
            apply_data = await r_apply.get_json()
            assert apply_data["applied"] == [rec.id]
            assert apply_data["proposal"]["status"] == "applied"
            assert apply_data["stickers"][0]["description"] == "SSE更新描述"

            # 8) Delete session
            r_del = await client.delete(
                f"/api/sticker-agent/sessions/{session_id}",
                headers=auth_headers,
            )
            assert r_del.status_code == 200
        finally:
            await app.config["_close_owned_persona_store"]()
            mc_store.close()


def test_helper_functions_and_frontend_esm_zero_innerhtml() -> None:
    assert generate_session_title("   ") == "新对话"
    assert len(generate_session_title("a" * 50)) == 24
    assert extract_sticker_ids_from_text("看看 #12 和 #34 还有 #12 以及 foo#99") == [
        12,
        34,
    ]

    root = Path(__file__).resolve().parents[1] / "spectra" / "static"
    webui_js = root / "webui.js"
    webui_html = root / "webui.html"
    webui_css = root / "webui.css"

    js_src = webui_js.read_text(encoding="utf-8")
    html_src = webui_html.read_text(encoding="utf-8")
    css_src = webui_css.read_text(encoding="utf-8")

    # Zero innerHTML anywhere in webui.js & no dangling undefined legacy helpers
    assert "innerHTML" not in js_src
    for forbidden_sym in (
        "STICKER_AI_FIELD_KEYS",
        "buildStickerAiInlineDraft",
        "validateStickerAiInlineDraft",
        "buildStickerAiInlinePatch",
    ):
        assert forbidden_sym not in js_src
    assert "function _applyUpdatedStickersToGrid(" in js_src
    assert js_src.count("els.btnStickerSelectAllFiltered.addEventListener(") == 1
    # Legacy modals removed, copilot side panel present
    assert 'id="sticker-ai-modal"' not in html_src
    assert 'id="sticker-modal-ai-bar"' not in html_src
    assert 'id="sticker-copilot-panel"' in html_src
    assert ".sticker-copilot-panel" in css_src

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required"

    chk = subprocess.run(
        [node_bin, "--check", str(webui_js)],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert chk.returncode == 0, chk.stderr

    esm_script = f"""
import assert from "node:assert/strict";
import {{
  USAGE_AGENT_META,
  USAGE_SCENE_LABELS,
  isBackgroundCall,
  splitStickerMentionTokens,
  parseSseChunkBuffer,
  filterStickerMentionCandidates,
  formatStickerCopilotProposalStatus,
  buildStickerAiDiffEntries,
  resolveStickerAiCardDraftValues,
  buildEditedStickerAiPatch,
}} from {json.dumps(webui_js.as_uri())};

// 1) Usage agent & scene labels
assert.equal(USAGE_AGENT_META.sticker_agent.label, "表情包助手");
assert.equal(USAGE_SCENE_LABELS.sticker_agent, "表情包助手");
assert.equal(USAGE_SCENE_LABELS.sticker_agent_vision, "表情包助手看图");
assert.equal(isBackgroundCall({{ trace_id: "sticker_agent:s1:ab12" }}), true);

// 2) Mention token splitting
const toks = splitStickerMentionTokens("请核实 #159 和 #42，忽略 abc#99");
assert.deepEqual(
  toks.filter((t) => t.type === "sticker_ref").map((t) => t.id),
  [159, 42]
);

// 3) Streaming SSE chunk parser (split across chunks)
const c1 = parseSseChunkBuffer('event: step\\ndata: {{"step_id":"1"}}\\n\\nevent: mes');
assert.equal(c1.events.length, 1);
assert.equal(c1.events[0].event, "step");
assert.equal(c1.events[0].data.step_id, "1");
const c2 = parseSseChunkBuffer(c1.remainder + 'sage\\ndata: {{"ok":true}}\\n\\n');
assert.equal(c2.events.length, 1);
assert.equal(c2.events[0].event, "message");
assert.equal(c2.events[0].data.ok, true);
assert.equal(c2.remainder, "");

// 4) Local sticker mention autocomplete filtering
const sample = [
  {{
    id: 12,
    description: "柴犬墨镜",
    ocr_text: "太酷了",
    category: "dog",
    emotion_tags: ["得意"],
  }},
  {{
    id: 125,
    description: "猫猫无语",
    ocr_text: "",
    category: "cat",
    emotion_tags: ["无语"],
  }},
  {{
    id: 9,
    description: "兔子开心",
    ocr_text: "",
    category: "rabbit",
    emotion_tags: ["开心"],
  }},
];
assert.deepEqual(
  filterStickerMentionCandidates(sample, "12").map((s) => s.id),
  [12, 125]
);
assert.deepEqual(
  filterStickerMentionCandidates(sample, "无语").map((s) => s.id),
  [125]
);

// 5) Proposal status badges
assert.equal(formatStickerCopilotProposalStatus("pending").label, "待确认");
assert.equal(formatStickerCopilotProposalStatus("auto_applied").label, "已自动应用");
assert.equal(formatStickerCopilotProposalStatus("dismissed").label, "已忽略");

// 6) Real edit-proposal diff & inline editor draft/validation pipeline
const item = {{
  id: 12,
  before: {{
    description: "旧柴犬",
    category: "dog",
    ocr_text: "",
    emotion_tags: ["开心"],
    usage_scenarios: ["打招呼"],
  }},
  patch: {{
    description: "戴墨镜柴犬",
    ocr_text: "太酷了",
  }},
}};
const diffs = buildStickerAiDiffEntries(item.before, item.patch);
assert.equal(diffs.length, 2);
assert.equal(diffs[0].beforeText, "旧柴犬");
assert.equal(diffs[0].afterText, "戴墨镜柴犬");

const draft = resolveStickerAiCardDraftValues(item, new Map(), new Map());
assert.equal(draft.description, "戴墨镜柴犬");
assert.equal(draft.emotion_tags_text, "开心");

const edited = buildEditedStickerAiPatch(item.before, {{
  description: "用户微调柴犬",
  category: "dog",
  ocr_text: "太酷了",
  emotion_tags: "开心、得意",
  usage_scenarios: "打招呼",
}});
assert.equal(edited.errors.length, 0);
assert.equal(edited.patch.description, "用户微调柴犬");
assert.deepEqual(edited.patch.emotion_tags, ["开心", "得意"]);

const badEdited = buildEditedStickerAiPatch(item.before, {{
  description: "超".repeat(90),
  category: "dog",
  ocr_text: "",
  emotion_tags: "",
  usage_scenarios: "",
}});
assert.ok(badEdited.errors.length > 0);

console.log("PR125_ESM_OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", esm_script],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"{proc.stderr}\n{proc.stdout}"
    assert "PR125_ESM_OK" in proc.stdout
