"""Tests for PR #113: Diary & Profile traces, unified trace_id, dual-bucket pruning."""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from spectra.config import (
    AccessConfig,
    AppConfig,
    DiaryConfig,
    JevConfig,
    LLMConfig,
    MemoryConfig,
    SignatureConfig,
    WebUIConfig,
    save_config,
)
from spectra.consolidation import MemoryConsolidator
from spectra.db import Database
from spectra.diary import DiaryManager, DiaryStore
from spectra.jev import JevClient
from spectra.llm import LLMClient
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.model_calls import (
    PROTECTED_BACKGROUND_SCENES,
    ModelCallStore,
    is_background_trace_id,
)
from spectra.model_transport import (
    ModelCallEvent,
    TokenUsage,
    model_call_scope,
)
from spectra.personas import PersonaStore
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.sessions import ClosedEpisode, SessionStore
from spectra.signature import SignatureManager
from spectra.webui import create_webui_app

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WEBUI_JS = _REPO_ROOT / "spectra" / "static" / "webui.js"
_WEBUI_HTML = _REPO_ROOT / "spectra" / "static" / "webui.html"
_WEBUI_CSS = _REPO_ROOT / "spectra" / "static" / "webui.css"


def _ev(**kw: Any) -> ModelCallEvent:
    base = ModelCallEvent(
        scene="chat_reply",
        role_label="chat_reply",
        protocol="openai_chat",
        provider_host="api.example.invalid",
        endpoint_path="/v1/chat/completions",
        model="test-model",
        status="ok",
        http_status=200,
        started_at=1_700_000_000.0,
        latency_ms=120.0,
        usage=TokenUsage(100, 40, 25, 0, 125),
        request_payload={"model": "test-model", "messages": []},
        response_payload={"choices": [{"message": {"content": "ok"}}]},
        reasoning_content="",
        output_text="ok",
        error_code="",
        error_body="",
        trace_id="tr-chat-1",
        session_key="group:1001",
    )
    return dataclasses.replace(base, **kw) if kw else base


def _openai_json(content: str, model: str = "test-model") -> dict[str, Any]:
    return {
        "id": "cmpl-test",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 80,
            "prompt_cache_hit_tokens": 40,
            "completion_tokens": 20,
        },
    }


def _make_llm(responses: list[str]) -> tuple[httpx.AsyncClient, LLMClient]:
    from openai import AsyncOpenAI
    from tenacity import wait_none

    idx = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal idx
        text = responses[min(idx, len(responses) - 1)]
        idx += 1
        return httpx.Response(200, json=_openai_json(text))

    hc = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sdk = AsyncOpenAI(
        api_key="sk-test",
        base_url="https://api.example.invalid/v1",
        http_client=hc,
        max_retries=0,
    )
    llm = LLMClient(
        LLMConfig(
            api_key="sk-test",
            base_url="https://api.example.invalid/v1",
            model="test-model",
            max_retries=1,
        ),
        openai_client=sdk,
        retry_wait=wait_none(),
    )
    return hc, llm


class _StubSignatureAdapter:
    def __init__(self) -> None:
        self.signatures: list[str] = []

    async def set_self_longnick(self, text: str) -> bool:
        self.signatures.append(text)
        return True


async def test_diary_four_stages_share_unified_trace_id(tmp_path: Path) -> None:
    """All 4 diary stages share run_trace_id while diary_session keeps session_key."""
    db = Database(tmp_path / "spectra.db")
    await db.connect()
    cfg = AppConfig(
        access=AccessConfig(owner_qq="90001"),
        diary=DiaryConfig(
            enabled=True,
            min_user_messages=1,
            jev_worth_threshold=0.1,
            settle_hour=4,
            settle_minute=0,
        ),
        signature=SignatureConfig(enabled=True, update_after_diary=True),
    )
    events: list[ModelCallEvent] = []
    hc_llm: httpx.AsyncClient | None = None
    hc_jev: httpx.AsyncClient | None = None
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        persona_store = PersonaStore(db)
        await persona_store.init()
        diary_store = DiaryStore(db, cfg)
        await diary_store.init()

        tz = ZoneInfo(cfg.session.timezone)
        t_msg = int(datetime(2026, 12, 24, 15, 30, tzinfo=tz).timestamp())
        await msg_store.append_message(
            group_id="10010",
            user_id="20001",
            sender_name="测试成员甲",
            role="user",
            content="今天聊了新番和咖啡。",
            created_at=t_msg,
        )
        await msg_store.append_message(
            group_id=None,
            user_id="90001",
            sender_name="测试主人",
            role="user",
            content="今天忙完记得早点休息。",
            created_at=t_msg + 60,
        )

        # Jev mock returning worth=True for both candidates
        def jev_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "dec-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {"s_0": True, "s_1": True}, ensure_ascii=False
                                ),
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 5},
                },
            )

        hc_jev = httpx.AsyncClient(transport=httpx.MockTransport(jev_handler))
        jev_client = JevClient(
            JevConfig(
                enabled=True,
                api_key="sk-jev",
                base_url="https://jev.example.invalid/v1",
                model="jev-test",
                protocol="openai_chat",
            ),
            http_client=hc_jev,
        )

        sub_json = json.dumps(
            {
                "mood": "开心",
                "summary": "聊了有趣的话题。",
                "highlights": ["新番讨论"],
                "unspoken_thought": "",
                "owner_watch_item": "",
            },
            ensure_ascii=False,
        )
        sup_json = json.dumps(
            {
                "title": "充实的一天",
                "mood": "轻松",
                "tier": "normal",
                "public_diary": "今天在群里聊了新番。",
                "private_diary": "主人叮嘱早点休息。",
                "owner_brief": "一切顺利。",
            },
            ensure_ascii=False,
        )
        hc_llm, llm = _make_llm([sub_json, sub_json, sup_json, "今日好心情"])
        sig_adapter = _StubSignatureAdapter()
        sig_mgr = SignatureManager(
            db,
            cfg,
            persona_store=persona_store,
            llm_client=llm,
            diary_store=diary_store,
            adapter=sig_adapter,  # type: ignore[arg-type]
        )
        await sig_mgr.init()

        async def _on_created(daily: Any) -> None:
            await sig_mgr.update_from_diary(daily)

        mgr = DiaryManager(
            db,
            cfg,
            diary_store=diary_store,
            message_store=msg_store,
            persona_store=persona_store,
            llm_client=llm,
            jev_client=jev_client,
            on_daily_diary_created=_on_created,
        )

        with model_call_scope(sink=events):
            rec = await mgr.generate_for_date("2026-12-24", force=True)
        assert rec is not None
        assert sig_adapter.signatures == ["今日好心情"]

        scenes = [e.scene for e in events]
        assert "jev_diary" in scenes
        assert scenes.count("diary_session") == 2
        assert "diary_summary" in scenes
        assert "signature" in scenes

        tids = {e.trace_id for e in events}
        assert len(tids) == 1
        run_tid = next(iter(tids))
        assert isinstance(run_tid, str) and run_tid.startswith("diary:2026-12-24:")

        by_scene: dict[str, list[ModelCallEvent]] = {}
        for e in events:
            by_scene.setdefault(e.scene, []).append(e)
        assert by_scene["jev_diary"][0].session_key == "diary:2026-12-24"
        assert {e.session_key for e in by_scene["diary_session"]} == {
            "group:10010",
            "private:90001",
        }
        assert by_scene["diary_summary"][0].session_key == "diary:2026-12-24"
        assert by_scene["signature"][0].session_key == "signature:2026-12-24"

        # Explicit trace_id parameter on update_from_diary also works directly
        sig_events: list[ModelCallEvent] = []
        with model_call_scope(sink=sig_events):
            await sig_mgr.update_from_diary(rec, trace_id="diary:2026-12-24:deadbeef")
        assert len(sig_events) == 1
        assert sig_events[0].trace_id == "diary:2026-12-24:deadbeef"
        assert sig_events[0].session_key == "signature:2026-12-24"
    finally:
        if hc_llm is not None:
            await hc_llm.aclose()
        if hc_jev is not None:
            await hc_jev.aclose()
        await db.close()


async def test_profile_synthesis_and_consolidation_unified_trace_ids(
    tmp_path: Path,
) -> None:
    """Profile synthesis and consolidation chain calls under unified trace_ids."""
    cfg = AppConfig(
        memory=MemoryConfig(
            enabled=True,
            profile_synthesis_enabled=True,
            consolidation_enabled=True,
            min_group_messages_for_profile=1,
            min_group_observations_for_profile=1,
            min_private_messages_for_profile=1,
            min_private_observations_for_profile=1,
            group_profile_max_chars=100,
            user_detailed_profile_max_chars=100,
        )
    )
    db = Database(tmp_path / "spectra.db")
    await db.connect()
    hc_prof: httpx.AsyncClient | None = None
    hc_cons: httpx.AsyncClient | None = None
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()
        sess_store = SessionStore(db, msg_store, cfg.session)
        await sess_store.init()

        m1 = await msg_store.append_message(
            group_id="20020",
            user_id="30001",
            sender_name="测试群友A",
            role="user",
            content="我最近很喜欢喝手冲咖啡，周末常去探店。",
            created_at=1_700_000_100,
        )
        await msg_store.append_message(
            group_id=None,
            user_id="30002",
            sender_name="测试私聊B",
            role="user",
            content="最近在准备下个月的旅行攻略，有点兴奋。",
            created_at=1_700_000_200,
        )
        await mem_store.add_profile_observation(
            "group", note="群里气氛轻松爱聊咖啡", group_id="20020", now=1_700_000_150
        )
        await mem_store.add_profile_observation(
            "user_private", note="热衷旅行规划", user_id="30002", now=1_700_000_250
        )

        # Responses: group synth (long -> triggers profile_compress), group compress,
        # private synth (long -> triggers profile_compress), private compress.
        long_text = (
            "这是一段故意写得很长的测试画像文本，用来确保超过一百字上限并触发长度压缩调用链。"
            * 4
        )
        hc_prof, llm_prof = _make_llm(
            [
                json.dumps(
                    {"group_profile": long_text, "user_brief_updates": []},
                    ensure_ascii=False,
                ),
                "轻松爱聊咖啡的群。",
                json.dumps({"detailed_profile": long_text}, ensure_ascii=False),
                "热爱旅行规划。",
            ]
        )
        synth = ProfileSynthesisManager(
            config=cfg,
            message_store=msg_store,
            memory_store=mem_store,
            llm_client=llm_prof,
        )
        prof_events: list[ModelCallEvent] = []
        with model_call_scope(sink=prof_events):
            report = await synth.run_once(force=True)
        assert report.groups_updated == 1
        assert report.private_users_updated == 1

        grp_evs = [e for e in prof_events if e.session_key == "group:20020"]
        priv_evs = [e for e in prof_events if e.session_key == "private:30002"]
        assert [e.scene for e in grp_evs] == ["profile_synthesis", "profile_compress"]
        assert len({e.trace_id for e in grp_evs}) == 1
        assert str(grp_evs[0].trace_id).startswith("profile:group:20020:")

        assert [e.scene for e in priv_evs] == ["profile_synthesis", "profile_compress"]
        assert len({e.trace_id for e in priv_evs}) == 1
        assert str(priv_evs[0].trace_id).startswith("profile:private:30002:")

        # Consolidation: episode + topic
        hc_cons, llm_cons = _make_llm(
            [
                json.dumps({"memory_ops": [], "jargon_ops": []}),
                json.dumps({"group_note": "爱聊手冲", "user_notes": []}),
                json.dumps({"memory_ops": [], "jargon_ops": []}),
                json.dumps({"group_note": "话题观察", "user_notes": []}),
            ]
        )
        consolidator = MemoryConsolidator(
            config=cfg,
            message_store=msg_store,
            session_store=sess_store,
            memory_store=mem_store,
            llm_client=llm_cons,
        )
        m1_recs = await msg_store.get_messages_in_range(
            group_id="20020", user_id="", start_id=m1, end_id=m1
        )
        ep_events: list[ModelCallEvent] = []
        ep = ClosedEpisode("group:20020", "20020", "", 1, m1, m1, 1_700_000_300)
        with model_call_scope(sink=ep_events):
            await consolidator.consolidate_episode(ep)
        assert [e.scene for e in ep_events] == ["memory_extract", "profile_observe"]
        assert {e.session_key for e in ep_events} == {"group:20020"}
        assert len({e.trace_id for e in ep_events}) == 1
        assert str(ep_events[0].trace_id).startswith("memory:group:20020:")

        class _StubTopic:
            id = 7
            session_key = "group:20020"
            title = "咖啡话题"
            summary = "讨论手冲"
            end_reason = "idle"
            ended_at = 1_700_000_400

        topic_events: list[ModelCallEvent] = []
        with model_call_scope(sink=topic_events):
            await consolidator.consolidate_topic(_StubTopic(), m1_recs)
        assert [e.scene for e in topic_events] == ["memory_extract", "profile_observe"]
        assert {e.session_key for e in topic_events} == {"group:20020"}
        assert len({e.trace_id for e in topic_events}) == 1
        assert str(topic_events[0].trace_id).startswith("memory:group:20020:")
        assert topic_events[0].trace_id != ep_events[0].trace_id
    finally:
        if hc_prof is not None:
            await hc_prof.aclose()
        if hc_cons is not None:
            await hc_cons.aclose()
        await db.close()


def test_dual_bucket_pruning_and_background_only_compat(tmp_path: Path) -> None:
    """Normal calls cannot evict protected calls; background_only covers prefixes."""
    db_path = tmp_path / "calls.db"
    store = ModelCallStore(db_path, max_rows=3, protected_max_rows=4, prune_every=1)
    try:
        # Insert 3 protected background records
        p1 = store.record(
            _ev(
                scene="diary_summary",
                trace_id="diary:2026-12-24:1111aaaa",
                session_key="diary:2026-12-24",
            )
        )
        p2 = store.record(
            _ev(
                scene="profile_synthesis",
                trace_id="profile:group:1001:2222bbbb",
                session_key="group:1001",
            )
        )
        p3 = store.record(
            _ev(
                scene="memory_extract",
                trace_id="memory:group:1001:3333cccc",
                session_key="group:1001",
            )
        )
        # Flood with 8 high-frequency non-protected calls
        normal_ids = [
            store.record(
                _ev(
                    scene="embedding_memory" if i % 2 == 0 else "director",
                    trace_id=f"tr-live-{i}",
                    session_key="group:1001",
                )
            )
            for i in range(8)
        ]
        # All 3 protected rows MUST survive
        assert p1 and store.get_call_detail(p1) is not None
        assert p2 and store.get_call_detail(p2) is not None
        assert p3 and store.get_call_detail(p3) is not None
        # Only latest 3 normal rows survive
        for old_nid in normal_ids[:-3]:
            assert old_nid and store.get_call_detail(old_nid) is None
        for kept_nid in normal_ids[-3:]:
            assert kept_nid and store.get_call_detail(kept_nid) is not None

        # Adding 2 more protected rows (5 > protected_max_rows=4) evicts oldest (p1)
        p4 = store.record(
            _ev(
                scene="signature",
                trace_id=None,
                session_key="signature:2026-12-24",
            )
        )
        p5 = store.record(
            _ev(
                scene="jev_diary",
                trace_id="diary:2026-12-25:4444dddd",
                session_key="diary:2026-12-25",
            )
        )
        assert store.get_call_detail(p1) is None
        assert p2 and store.get_call_detail(p2) is not None
        assert p4 and store.get_call_detail(p4) is not None
        assert p5 and store.get_call_detail(p5) is not None

        # background_only matches legacy trace_id=None and structured prefixes
        bg_rows = store.list_calls(background_only=True, limit=50)
        bg_ids = [r["id"] for r in bg_rows]
        assert set(bg_ids) == {p2, p3, p4, p5}
        assert is_background_trace_id(None) is True
        assert is_background_trace_id("") is True
        assert is_background_trace_id("diary:2026-12-24:1111aaaa") is True
        assert is_background_trace_id("profile:group:1001:2222bbbb") is True
        assert is_background_trace_id("memory:group:1001:3333cccc") is True
        assert is_background_trace_id("tr-live-1") is False
        assert {
            "diary_session",
            "diary_summary",
            "jev_diary",
            "signature",
            "profile_observe",
            "profile_synthesis",
            "profile_compress",
            "memory_extract",
        } <= PROTECTED_BACKGROUND_SCENES
    finally:
        store.close()


async def test_webui_diary_and_profile_trace_apis_and_legacy_merge(
    tmp_path: Path,
) -> None:
    """Verify diary trace API (modern + legacy ±10m merge) and profile trace API."""
    db_path = tmp_path / "spectra.db"
    cfg_path = tmp_path / "config.json"
    save_config(AppConfig(), cfg_path)
    store = ModelCallStore(db_path, max_rows=0)
    try:
        base_ts = 1_735_000_000.0
        # Legacy diary run (trace_id=None) for 2026-12-24
        store.record(
            _ev(
                scene="diary_session",
                trace_id=None,
                session_key="group:1001",
                started_at=base_ts - 900.0,  # -15 min -> outside ±10m window
            )
        )
        leg_sub = store.record(
            _ev(
                scene="diary_session",
                trace_id=None,
                session_key="group:1001",
                started_at=base_ts - 120.0,  # -2 min -> inside ±10m window
                latency_ms=200.0,
            )
        )
        leg_sup = store.record(
            _ev(
                scene="diary_summary",
                trace_id=None,
                session_key="diary:2026-12-24",
                started_at=base_ts,
                latency_ms=300.0,
            )
        )
        leg_sig = store.record(
            _ev(
                scene="signature",
                trace_id=None,
                session_key="signature:2026-12-24",
                started_at=base_ts + 30.0,
                latency_ms=100.0,
            )
        )

        # Modern unified diary run for 2026-12-24 (newer)
        mod_tid = "diary:2026-12-24:abcd1234"
        m1 = store.record(
            _ev(
                scene="jev_diary",
                trace_id=mod_tid,
                session_key="diary:2026-12-24",
                started_at=base_ts + 3600.0,
                latency_ms=50.0,
            )
        )
        m2 = store.record(
            _ev(
                scene="diary_session",
                trace_id=mod_tid,
                session_key="group:1001",
                started_at=base_ts + 3601.0,
                latency_ms=150.0,
            )
        )
        m3 = store.record(
            _ev(
                scene="diary_summary",
                trace_id=mod_tid,
                session_key="diary:2026-12-24",
                started_at=base_ts + 3602.0,
                latency_ms=250.0,
                status="http_error",
                http_status=502,
            )
        )

        # Profile traces for group:1001 (1 legacy + 1 modern synthesis)
        p_leg = store.record(
            _ev(
                scene="profile_observe",
                trace_id=None,
                session_key="group:1001",
                started_at=base_ts + 10.0,
            )
        )
        p_syn1 = store.record(
            _ev(
                scene="profile_synthesis",
                trace_id="profile:group:1001:aaaa1111",
                session_key="group:1001",
                started_at=base_ts + 500.0,
            )
        )
        p_syn2 = store.record(
            _ev(
                scene="profile_compress",
                trace_id="profile:group:1001:aaaa1111",
                session_key="group:1001",
                started_at=base_ts + 502.0,
            )
        )
        # Non-profile scene for same session must NOT appear in /api/profiles/traces
        store.record(
            _ev(
                scene="chat_reply",
                trace_id="tr-chat-999",
                session_key="group:1001",
                started_at=base_ts + 600.0,
            )
        )
        store.flush()

        app = create_webui_app(
            webui_config=WebUIConfig(auth_token="secret-token"),
            config_path=cfg_path,
            model_call_store=store,
        )
        client = app.test_client()
        headers = {"Authorization": "Bearer secret-token"}

        # Auth check
        r_unauth = await client.get("/api/diaries/2026-12-24/traces")
        assert r_unauth.status_code == 401
        r_unauth_p = await client.get("/api/profiles/traces?session_key=group:1001")
        assert r_unauth_p.status_code == 401

        # Validation checks
        r_bad_date = await client.get("/api/diaries/2026-13-99/traces", headers=headers)
        assert r_bad_date.status_code == 400
        r_no_sk = await client.get("/api/profiles/traces", headers=headers)
        assert r_no_sk.status_code == 400

        # Diary traces: modern first, legacy second
        r_diary = await client.get("/api/diaries/2026-12-24/traces", headers=headers)
        assert r_diary.status_code == 200
        d_body = await r_diary.get_json()
        assert d_body["diary_date"] == "2026-12-24"
        runs = d_body["runs"]
        assert len(runs) == 2

        assert runs[0]["trace_id"] == mod_tid
        assert runs[0]["legacy"] is False
        assert [c["id"] for c in runs[0]["calls"]] == [m1, m2, m3]
        assert runs[0]["call_count"] == 3
        assert runs[0]["error_count"] == 1
        assert runs[0]["stages"] == ["jev_diary", "diary_session", "diary_summary"]

        assert runs[1]["legacy"] is True
        assert [c["id"] for c in runs[1]["calls"]] == [leg_sub, leg_sup, leg_sig]
        assert runs[1]["call_count"] == 3
        assert runs[1]["error_count"] == 0

        # Profile traces: modern grouped run + legacy single-step run
        r_prof = await client.get(
            "/api/profiles/traces?session_key=group:1001&limit=40", headers=headers
        )
        assert r_prof.status_code == 200
        p_body = await r_prof.get_json()
        assert p_body["session_key"] == "group:1001"
        p_runs = p_body["runs"]
        assert len(p_runs) == 2
        assert p_runs[0]["trace_id"] == "profile:group:1001:aaaa1111"
        assert p_runs[0]["legacy"] is False
        assert [c["id"] for c in p_runs[0]["calls"]] == [p_syn1, p_syn2]
        assert p_runs[1]["legacy"] is True
        assert [c["id"] for c in p_runs[1]["calls"]] == [p_leg]
    finally:
        store.close()


def test_webui_bg_trace_modal_node_esm_runtime() -> None:
    """Node ESM runtime test for PR #113 helpers and #bg-trace-modal rendering."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available in PATH")

    # Static hygiene checks: zero innerHTML in new code; modal in HTML & CSS
    html_src = _WEBUI_HTML.read_text(encoding="utf-8")
    css_src = _WEBUI_CSS.read_text(encoding="utf-8")
    js_src = _WEBUI_JS.read_text(encoding="utf-8")
    assert 'id="bg-trace-modal"' in html_src
    assert "#bg-trace-modal" in css_src
    assert "innerHTML" not in js_src[js_src.find("PR #113:") :]

    script = f"""
import assert from "node:assert/strict";

class FakeClassList {{
  constructor(initial = []) {{ this._set = new Set(initial); }}
  add(...xs) {{ xs.forEach((x) => this._set.add(x)); }}
  remove(...xs) {{ xs.forEach((x) => this._set.delete(x)); }}
  toggle(x, force) {{
    if (force === undefined) {{
      if (this._set.has(x)) this._set.delete(x);
      else this._set.add(x);
      return this._set.has(x);
    }}
    if (force) this._set.add(x);
    else this._set.delete(x);
    return Boolean(force);
  }}
  contains(x) {{ return this._set.has(x); }}
}}

class FakeElement {{
  constructor(tag) {{
    this.tagName = tag.toUpperCase();
    this.id = "";
    this.className = "";
    this.classList = new FakeClassList();
    this.children = [];
    this.dataset = {{}};
    this.attributes = {{}};
    this.listeners = {{}};
    this._textContent = "";
  }}
  get textContent() {{
    if (this.children.length === 0) return this._textContent;
    return this.children.map((c) => c.textContent ?? "").join("");
  }}
  set textContent(v) {{
    this._textContent = String(v ?? "");
    this.children = [];
  }}
  appendChild(child) {{
    if (child && child._isFragment) {{
      this.children.push(...child.children);
      child.children = [];
    }} else if (child) {{
      this.children.push(child);
    }}
    return child;
  }}
  append(...nodes) {{
    for (const n of nodes) {{
      if (typeof n === "string") {{
        this.appendChild({{ textContent: n }});
      }} else {{
        this.appendChild(n);
      }}
    }}
  }}
  setAttribute(k, v) {{ this.attributes[k] = String(v); }}
  getAttribute(k) {{ return this.attributes[k] ?? null; }}
  addEventListener(type, fn) {{
    (this.listeners[type] ||= []).push(fn);
  }}
  click() {{
    for (const fn of this.listeners.click || []) fn({{ target: this }});
  }}
  querySelectorAll(cls) {{
    const out = [];
    const target = cls.replace(/^\\./, "");
    const walk = (el) => {{
      for (const ch of el.children || []) {{
        if ((ch.className || "").split(/\\s+/).includes(target)) out.push(ch);
        walk(ch);
      }}
    }};
    walk(this);
    return out;
  }}
}}

const byId = new Map();
for (const id of [
  "bg-trace-modal",
  "bg-trace-modal-title",
  "bg-trace-modal-subtitle",
  "bg-trace-modal-close",
  "bg-trace-modal-body",
]) {{
  const el = new FakeElement("div");
  el.id = id;
  if (id === "bg-trace-modal") el.classList.add("hidden");
  byId.set(id, el);
}}

globalThis.document = {{
  getElementById: (id) => byId.get(id) || null,
  createElement: (tag) => new FakeElement(tag),
  createDocumentFragment: () => ({{
    _isFragment: true,
    children: [],
    appendChild(c) {{ this.children.push(c); return c; }},
  }}),
  createTextNode: (t) => ({{ textContent: String(t) }}),
}};

const noopStorage = {{
  getItem: () => "",
  setItem: () => {{}},
  removeItem: () => {{}},
}};
globalThis.sessionStorage = noopStorage;
globalThis.localStorage = noopStorage;

const fetched = [];
globalThis.fetch = async (url) => {{
  fetched.push(String(url));
  if (String(url).startsWith("/api/diaries/2026-12-24/traces")) {{
    return {{
      ok: true,
      status: 200,
      headers: {{ get: () => "application/json" }},
      json: async () => ({{
        diary_date: "2026-12-24",
        runs: [
          {{
            trace_id: "diary:2026-12-24:1122aabb",
            legacy: false,
            started_at: 1735003600,
            call_count: 2,
            total_latency_ms: 320,
            total_input_tokens: 200,
            total_cached_tokens: 100,
            total_output_tokens: 40,
            error_count: 0,
            calls: [
              {{
                id: 11, scene: "jev_diary", session_key: "diary:2026-12-24",
                model: "jev-m", latency_ms: 80, input_tokens: 50,
                cached_tokens: 0, output_tokens: 5, status: "ok",
              }},
              {{
                id: 12, scene: "diary_session", session_key: "group:1001",
                model: "chat-m", latency_ms: 240, input_tokens: 150,
                cached_tokens: 100, output_tokens: 35, status: "ok",
              }},
            ],
          }},
          {{
            trace_id: "legacy:diary:2026-12-24",
            legacy: true,
            started_at: 1735000000,
            call_count: 1,
            total_latency_ms: 100,
            total_input_tokens: 80,
            total_cached_tokens: 0,
            total_output_tokens: 20,
            error_count: 0,
            calls: [
              {{
                id: 10, scene: "diary_summary", session_key: "diary:2026-12-24",
                model: "chat-m", latency_ms: 100, input_tokens: 80,
                cached_tokens: 0, output_tokens: 20, status: "ok",
              }},
            ],
          }},
        ],
      }}),
    }};
  }}
  if (String(url).startsWith("/api/profiles/traces")) {{
    return {{
      ok: true,
      status: 200,
      headers: {{ get: () => "application/json" }},
      json: async () => ({{
        session_key: "group:1001",
        runs: [
          {{
            trace_id: "profile:group:1001:ccdd3344",
            legacy: false,
            started_at: 1735004000,
            call_count: 1,
            total_latency_ms: 210,
            total_input_tokens: 120,
            total_cached_tokens: 60,
            total_output_tokens: 30,
            error_count: 0,
            calls: [
              {{
                id: 21, scene: "profile_synthesis", session_key: "group:1001",
                model: "chat-m", latency_ms: 210, input_tokens: 120,
                cached_tokens: 60, output_tokens: 30, status: "ok",
              }},
            ],
          }},
        ],
      }}),
    }};
  }}
  return {{
    ok: true,
    status: 200,
    headers: {{ get: () => "application/json" }},
    json: async () => ({{ id: 12, scene: "diary_session", status: "ok" }}),
  }};
}};

const mod = await import({_WEBUI_JS.as_uri()!r});

assert.equal(mod.isBackgroundTraceId(null), true);
assert.equal(mod.isBackgroundTraceId(""), true);
assert.equal(mod.isBackgroundTraceId("diary:2026-12-24:1122aabb"), true);
assert.equal(mod.isBackgroundTraceId("profile:group:1001:aa11"), true);
assert.equal(mod.isBackgroundTraceId("memory:group:1001:bb22"), true);
assert.equal(mod.isBackgroundTraceId("tr-chat-99"), false);
assert.equal(mod.isBackgroundCall({{ trace_id: "diary:2026-12-24:1122aabb" }}), true);
assert.equal(mod.isBackgroundCall({{ trace_id: "tr-chat-99" }}), false);
assert.equal(mod.getBgTraceStageMeta("signature").label, "自动个性签名");
assert.equal(mod.getBgTraceStageMeta("profile_compress").label, "长度压缩");

await mod.openDiaryTraceModal("2026-12-24", {{
  highlightSessionKey: "group:1001",
  runId: "eval-r1",
}});
const modal = byId.get("bg-trace-modal");
const body = byId.get("bg-trace-modal-body");
assert.equal(modal.classList.contains("hidden"), false);
assert.ok(fetched[0].includes("run_id=eval-r1"));
const cards = body.querySelectorAll(".bg-trace-run-card");
assert.equal(cards.length, 2);
// Latest run expanded, older run collapsed
const stepsWraps = body.querySelectorAll(".bg-trace-run-steps");
assert.equal(stepsWraps[0].className.includes("hidden"), false);
assert.equal(stepsWraps[1].className.includes("hidden"), true);
// Highlighted step matches group:1001
const highlighted = body.querySelectorAll(".is-highlighted");
assert.equal(highlighted.length, 1);
assert.equal(highlighted[0].dataset.callId, "12");

// Toggle older run open
const heads = body.querySelectorAll(".bg-trace-run-head");
heads[1].click();
const afterToggle = body.querySelectorAll(".bg-trace-run-steps")[1];
assert.equal(afterToggle.className.includes("hidden"), false);

// Open profile trace modal
await mod.openProfileTraceModal("group:1001", {{ label: "测试群A" }});
assert.ok(byId.get("bg-trace-modal-subtitle").textContent.includes("测试群A"));
assert.equal(body.querySelectorAll(".bg-trace-run-card").length, 1);

mod.closeBgTraceModal();
assert.equal(modal.classList.contains("hidden"), true);
console.log("OK");
"""
    res = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, (
        f"Node test failed:\\nSTDOUT:\\n{res.stdout}\\nSTDERR:\\n{res.stderr}"
    )
    assert "OK" in res.stdout
