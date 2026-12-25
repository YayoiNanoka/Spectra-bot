"""Tests for PR #110: Usage Analytics v3 (session dashboards, funnel, latency, tabs)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from spectra.bot import SpectraBot
from spectra.config import AppConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.messages import MessageStore
from spectra.model_calls import ModelCallStore
from spectra.model_transport import ModelCallEvent, TokenUsage, model_call_scope
from spectra.personas import PersonaStore
from spectra.usage import (
    _MIGRATIONS,
    UsageRecord,
    UsageStore,
    normalize_usage_session_key,
)
from spectra.webui import create_webui_app


async def test_sqlite_v2_to_v3_migration_preserves_history_and_is_idempotent() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    now_ts = datetime(2026, 8, 1, 15, 30, tzinfo=tz).timestamp()
    hb = (int(datetime(2026, 8, 1, 10, 0, tzinfo=tz).timestamp()) // 3600) * 3600

    async with Database(":memory:") as db:
        # Simulate a v2 database with existing rows
        await db.migrate("model_usage_hourly", _MIGRATIONS[:2])
        await db.execute(
            """
            INSERT INTO model_usage_hourly (
                hour_bucket, kind, scene, model, persona_id,
                request_count, error_count, local_cache_hits,
                input_tokens, cached_tokens, output_tokens, reasoning_tokens,
                total_latency_ms, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                hb,
                "llm",
                "chat_reply",
                "gpt-5",
                "persona_alpha",
                2,
                0,
                0,
                1000,
                800,
                200,
                0,
                800.0,
                hb,
            ),
        )

        # Upgrade to v3 and run init() twice for idempotency
        store = UsageStore(db)
        await store.init()
        await store.init()

        rows = await db.fetchall(
            "SELECT kind, scene, model, persona_id, session_key, request_count, "
            "input_tokens FROM model_usage_hourly"
        )
        assert len(rows) == 1
        assert str(rows[0]["session_key"]) == ""
        assert int(rows[0]["input_tokens"]) == 1000

        # New session-scoped row coexists in the same hour_bucket without colliding
        await store.record(
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="gpt-5",
                input_tokens=600,
                cached_tokens=300,
                output_tokens=100,
                latency_ms=400.0,
                timestamp=hb + 60,
                persona_id="persona_alpha",
                session_key="group:100101",
            )
        )

        summary = await store.query_summary(
            window="today", tz_name="Asia/Shanghai", now=now_ts
        )
        assert summary["totals"]["request_count"] == 3
        assert summary["totals"]["input_tokens"] == 1600
        assert summary["totals"]["uncached_input_tokens"] == 500
        assert summary["totals"]["effective_input_tokens"] == 610
        assert summary["totals"]["cache_savings_ratio"] == round((1600 - 610) / 1600, 4)

        global_only = await store.query_summary(
            window="today", session="__GLOBAL__", tz_name="Asia/Shanghai", now=now_ts
        )
        assert global_only["session"] == "__global__"
        assert global_only["totals"]["request_count"] == 2
        assert global_only["totals"]["input_tokens"] == 1000

        grp_only = await store.query_summary(
            window="today", session="group:100101", tz_name="Asia/Shanghai", now=now_ts
        )
        assert grp_only["session"] == "group:100101"
        assert grp_only["totals"]["request_count"] == 1
        assert grp_only["totals"]["input_tokens"] == 600
        # available_sessions is NOT filtered by the single session selection
        avail_keys = {item["session_key"] for item in grp_only["available_sessions"]}
        assert avail_keys == {"group:100101", ""}


def test_normalize_usage_session_key() -> None:
    assert normalize_usage_session_key("group:100101") == "group:100101"
    assert normalize_usage_session_key("  GROUP:100101  ") == "group:100101"
    assert normalize_usage_session_key("private:200202") == "private:200202"
    assert normalize_usage_session_key("diary:2026-12-24") == ""
    assert normalize_usage_session_key("signature:daily") == ""
    assert normalize_usage_session_key("spectra:detective") == ""
    assert normalize_usage_session_key("group:") == ""
    assert normalize_usage_session_key("private:   ") == ""
    assert normalize_usage_session_key("") == ""
    assert normalize_usage_session_key(None) == ""


async def test_bot_record_usage_with_context_session_key_propagation(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(
        db={"path": tmp_path / "bot_v3.db"},
        vision={"enabled": False},
        memory={"enabled": False},
        stickers={"enabled": False},
        proactive={"enabled": False},
        diary={"enabled": False},
        signature={"enabled": False},
        web_search={"enabled": False},
        trace={"enabled": False},
        session={
            "prompts_dir": tmp_path / "prompts",
            "default_persona_id": "persona_default",
        },
    )
    bot = SpectraBot(cfg)
    await bot.start()
    try:
        assert bot._persona_store is not None
        assert bot.usage_store is not None
        await bot._persona_store.create_persona(
            persona_id="persona_default", system_prompt="default"
        )
        await bot._persona_store.create_persona(
            persona_id="persona_alpha", system_prompt="alpha"
        )
        await bot._persona_store.set_binding("group", "100101", "persona_alpha")

        with model_call_scope(session_key="group:100101", persona_id="persona_alpha"):
            await bot._record_usage_with_context(
                UsageRecord(
                    kind="llm",
                    scene="chat_reply",
                    model="gpt-5",
                    input_tokens=400,
                    output_tokens=100,
                )
            )
            # vision_inbound stays global for persona_id="" but keeps group session_key!
            await bot._record_usage_with_context(
                UsageRecord(
                    kind="vision",
                    scene="vision_inbound",
                    model="vlm-1",
                    input_tokens=300,
                    output_tokens=50,
                )
            )

        # Ephemeral diary scope collapses to session_key=""
        with model_call_scope(session_key="diary:2026-12-24"):
            await bot._record_usage_with_context(
                UsageRecord(
                    kind="llm",
                    scene="diary_summary",
                    model="gpt-5",
                    input_tokens=200,
                    output_tokens=40,
                )
            )

        summary = await bot.usage_store.query_summary(window="all")
        by_sess = {r["session_key"]: r for r in summary["by_session"]}
        assert by_sess["group:100101"]["input_tokens"] == 700
        assert by_sess["group:100101"]["scene_counts"]["speaker"] == 1
        assert by_sess["group:100101"]["scene_counts"]["vision"] == 1
        assert by_sess["group:100101"]["tokens_per_reply"] == 850
        assert by_sess[""]["input_tokens"] == 200
        assert by_sess[""]["tokens_per_reply"] is None

        # Verify vision_inbound retained persona_id="" while keeping group:100101
        global_p = await bot.usage_store.query_summary(
            window="all", persona="__global__"
        )
        assert global_p["totals"]["input_tokens"] == 300
        assert [r["session_key"] for r in global_p["by_session"]] == ["group:100101"]
    finally:
        await bot.close()


async def test_query_summary_by_session_scene_counts_and_heatmap() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    now_ts = datetime(2026, 8, 2, 23, 30, tzinfo=tz).timestamp()
    t_09 = datetime(2026, 8, 2, 9, 15, tzinfo=tz).timestamp()
    t_21 = datetime(2026, 8, 2, 21, 45, tzinfo=tz).timestamp()

    async with Database(":memory:") as db:
        store = UsageStore(db)
        await store.init()
        records = [
            UsageRecord(
                kind="director",
                scene="director",
                model="dir-m",
                input_tokens=500,
                cached_tokens=400,
                output_tokens=50,
                timestamp=t_09,
                session_key="group:100101",
            ),
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="gpt-5",
                input_tokens=1000,
                cached_tokens=600,
                output_tokens=200,
                timestamp=t_21,
                session_key="group:100101",
            ),
            UsageRecord(
                kind="director",
                scene="critic_gate",
                model="dir-m",
                input_tokens=300,
                cached_tokens=200,
                output_tokens=30,
                timestamp=t_21,
                session_key="group:100101",
            ),
            UsageRecord(
                kind="vision",
                scene="vision_inbound",
                model="vlm-1",
                input_tokens=400,
                cached_tokens=0,
                output_tokens=60,
                timestamp=t_21,
                session_key="group:100101",
            ),
            UsageRecord(
                kind="llm",
                scene="memory_extract",
                model="gpt-5",
                input_tokens=200,
                cached_tokens=0,
                output_tokens=40,
                timestamp=t_21,
                session_key="group:100101",
            ),
        ]
        for rec in records:
            await store.record(rec)

        summary = await store.query_summary(
            window="today", tz_name="Asia/Shanghai", now=now_ts
        )
        assert len(summary["by_session"]) == 1
        row = summary["by_session"][0]
        assert row["session_key"] == "group:100101"
        assert row["scene_counts"] == {
            "director": 1,
            "speaker": 1,
            "vision": 1,
            "critic": 1,
            "other": 1,
        }
        assert row["total_tokens"] == 2780
        assert row["tokens_per_reply"] == 2780
        assert row["uncached_input_tokens"] == 1200
        assert row["effective_input_tokens"] == 1320
        assert row["cache_savings_ratio"] == round((2400 - 1320) / 2400, 4)

        heatmap = summary["hourly_heatmap"]
        assert len(heatmap) == 24
        assert [h["hour"] for h in heatmap] == list(range(24))
        assert heatmap[9]["total_tokens"] == 550
        assert heatmap[9]["request_count"] == 1
        assert heatmap[9]["cache_hit_rate"] == 0.8
        assert heatmap[21]["total_tokens"] == 2230
        assert heatmap[21]["request_count"] == 4
        assert heatmap[0]["total_tokens"] == 0
        assert heatmap[0]["cache_hit_rate"] is None


async def test_webui_api_usage_v3_sessions_funnel_and_latency_health(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "webui_v3.db"
    trace_path = tmp_path / "traces.jsonl"
    cfg_path = tmp_path / "config.json"
    save_config(
        AppConfig(
            db={"path": db_path},
            webui={"enabled": True, "auth_token": "tok-v3"},
            session={
                "prompts_dir": tmp_path / "prompts",
                "timezone": "Asia/Shanghai",
                "default_persona_id": "persona_default",
            },
            trace={"enabled": True, "path": trace_path},
        ),
        cfg_path,
    )

    tz = ZoneInfo("Asia/Shanghai")
    now_dt = datetime.now(tz=tz)
    now_ts = now_dt.timestamp()
    recent_ts = now_ts - 60

    class _StubAdapter:
        async def get_group_name(self, group_id: str) -> str:
            return {"100101": "测试群A"}.get(group_id, "")

        async def get_user_nickname(self, user_id: str) -> str:
            return ""

    async with Database(db_path) as db:
        p_store = PersonaStore(db, prompts_dir=tmp_path / "prompts")
        await p_store.init()
        await p_store.create_persona(
            persona_id="persona_default", system_prompt="default"
        )
        await p_store.create_persona(persona_id="persona_alpha", system_prompt="alpha")
        await p_store.set_binding("group", "100101", "persona_alpha")

        msg_store = MessageStore(db)
        await msg_store.init()
        await msg_store.append_message(
            group_id=None,
            user_id="200202",
            sender_name="小甲",
            role="user",
            content="你好",
        )
        sticker_reply_id = await msg_store.append_message(
            group_id="100101",
            user_id="900001",
            sender_name="Spectra",
            role="assistant",
            content="哈哈确实",
            created_at=recent_ts,
            media=[{"kind": "sticker", "description": "笑哭"}],
        )

        u_store = UsageStore(db)
        await u_store.init()
        await u_store.record(
            UsageRecord(
                kind="director",
                scene="director",
                model="dir-v3",
                input_tokens=800,
                cached_tokens=600,
                output_tokens=80,
                latency_ms=300.0,
                timestamp=recent_ts,
                persona_id="persona_alpha",
                session_key="group:100101",
            )
        )
        await u_store.record(
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="gpt-5",
                input_tokens=1200,
                cached_tokens=900,
                output_tokens=200,
                latency_ms=900.0,
                timestamp=recent_ts,
                persona_id="persona_alpha",
                session_key="group:100101",
            )
        )
        await u_store.record(
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="gpt-5",
                input_tokens=500,
                cached_tokens=250,
                output_tokens=100,
                latency_ms=500.0,
                timestamp=recent_ts,
                persona_id="persona_default",
                session_key="private:200202",
            )
        )
        await u_store.record(
            UsageRecord(
                kind="llm",
                scene="diary_summary",
                model="gpt-5",
                input_tokens=300,
                cached_tokens=0,
                output_tokens=60,
                latency_ms=400.0,
                timestamp=recent_ts,
                persona_id="persona_default",
                session_key="",
            )
        )

        # Populate model_calls for latency_health + critic_gate trace_id linkage
        mc_store = ModelCallStore(db_path)
        try:
            for idx, (scene, model, status, lat, tid, skey) in enumerate(
                [
                    ("director", "dir-v3", "ok", 100.0, "tr_pass", "group:100101"),
                    ("chat_reply", "gpt-5", "ok", 400.0, "tr_pass", "group:100101"),
                    ("critic_gate", "dir-v3", "ok", 200.0, "tr_pass", "group:100101"),
                    ("chat_reply", "gpt-5", "error", 1200.0, "tr_err", "group:100101"),
                    ("chat_reply", "gpt-5", "ok", 300.0, "tr_priv", "private:200202"),
                ]
            ):
                mc_store.record(
                    ModelCallEvent(
                        scene=scene,
                        role_label=scene,
                        protocol="openai",
                        provider_host="example.test",
                        endpoint_path="/v1/chat/completions",
                        model=model,
                        status=status,
                        http_status=200 if status == "ok" else 500,
                        started_at=recent_ts + idx,
                        latency_ms=lat,
                        usage=TokenUsage(
                            input_tokens=100, cached_tokens=50, output_tokens=20
                        ),
                        request_payload={},
                        response_payload={},
                        reasoning_content="",
                        output_text="",
                        error_code="" if status == "ok" else "http_500",
                        error_body="",
                        trace_id=tid,
                        session_key=skey,
                    )
                )
            mc_store.flush()
        finally:
            mc_store.close()

        # Write synthetic traces.jsonl
        iso_recent = datetime.fromtimestamp(recent_ts, tz=tz).isoformat()
        trace_lines = [
            # 1. Director ignore
            {
                "timestamp": iso_recent,
                "session_key": "group:100101",
                "group_id": "100101",
                "source": "director",
                "should_reply": False,
                "reason": "director_ignore",
                "reply_sent": False,
            },
            # 2. Director reply -> Speaker -> Critic PASS (model_calls tr_pass)
            #    Uses real TraceEntry shape: reply_db_id -> messages.media_json sticker
            {
                "timestamp": iso_recent,
                "session_key": "group:100101",
                "group_id": "100101",
                "source": "director",
                "should_reply": True,
                "reason": "director_reply",
                "reply_chars": 24,
                "reply_sent": True,
                "trace_id": "tr_pass",
                "reply_db_id": sticker_reply_id,
            },
            # 3. Director reply -> Speaker -> Critic DROP
            {
                "timestamp": iso_recent,
                "session_key": "group:100101",
                "group_id": "100101",
                "source": "director",
                "should_reply": True,
                "reason": "cancelled_critic",
                "skip_reason": "cancelled_critic",
                "reply_chars": 18,
                "reply_sent": False,
                "trace_id": "tr_drop",
            },
            # 4. Director reply -> Speaker [NO_REPLY]
            {
                "timestamp": iso_recent,
                "session_key": "group:100101",
                "group_id": "100101",
                "source": "director",
                "should_reply": True,
                "reason": "speaker_no_reply",
                "skip_reason": "speaker_no_reply",
                "reply_chars": 0,
                "reply_sent": False,
            },
            # 5. Private gate trace (must NOT pollute session=all Director funnel!)
            {
                "timestamp": iso_recent,
                "session_key": "private:200202",
                "group_id": None,
                "source": "gate",
                "should_reply": True,
                "reason": "private_reply",
                "reply_chars": 30,
                "reply_sent": True,
                "trace_id": "tr_priv",
            },
            # 6. Another private proactive trace (must NOT invert session=all funnel)
            {
                "timestamp": iso_recent,
                "session_key": "private:200202",
                "group_id": None,
                "source": "proactive",
                "should_reply": True,
                "reason": "proactive_private",
                "reply_chars": 16,
                "reply_sent": True,
            },
        ]
        trace_path.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in trace_lines)
            + "\n",
            encoding="utf-8",
        )

        app = create_webui_app(
            WebUIConfig(auth_token="tok-v3"),
            config_path=cfg_path,
            bot_running=True,
            usage_store=u_store,
            persona_store=p_store,
            message_store=msg_store,
            adapter=_StubAdapter(),  # type: ignore[arg-type]
        )
        headers = {"Authorization": "Bearer tok-v3"}
        async with app.test_app():
            c = app.test_client()
            resp = await c.get("/api/usage?window=7d", headers=headers)
            assert resp.status_code == 200
            data = await resp.get_json()

            # Session friendly names & bound personas
            by_sess = {r["session_key"]: r for r in data["by_session"]}
            assert by_sess["group:100101"]["session_name"] == "测试群A"
            assert by_sess["group:100101"]["session_type"] == "group"
            assert by_sess["group:100101"]["bound_persona_id"] == "persona_alpha"
            assert by_sess["private:200202"]["session_name"] == "小甲"
            assert by_sess["private:200202"]["session_type"] == "private"
            assert by_sess[""]["session_name"] == "全局 / 系统任务"
            assert by_sess[""]["session_type"] == "global"

            # Funnel assertions
            funnel = data["funnel"]
            assert funnel["director_evaluated"] == 4
            assert funnel["director_replied"] == 3
            assert funnel["speaker_generated"] == 2
            assert funnel["speaker_no_reply"] == 1
            assert funnel["critic_triggered"] == 2
            assert funnel["critic_passed"] == 1
            assert funnel["critic_dropped"] == 1
            assert funnel["delivered"] == 1
            assert funnel["sticker_delivered"] == 1
            assert funnel["reply_rate"] == 0.75
            assert funnel["critic_drop_rate"] == 0.5
            assert funnel["sticker_rate"] == 1.0

            # Latency health assertions (window=7d earlier than model_calls -> clipped)
            lh = data["latency_health"]
            assert lh["sample_count"] == 5
            assert lh["window_clipped"] is True
            assert lh["overall"]["count"] == 5
            assert lh["overall"]["error_count"] == 1
            assert lh["overall"]["error_rate"] == 0.2
            assert lh["overall"]["p50_ms"] == 300.0
            assert lh["overall"]["p95_ms"] is not None
            assert lh["overall"]["p95_ms"] >= 1000.0

            # Session filter narrows funnel & latency_health too
            grp_resp = await c.get(
                "/api/usage?window=7d&session=group:100101", headers=headers
            )
            assert grp_resp.status_code == 200
            grp_data = await grp_resp.get_json()
            assert grp_data["session"] == "group:100101"
            assert grp_data["latency_health"]["sample_count"] == 4
            assert len(grp_data["available_sessions"]) == 3

            # Explicit private session filter reports that private session's deliveries
            priv_resp = await c.get(
                "/api/usage?window=7d&session=private:200202", headers=headers
            )
            assert priv_resp.status_code == 200
            priv_funnel = (await priv_resp.get_json())["funnel"]
            assert priv_funnel["director_evaluated"] == 0
            assert priv_funnel["speaker_generated"] == 2
            assert priv_funnel["delivered"] == 2

            # Missing traces.jsonl returns all-zero funnel skeleton
            trace_path.unlink()
            no_trace_resp = await c.get("/api/usage?window=today", headers=headers)
            assert no_trace_resp.status_code == 200
            nt_funnel = (await no_trace_resp.get_json())["funnel"]
            assert nt_funnel["director_evaluated"] == 0
            assert nt_funnel["reply_rate"] is None
            assert nt_funnel["critic_drop_rate"] is None
            assert nt_funnel["sticker_rate"] is None

    # Verify DB is still readable cleanly after all read-only connections closed
    conn = sqlite3.connect(db_path)
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0]
        assert cnt == 5
    finally:
        conn.close()


async def test_webui_api_usage_v3_live_model_call_store_db_path(
    tmp_path: Path,
) -> None:
    """Regression: live mode with ModelCallStore must populate latency & funnel."""
    db_path = tmp_path / "webui_v3_live.db"
    trace_path = tmp_path / "traces_live.jsonl"
    cfg_path = tmp_path / "config_live.json"
    save_config(
        AppConfig(
            db={"path": db_path},
            webui={"enabled": True, "auth_token": "tok-v3-live"},
            session={
                "prompts_dir": tmp_path / "prompts",
                "timezone": "Asia/Shanghai",
                "default_persona_id": "persona_default",
            },
            trace={"enabled": True, "path": trace_path},
        ),
        cfg_path,
    )

    tz = ZoneInfo("Asia/Shanghai")
    recent_ts = datetime.now(tz=tz).timestamp() - 30
    iso_recent = datetime.fromtimestamp(recent_ts, tz=tz).isoformat()

    async with Database(db_path) as db:
        p_store = PersonaStore(db, prompts_dir=tmp_path / "prompts")
        await p_store.init()
        await p_store.create_persona(
            persona_id="persona_default", system_prompt="default"
        )

        msg_store = MessageStore(db)
        await msg_store.init()
        sticker_reply_id = await msg_store.append_message(
            group_id="100202",
            user_id="900001",
            sender_name="Spectra",
            role="assistant",
            content="收到啦",
            created_at=recent_ts,
            media=[{"kind": "sticker", "description": "开心"}],
        )

        u_store = UsageStore(db)
        await u_store.init()
        await u_store.record(
            UsageRecord(
                kind="llm",
                scene="chat_reply",
                model="gpt-5",
                input_tokens=600,
                cached_tokens=300,
                output_tokens=120,
                latency_ms=420.0,
                timestamp=recent_ts,
                persona_id="persona_default",
                session_key="group:100202",
            )
        )

        mc_store = ModelCallStore(db_path)
        try:
            assert mc_store.db_path == str(db_path)
            for idx, (scene, model, status, lat, tid) in enumerate(
                [
                    ("director", "dir-live", "ok", 120.0, "tr_live_pass"),
                    ("chat_reply", "gpt-5", "ok", 450.0, "tr_live_pass"),
                    ("critic_gate", "dir-live", "ok", 180.0, "tr_live_pass"),
                    ("chat_reply", "gpt-5", "error", 980.0, "tr_live_drop"),
                    ("critic_gate", "dir-live", "ok", 210.0, "tr_live_drop"),
                ]
            ):
                mc_store.record(
                    ModelCallEvent(
                        scene=scene,
                        role_label=scene,
                        protocol="openai",
                        provider_host="example.test",
                        endpoint_path="/v1/chat/completions",
                        model=model,
                        status=status,
                        http_status=200 if status == "ok" else 500,
                        started_at=recent_ts + idx,
                        latency_ms=lat,
                        usage=TokenUsage(
                            input_tokens=100, cached_tokens=40, output_tokens=20
                        ),
                        request_payload={},
                        response_payload={},
                        reasoning_content="",
                        output_text="",
                        error_code="" if status == "ok" else "http_500",
                        error_body="",
                        trace_id=tid,
                        session_key="group:100202",
                    )
                )

            trace_lines = [
                {
                    "timestamp": iso_recent,
                    "session_key": "group:100202",
                    "group_id": "100202",
                    "source": "director",
                    "should_reply": True,
                    "reason": "director_reply",
                    "reply_chars": 12,
                    "reply_sent": True,
                    "trace_id": "tr_live_pass",
                    "reply_db_id": sticker_reply_id,
                },
                {
                    "timestamp": iso_recent,
                    "session_key": "group:100202",
                    "group_id": "100202",
                    "source": "director",
                    "should_reply": True,
                    "reason": "cancelled_critic",
                    "skip_reason": "cancelled_critic",
                    "reply_chars": 15,
                    "reply_sent": False,
                    "trace_id": "tr_live_drop",
                },
            ]
            trace_path.write_text(
                "\n".join(json.dumps(item, ensure_ascii=False) for item in trace_lines)
                + "\n",
                encoding="utf-8",
            )

            app = create_webui_app(
                WebUIConfig(auth_token="tok-v3-live"),
                config_path=cfg_path,
                bot_running=True,
                usage_store=u_store,
                persona_store=p_store,
                message_store=msg_store,
                model_call_store=mc_store,
            )
            headers = {"Authorization": "Bearer tok-v3-live"}
            async with app.test_app():
                c = app.test_client()
                resp = await c.get("/api/usage?window=7d", headers=headers)
                assert resp.status_code == 200
                data = await resp.get_json()

                lh = data["latency_health"]
                assert lh["sample_count"] == 5
                assert lh["overall"]["count"] == 5
                assert lh["overall"]["p50_ms"] is not None
                assert lh["overall"]["p95_ms"] is not None

                by_agent = {item["agent"]: item for item in lh["by_agent"]}
                assert "speaker" in by_agent
                assert "director" in by_agent
                assert by_agent["speaker"]["p50_ms"] is not None
                assert by_agent["speaker"]["p95_ms"] is not None
                assert by_agent["director"]["p50_ms"] is not None
                assert by_agent["director"]["p95_ms"] is not None

                by_model = {item["model"]: item for item in lh["by_model"]}
                assert "gpt-5" in by_model
                assert "dir-live" in by_model
                assert by_model["gpt-5"]["p50_ms"] is not None
                assert by_model["gpt-5"]["p95_ms"] is not None
                assert by_model["dir-live"]["p50_ms"] is not None
                assert by_model["dir-live"]["p95_ms"] is not None

                funnel = data["funnel"]
                assert funnel["critic_triggered"] == 2
                assert funnel["critic_passed"] == 1
                assert funnel["critic_dropped"] == 1
                assert funnel["delivered"] == 1
                assert funnel["sticker_delivered"] == 1
        finally:
            mc_store.close()


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_webui_js_usage_v3_runtime_in_node() -> None:
    js_path = Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    node_bin = shutil.which("node") or "node"
    chk = subprocess.run(
        [node_bin, "--check", str(js_path)], capture_output=True, text=True
    )
    assert chk.returncode == 0, chk.stderr

    harness = r"""
import fs from "node:fs";
import vm from "node:vm";

const src = fs.readFileSync(process.argv[1], "utf8");

function extractBlock(re) {
  const m = re.exec(src);
  if (!m) throw new Error(`Block not found: ${re}`);
  let idx = m.index;
  let braceStart = src.indexOf("{", idx);
  let depth = 0;
  for (let i = braceStart; i < src.length; i++) {
    if (src[i] === "{") depth++;
    else if (src[i] === "}") {
      depth--;
      if (depth === 0) {
        const tail = src[i + 1] === ";" ? i + 2 : i + 1;
        return src
          .slice(idx, tail)
          .replace(/^export\s+const\s+/, "var ")
          .replace(/^export\s+/, "");
      }
    }
  }
  throw new Error(`Unclosed block: ${re}`);
}

const v3Blocks = [
  extractBlock(/function getUsageSessionFilterValue\s*\(/),
  extractBlock(/function syncUsageSessionSelectOptions\s*\(/),
  extractBlock(/function syncUsageSubviewDom\s*\(/),
  extractBlock(/function formatUsageRatioPct\s*\(/),
  extractBlock(/function renderUsageFunnel\s*\(/),
  extractBlock(/function renderUsageSessionTable\s*\(/),
  extractBlock(/function renderUsageHeatmap\s*\(/),
  extractBlock(/function renderUsageLatencyPanel\s*\(/),
];

for (const blk of v3Blocks) {
  if (/\binnerHTML\b/.test(blk)) {
    throw new Error("Found forbidden innerHTML in Usage v3 JS block");
  }
}

const bundle = [
  extractBlock(/export const USAGE_SCENE_LABELS\s*=/),
  extractBlock(/const USAGE_KIND_META\s*=/),
  extractBlock(/export const USAGE_AGENT_META\s*=/),
  extractBlock(/export function formatUsageSceneLabel\s*\(/),
  extractBlock(/export function formatUsageAgentLabel\s*\(/),
  extractBlock(/export function classifyCacheHitTier\s*\(/),
  extractBlock(/export function formatFullNumber\s*\(/),
  extractBlock(/export function formatCompactNumber\s*\(/),
  extractBlock(/export function formatCacheHitRate\s*\(/),
  extractBlock(/export function formatLatencyMs\s*\(/),
  extractBlock(/function syncUsageFilterTabsDom\s*\(/),
  extractBlock(/function makeUsageKindBadge\s*\(/),
  extractBlock(/function applyCacheHitTierClass\s*\(/),
  extractBlock(/function buildUsageShareCell\s*\(/),
  extractBlock(/function getUsagePersonaFilterValue\s*\(/),
  extractBlock(/function getUsagePersonaScopeLabel\s*\(/),
  extractBlock(/function syncUsagePersonaSelectOptions\s*\(/),
  ...v3Blocks,
  extractBlock(/function renderUsageAgentDistribution\s*\(/),
  extractBlock(/function renderUsageTrendChart\s*\(/),
  extractBlock(/function renderUsagePersonaTable\s*\(/),
  extractBlock(/function renderUsageAgentTable\s*\(/),
  extractBlock(/function renderUsage\s*\(/),
  extractBlock(/async function loadUsage\s*\(/),
].join("\n\n");

class FakeClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }
  _syncFromStr(str) {
    this._set = new Set(String(str || "").split(/\s+/).filter(Boolean));
  }
  _syncToStr() {
    this._el._className = Array.from(this._set).join(" ");
  }
  add(...names) {
    for (const n of names) if (n) this._set.add(n);
    this._syncToStr();
  }
  remove(...names) {
    for (const n of names) this._set.delete(n);
    this._syncToStr();
  }
  toggle(name, force) {
    const active = force === undefined ? !this._set.has(name) : Boolean(force);
    if (active) this._set.add(name);
    else this._set.delete(name);
    this._syncToStr();
    return active;
  }
  contains(name) {
    return this._set.has(name);
  }
}

class FakeElement {
  constructor(tag) {
    this.tagName = String(tag || "div").toUpperCase();
    this._className = "";
    this.classList = new FakeClassList(this);
    this.attrs = {};
    this.style = {};
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this.value = "";
    this.disabled = false;
    this.title = "";
  }
  get className() {
    return this._className;
  }
  set className(val) {
    this._className = String(val || "");
    this.classList._syncFromStr(this._className);
  }
  get textContent() {
    if (this.children.length > 0 && !this._text) {
      return this.children.map((c) => c.textContent).join(" ");
    }
    return this._text;
  }
  set textContent(val) {
    this._text = String(val ?? "");
    if (this._text === "") this.children = [];
  }
  get options() {
    return this.children.filter((c) => c.tagName === "OPTION");
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
  }
  getAttribute(k) {
    return k in this.attrs ? this.attrs[k] : null;
  }
  appendChild(child) {
    if (child && child.tagName === "#FRAGMENT") {
      for (const c of child.children) this.appendChild(c);
      return child;
    }
    if (typeof child === "string") {
      this._text += child;
      return child;
    }
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  append(...items) {
    for (const it of items) this.appendChild(it);
  }
  querySelectorAll(sel) {
    const out = [];
    const attrMatch = /^\[([a-zA-Z0-9_-]+)\]$/.exec(sel);
    const clsMatch = /^\.([a-zA-Z0-9_-]+)$/.exec(sel);
    const walk = (node) => {
      for (const c of node.children) {
        if (attrMatch && c.getAttribute(attrMatch[1]) !== null) out.push(c);
        else if (clsMatch && c.classList.contains(clsMatch[1])) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
}

const document = {
  createElement: (tag) => new FakeElement(tag),
  createDocumentFragment: () => new FakeElement("#FRAGMENT"),
};

const els = {
  usageTimezonePill: new FakeElement("span"),
  btnUsageRefresh: new FakeElement("button"),
  usageWindowTabs: new FakeElement("div"),
  usageAgentTabs: new FakeElement("div"),
  usagePersonaSelect: new FakeElement("select"),
  usageSessionSelect: new FakeElement("select"),
  usageSubviewTabs: new FakeElement("div"),
  usageSubviewOverview: new FakeElement("div"),
  usageSubviewSessions: new FakeElement("div"),
  usageSubviewModels: new FakeElement("div"),
  usageAgentDistBar: new FakeElement("div"),
  usageAgentDistLegend: new FakeElement("div"),
  usageAgentDistHint: new FakeElement("span"),
  usageKpiGrid: new FakeElement("div"),
  usageChartMetricPill: new FakeElement("span"),
  usageChartModeTabs: new FakeElement("div"),
  usageChartLegend: new FakeElement("div"),
  usageTrendChart: new FakeElement("div"),
  usageFunnelBadges: new FakeElement("div"),
  usageFunnelBody: new FakeElement("div"),
  usageSessionCount: new FakeElement("span"),
  usageSessionTable: new FakeElement("div"),
  usageHeatmapPeak: new FakeElement("span"),
  usageHeatmapGrid: new FakeElement("div"),
  usagePersonaCount: new FakeElement("span"),
  usagePersonaTable: new FakeElement("div"),
  usageAgentCount: new FakeElement("span"),
  usageAgentTable: new FakeElement("div"),
  usageModelCount: new FakeElement("span"),
  usageModelTable: new FakeElement("div"),
  usageLatencyMeta: new FakeElement("span"),
  usageLatencySummary: new FakeElement("div"),
  usageLatencyBody: new FakeElement("div"),
};

for (const sv of ["overview", "sessions", "models"]) {
  const b = new FakeElement("button");
  b.setAttribute("data-usage-subview", sv);
  els.usageSubviewTabs.appendChild(b);
}

const fetchedUrls = [];
const heatmap24 = Array.from({ length: 24 }, (_, h) => ({
  hour: h,
  input_tokens: h === 21 ? 5000 : h === 10 ? 1500 : 0,
  cached_tokens: h === 21 ? 4000 : h === 10 ? 750 : 0,
  output_tokens: h === 21 ? 500 : h === 10 ? 200 : 0,
  total_tokens: h === 21 ? 5500 : h === 10 ? 1700 : 0,
  request_count: h === 21 ? 5 : h === 10 ? 2 : 0,
  cache_hit_rate: h === 21 ? 0.8 : h === 10 ? 0.5 : null,
}));

const sampleData = {
  window: "7d",
  kind: "all",
  agent: "all",
  persona: "all",
  session: "all",
  timezone: "Asia/Shanghai",
  totals: {
    request_count: 10,
    success_count: 9,
    error_count: 1,
    local_cache_hits: 0,
    input_tokens: 10000,
    cached_tokens: 8000,
    uncached_input_tokens: 2000,
    effective_input_tokens: 2800,
    cache_savings_ratio: 0.72,
    output_tokens: 1200,
    reasoning_tokens: 0,
    total_tokens: 11200,
    cache_hit_rate: 0.8,
    avg_latency_ms: 420.0,
  },
  agent_distribution: [
    { agent: "director", request_count: 6, total_tokens: 7200 },
    { agent: "speaker", request_count: 4, total_tokens: 4000 },
  ],
  by_persona: [],
  available_personas: [],
  by_agent: [],
  by_model: [],
  by_session: [
    {
      session_key: "group:100101",
      session_name: "测试群A",
      session_type: "group",
      bound_persona_id: "persona_alpha",
      bound_persona_name: "测试角色甲",
      request_count: 8,
      input_tokens: 8000,
      cached_tokens: 6400,
      uncached_input_tokens: 1600,
      effective_input_tokens: 2240,
      cache_savings_ratio: 0.72,
      output_tokens: 1000,
      total_tokens: 9000,
      cache_hit_rate: 0.8,
      scene_counts: { director: 4, speaker: 2, vision: 1, critic: 1, other: 0 },
      tokens_per_reply: 4500,
    },
    {
      session_key: "",
      session_name: "全局 / 系统任务",
      session_type: "global",
      bound_persona_id: "",
      bound_persona_name: "",
      request_count: 2,
      input_tokens: 2000,
      cached_tokens: 1600,
      uncached_input_tokens: 400,
      effective_input_tokens: 560,
      cache_savings_ratio: 0.72,
      output_tokens: 200,
      total_tokens: 2200,
      cache_hit_rate: 0.8,
      scene_counts: { director: 0, speaker: 0, vision: 0, critic: 0, other: 2 },
      tokens_per_reply: null,
    },
  ],
  available_sessions: [
    { session_key: "group:100101", session_name: "测试群A", session_type: "group" },
    { session_key: "", session_name: "全局 / 系统任务", session_type: "global" },
  ],
  hourly_heatmap: heatmap24,
  funnel: {
    director_evaluated: 10,
    director_replied: 4,
    speaker_generated: 3,
    speaker_no_reply: 1,
    critic_triggered: 3,
    critic_passed: 2,
    critic_dropped: 1,
    delivered: 2,
    sticker_delivered: 1,
    reply_rate: 0.4,
    critic_drop_rate: 0.3333,
    sticker_rate: 0.5,
  },
  latency_health: {
    sample_count: 10,
    earliest_ts: 1700000000,
    window_clipped: true,
    overall: {
      count: 10, error_count: 1, error_rate: 0.1,
      avg_ms: 420, p50_ms: 350, p95_ms: 1100,
    },
    by_agent: [
      {
        agent: "speaker", count: 4, error_count: 1, error_rate: 0.25,
        avg_ms: 600, p50_ms: 500, p95_ms: 1100,
      },
    ],
    by_model: [
      {
        model: "gpt-5", count: 4, error_count: 1, error_rate: 0.25,
        avg_ms: 600, p50_ms: 500, p95_ms: 1100,
      },
    ],
  },
  series: [],
};

const state = {
  usageWindow: "7d",
  usageKind: "all",
  usageAgent: "all",
  usagePersona: "all",
  usageSession: "all",
  usageSubview: "overview",
  usageChartMode: "tokens",
  usageExpandedAgents: new Set(),
  usageData: null,
  usageLoading: false,
  usageReqSeq: 0,
};

const ctx = {
  document,
  els,
  state,
  URLSearchParams,
  makeDiaryBadge: (text, cls) => {
    const s = new FakeElement("span");
    s.className = cls;
    s.textContent = text;
    return s;
  },
  apiFetch: async (url) => {
    fetchedUrls.push(url);
    return { ok: true, status: 200, data: sampleData };
  },
  openAuthModal: () => {},
  showToast: () => {},
};
vm.createContext(ctx);
vm.runInContext(bundle, ctx);

await ctx.loadUsage();
if (!fetchedUrls[0].includes("session=all")) {
  throw new Error(`Expected session=all in query: ${fetchedUrls[0]}`);
}
// KPI cache savings subtext
const kpiText = els.usageKpiGrid.textContent;
if (
  !kpiText.includes("未命中新输入") ||
  !kpiText.includes("等效计费输入") ||
  !kpiText.includes("72.0%")
) {
  throw new Error(`Missing cache savings text in KPIs: ${kpiText}`);
}
// Session select options (all + 2 sessions = 3)
if (els.usageSessionSelect.options.length !== 3) {
  const got = els.usageSessionSelect.options.length;
  throw new Error(`Expected 3 session options, got ${got}`);
}
// Funnel rows
if (els.usageFunnelBody.querySelectorAll(".usage-funnel-row").length !== 6) {
  throw new Error("Expected 6 funnel steps");
}
// Session table rows & click drilldown state toggle
const sessRows = els.usageSessionTable.querySelectorAll(".usage-session-row");
if (sessRows.length !== 2) {
  throw new Error(`Expected 2 session rows, got ${sessRows.length}`);
}
if (sessRows[0].getAttribute("data-usage-session-row") !== "group:100101") {
  throw new Error("Expected group:100101 data-usage-session-row");
}
// 24-hour heatmap cells + peak
const heatCells = els.usageHeatmapGrid.querySelectorAll(".usage-heatmap-cell");
if (heatCells.length !== 24) {
  throw new Error(`Expected 24 heatmap cells, got ${heatCells.length}`);
}
if (!els.usageHeatmapPeak.textContent.includes("21:00")) {
  throw new Error(`Expected peak 21:00, got ${els.usageHeatmapPeak.textContent}`);
}
// Latency health panel
if (els.usageLatencyBody.querySelectorAll(".usage-latency-subcard").length !== 2) {
  throw new Error("Expected 2 latency subcards (by_agent & by_model)");
}
if (!els.usageLatencyMeta.textContent.includes("已截断")) {
  throw new Error("Expected clipped notice in latency meta");
}
// Subview client-side switching (no extra fetch!)
const fetchCountBefore = fetchedUrls.length;
state.usageSubview = "sessions";
ctx.syncUsageSubviewDom();
if (
  !els.usageSubviewOverview.classList.contains("hidden") ||
  els.usageSubviewSessions.classList.contains("hidden")
) {
  throw new Error("Subview switch to sessions failed");
}
state.usageSubview = "models";
ctx.syncUsageSubviewDom();
if (
  !els.usageSubviewSessions.classList.contains("hidden") ||
  els.usageSubviewModels.classList.contains("hidden")
) {
  throw new Error("Subview switch to models failed");
}
if (fetchedUrls.length !== fetchCountBefore) {
  throw new Error("Subview switching must not trigger extra API fetches");
}
// Session drilldown + toggle back
state.usageSession = "group:100101";
await ctx.loadUsage();
if (!fetchedUrls[fetchedUrls.length - 1].includes("session=group%3A100101")) {
  throw new Error("Expected encoded session=group:100101 in query");
}
const selectedRows = els.usageSessionTable.querySelectorAll(".is-selected");
if (selectedRows.length !== 1) {
  throw new Error(`Expected 1 selected session row, got ${selectedRows.length}`);
}

console.log("OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", harness, str(js_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Node test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    )
    assert "OK" in proc.stdout
