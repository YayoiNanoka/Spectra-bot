"""Tests for PR #92: WebUI Replay Lab, ReplayRunRegistry, and read-only chatroom."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest

from spectra.config import AppConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.diary import DiaryStore
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.model_calls import ModelCallStore
from spectra.model_transport import ModelCallEvent, TokenUsage
from spectra.sessions import SessionStore
from spectra.stickers import StickerStore
from spectra.topics import TopicStore
from spectra.trace import TraceEntry, TracePayloadStore
from spectra.webui import ReplayRunRegistry, WebUIServer, create_webui_app

# Minimal valid 1x1 PNG
_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _StrictGuardAdapter:
    """Mock live NapCat adapter that fails if touched in replay mode."""

    self_id = "999000"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def get_group_name(self, group_id: str) -> str:
        self.calls.append(f"get_group_name:{group_id}")
        return f"LIVE_GROUP_{group_id}"

    async def get_user_nickname(self, user_id: str) -> str:
        self.calls.append(f"get_user_nickname:{user_id}")
        return f"LIVE_USER_{user_id}"

    def is_group_muted(self, group_id: str) -> bool:
        self.calls.append(f"is_group_muted:{group_id}")
        return True


async def _init_full_db(
    db_path: Path,
    cfg: AppConfig,
    *,
    group_id: str,
    user_id: str,
    msg_text: str,
    reply_text: str,
    trace_id: str,
    model_name: str,
    group_summary: str,
    user_brief: str,
    is_bot: bool,
    diary_date: str,
    diary_text: str,
    sticker_path: Path | None = None,
) -> tuple[int, int]:
    """Populate a Spectra SQLite DB with messages, traces, calls, profiles, diaries."""
    db = Database(db_path)
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, cfg.session)
        await sess_store.init()
        topic_store = TopicStore(db)
        await topic_store.init()
        tp_store = TracePayloadStore(db)
        await tp_store.init()
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()
        diary_store = DiaryStore(db, cfg)
        await diary_store.init()
        sticker_store = StickerStore(db, cfg.stickers)
        await sticker_store.init()

        u_id = await msg_store.append_message(
            group_id=group_id,
            user_id=user_id,
            sender_name="Alice",
            role="user",
            content=msg_text,
            created_at=1700000100,
        )
        a_id = await msg_store.append_message(
            group_id=group_id,
            user_id="bot",
            sender_name="Spectra",
            role="assistant",
            content=reply_text,
            created_at=1700000105,
        )

        sk = f"group:{group_id}"
        await tp_store.save_payload(
            TraceEntry(
                timestamp="2026-01-01T00:00:00Z",
                session_key=sk,
                group_id=group_id,
                user_id=user_id,
                batch_size=1,
                batch_db_ids=[u_id],
                batch_mentioned=False,
                should_reply=True,
                shadow=False,
                reason="jev_reply",
                effort="low",
                decision_latency_ms=10.0,
                reply_sent=True,
                reply_db_id=a_id,
                trace_id=trace_id,
            ),
            {
                "delivery": {"reply_text": reply_text},
                "director": {"target_is_bot": is_bot},
            },
        )

        await mem_store.upsert_group_profile_summary(
            group_id, group_summary, last_source_msg_id=a_id
        )
        await mem_store.upsert_user_brief_profile(user_id, user_brief)
        await mem_store.set_user_bot_status(
            user_id,
            is_bot=is_bot,
            reason="replay-detector" if is_bot else "",
            locked=False,
        )
        await diary_store.upsert_daily_diary(
            diary_date=diary_date,
            title=f"Diary {diary_date}",
            mood="calm",
            tier="normal",
            public_diary=diary_text,
            private_diary=diary_text,
            owner_brief="brief",
            session_count=1,
            now_ts=1700000200,
        )

        sticker_id = 0
        if sticker_path is not None:
            rec, _ = await sticker_store.add_sticker_bytes(
                _PNG_1X1,
                description="happy cat",
                emotion_tags=["happy"],
            )
            sticker_id = rec.id
    finally:
        await db.close()

    mc = ModelCallStore(db_path)
    try:
        call_id = mc.record(
            ModelCallEvent(
                trace_id=trace_id,
                session_key=f"group:{group_id}",
                scene="speaker",
                role_label="speaker",
                protocol="openai_chat",
                provider_host="mock.local",
                endpoint_path="/v1/chat/completions",
                model=model_name,
                status="ok",
                http_status=200,
                started_at=1700000102.0,
                latency_ms=120.0,
                usage=TokenUsage(input_tokens=100, output_tokens=20),
                request_payload={"messages": [{"role": "user", "content": msg_text}]},
                response_payload={"choices": []},
                reasoning_content="",
                output_text=reply_text,
                error_code="",
                error_body="",
            )
        )
        mc.flush()
    finally:
        mc.close()

    return int(call_id or 0), sticker_id


def _create_dataset_bundle(
    eval_dir: Path,
    *,
    dataset_id: str,
    group_id: str,
    group_name: str,
) -> tuple[str, Path]:
    ds_dir = eval_dir / "datasets" / dataset_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    ds_db = ds_dir / "dataset.db"
    conn = sqlite3.connect(ds_db)
    try:
        conn.execute(
            "CREATE TABLE dataset_groups ("
            "group_id TEXT PRIMARY KEY, group_name TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO dataset_groups (group_id, group_name) VALUES (?, ?)",
            (group_id, group_name),
        )
        conn.commit()
    finally:
        conn.close()

    media_sha = hashlib.sha256(_PNG_1X1).hexdigest()
    media_dir = ds_dir / "media_cache"
    media_dir.mkdir(parents=True, exist_ok=True)
    (media_dir / f"{media_sha}.png").write_bytes(_PNG_1X1)

    manifest = {
        "dataset_id": dataset_id,
        "created_at": 1700000000,
        "start_ts": 1700000000,
        "end_ts": 1700086400,
        "event_count": 42,
        "groups": [{"group_id": group_id, "group_name": group_name}],
    }
    (ds_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return media_sha, ds_dir


def _write_run_meta(
    eval_dir: Path,
    *,
    run_id: str,
    dataset_id: str,
    status: str = "completed",
    started_at: int = 1700001000,
    groups: list[dict[str, str]] | None = None,
    total_replies: int = 5,
) -> Path:
    run_dir = eval_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "status": status,
        "mode": "cold",
        "started_at": started_at,
        "finished_at": started_at + 30 if status != "running" else None,
        "slice_start_ts": 1700000000,
        "slice_end_ts": 1700086400,
        "groups": groups if groups is not None else [],
        "processed_events": 42,
        "total_events": 42,
        "git_commit": "09f7642",
        "persona_sha": "abc1234",
        "kpis": {
            "total_user_messages": 42,
            "total_batches": 12,
            "total_replies": total_replies,
            "reply_rate_pct": 11.9,
            "reply_len_median": 9.0,
            "reply_le_10_pct": 60.0,
            "sticker_nudge_count": 3,
            "sticker_query_count": 2,
            "sticker_sent_count": 1,
            "sticker_rate_pct": 20.0,
            "detected_external_bots": [{"user_id": "2001", "reason": "bot"}],
            "replies_to_external_bot": 0,
            "reply_to_bot_rate_pct": 0.0,
            "skip_reasons": {"director_skip": 7},
            "model_calls_total": 10,
            "total_input_tokens": 1000,
            "total_output_tokens": 200,
            "error_count": 0,
        },
    }
    (run_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return run_dir


@pytest.mark.asyncio
async def test_eval_management_and_auth_and_delete(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.stickers.storage_dir = tmp_path / "stickers"
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)

    eval_dir = tmp_path / "eval"
    _create_dataset_bundle(
        eval_dir, dataset_id="ds_one", group_id="1001", group_name="Dataset Group"
    )

    run_done_dir = _write_run_meta(
        eval_dir,
        run_id="run_done",
        dataset_id="ds_one",
        status="completed",
        started_at=1700002000,
        groups=[{"group_id": "1001", "group_name": "Meta Group"}],
    )
    await _init_full_db(
        run_done_dir / "replay.db",
        cfg,
        group_id="1001",
        user_id="2001",
        msg_text="replay hello",
        reply_text="replay hi",
        trace_id="tr_done",
        model_name="replay-model",
        group_summary="replay group summary",
        user_brief="replay user brief",
        is_bot=True,
        diary_date="2026-01-01",
        diary_text="replay diary",
    )

    run_live_dir = _write_run_meta(
        eval_dir,
        run_id="run_active",
        dataset_id="ds_one",
        status="running",
        started_at=1700003000,
    )
    await _init_full_db(
        run_live_dir / "replay.db",
        cfg,
        group_id="1001",
        user_id="2001",
        msg_text="running msg",
        reply_text="running reply",
        trace_id="tr_active",
        model_name="running-model",
        group_summary="running summary",
        user_brief="running brief",
        is_bot=False,
        diary_date="2026-01-02",
        diary_text="running diary",
    )

    app = create_webui_app(
        WebUIConfig(auth_token="secret-token"),
        config_path=cfg_path,
        eval_dir=eval_dir,
    )
    headers = {"Authorization": "Bearer secret-token"}

    async with app.test_app():
        client = app.test_client()

        # 401 without auth
        assert (await client.get("/api/eval/datasets")).status_code == 401
        assert (await client.get("/api/eval/runs")).status_code == 401
        assert (await client.get("/api/eval/runs/run_done")).status_code == 401
        assert (await client.delete("/api/eval/runs/run_done")).status_code == 401

        # List datasets
        r_ds = await client.get("/api/eval/datasets", headers=headers)
        assert r_ds.status_code == 200
        ds_data = await r_ds.get_json()
        assert ds_data["total"] == 1
        assert ds_data["datasets"][0]["dataset_id"] == "ds_one"

        # List runs (reverse chronological by started_at)
        r_runs = await client.get("/api/eval/runs", headers=headers)
        assert r_runs.status_code == 200
        runs_data = await r_runs.get_json()
        assert [r["run_id"] for r in runs_data["runs"]] == ["run_active", "run_done"]

        # Get single run detail + 400 traversal + 404 missing
        r_one = await client.get("/api/eval/runs/run_done", headers=headers)
        assert r_one.status_code == 200
        one_data = await r_one.get_json()
        assert one_data["run_id"] == "run_done"
        assert one_data["kpis"]["total_replies"] == 5

        assert (
            await client.get("/api/eval/runs/bad!id", headers=headers)
        ).status_code == 400
        assert (
            await client.get("/api/eval/runs/no_such_run", headers=headers)
        ).status_code == 404

        # Open run_done into LRU first, then DELETE must evict and remove cleanly
        assert (
            await client.get("/api/chats?run_id=run_done", headers=headers)
        ).status_code == 200
        assert "run_done" in app.config["replay_registry"].open_run_ids

        # Cannot delete running run -> 409
        r_del_running = await client.delete(
            "/api/eval/runs/run_active", headers=headers
        )
        assert r_del_running.status_code == 409
        assert run_live_dir.exists()

        # Delete completed run -> 200 + evicted + directory removed
        r_del_done = await client.delete("/api/eval/runs/run_done", headers=headers)
        assert r_del_done.status_code == 200
        assert "run_done" not in app.config["replay_registry"].open_run_ids
        assert not run_done_dir.exists()
        assert (
            await client.get("/api/eval/runs/run_done", headers=headers)
        ).status_code == 404


@pytest.mark.asyncio
async def test_replay_read_only_isolation_and_write_403(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.stickers.storage_dir = tmp_path / "stickers"
    cfg.napcat.dry_run = True
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)

    # Empty live media cache dir
    live_media_dir = tmp_path / "media_cache"
    live_media_dir.mkdir(parents=True, exist_ok=True)

    # Populate LIVE database with distinct content
    live_call_id, _ = await _init_full_db(
        cfg.db.path,
        cfg,
        group_id="1001",
        user_id="2001",
        msg_text="LIVE_ONLY_MESSAGE",
        reply_text="LIVE_ONLY_REPLY",
        trace_id="tr_live_only",
        model_name="live-model",
        group_summary="LIVE_GROUP_SUMMARY",
        user_brief="LIVE_USER_BRIEF",
        is_bot=False,
        diary_date="2026-01-01",
        diary_text="LIVE_DIARY_TEXT",
    )

    # Write a live traces.jsonl entry matching session group:1001 & reply_db_id=2
    # to prove replay mode strictly skips live traces.jsonl!
    cfg.trace.path.write_text(
        json.dumps(
            {
                "trace_id": "tr_live_jsonl_leak",
                "session_key": "group:1001",
                "reply_db_id": 2,
                "batch_db_ids": [1],
                "reply_sent": True,
                "reason": "live_jsonl_reason",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Create dataset with fallback group name + media_cache PNG
    eval_dir = tmp_path / "eval"
    media_sha, _ = _create_dataset_bundle(
        eval_dir,
        dataset_id="ds_iso",
        group_id="1001",
        group_name="Dataset Fallback Group",
    )

    # Create replay run (groups empty in meta.json to test dataset_groups fallback!)
    run_dir = _write_run_meta(
        eval_dir,
        run_id="run_iso",
        dataset_id="ds_iso",
        status="completed",
        groups=[],
    )
    replay_sticker_path = cfg.stickers.storage_dir / "replay_cat.png"
    replay_call_id, replay_sticker_id = await _init_full_db(
        run_dir / "replay.db",
        cfg,
        group_id="1001",
        user_id="2001",
        msg_text="REPLAY_ONLY_MESSAGE",
        reply_text="REPLAY_ONLY_REPLY",
        trace_id="tr_replay_only",
        model_name="replay-model",
        group_summary="REPLAY_GROUP_SUMMARY",
        user_brief="REPLAY_USER_BRIEF",
        is_bot=True,
        diary_date="2026-01-01",
        diary_text="REPLAY_DIARY_TEXT",
        sticker_path=replay_sticker_path,
    )

    guard_adapter = _StrictGuardAdapter()
    app = create_webui_app(
        WebUIConfig(),
        config_path=cfg_path,
        adapter=guard_adapter,  # type: ignore[arg-type]
        media_cache_dir=live_media_dir,
        eval_dir=eval_dir,
    )

    async with app.test_app():
        client = app.test_client()

        # 1. /api/chats?run_id=run_iso -> isolated, no adapter calls, dry_run=False
        r_chats = await client.get("/api/chats?run_id=run_iso")
        assert r_chats.status_code == 200
        chats_data = await r_chats.get_json()
        assert chats_data["read_only"] is True
        assert len(chats_data["sessions"]) == 1
        sess = chats_data["sessions"][0]
        assert sess["display_name"] == "Dataset Fallback Group"
        assert sess["is_dry_run"] is False
        assert sess["is_muted"] is False
        assert guard_adapter.calls == []

        # 2. /api/chats/<sk>/messages?run_id=run_iso -> skip live msgs & traces.jsonl
        r_msgs = await client.get("/api/chats/group:1001/messages?run_id=run_iso")
        assert r_msgs.status_code == 200
        msgs_data = await r_msgs.get_json()
        contents = [m["content"] for m in msgs_data["messages"]]
        assert "REPLAY_ONLY_MESSAGE" in contents
        assert "REPLAY_ONLY_REPLY" in contents
        assert "LIVE_ONLY_MESSAGE" not in contents
        assert "LIVE_ONLY_REPLY" not in contents
        trace_ids = [t["trace_id"] for t in msgs_data["traces"]]
        assert trace_ids == ["tr_replay_only"]
        assert "tr_live_jsonl_leak" not in trace_ids
        assert msgs_data["bot_self_id"] is None
        assert msgs_data["messages"][0]["sender_is_bot"] is True

        # 3. /api/traces/<id>?run_id=run_iso
        r_tr = await client.get("/api/traces/tr_replay_only?run_id=run_iso")
        assert r_tr.status_code == 200
        tr_data = await r_tr.get_json()
        assert tr_data["model_calls"][0]["model"] == "replay-model"
        assert (
            await client.get("/api/traces/tr_live_only?run_id=run_iso")
        ).status_code == 404

        # 4. /api/model-calls & detail
        r_mc = await client.get("/api/model-calls?run_id=run_iso")
        assert r_mc.status_code == 200
        mc_data = await r_mc.get_json()
        assert [c["model"] for c in mc_data["calls"]] == ["replay-model"]
        r_mc_det = await client.get(f"/api/model-calls/{replay_call_id}?run_id=run_iso")
        assert r_mc_det.status_code == 200
        assert (await r_mc_det.get_json())["model"] == "replay-model"
        assert live_call_id > 0

        # 5. /api/profiles/group & /api/profiles/user -> read_only=True & replay data
        r_gp = await client.get("/api/profiles/group/1001?run_id=run_iso")
        assert r_gp.status_code == 200
        gp_data = await r_gp.get_json()
        assert gp_data["read_only"] is True
        assert gp_data["profile"]["summary"] == "REPLAY_GROUP_SUMMARY"

        r_up = await client.get("/api/profiles/user/2001?run_id=run_iso")
        assert r_up.status_code == 200
        up_data = await r_up.get_json()
        assert up_data["read_only"] is True
        assert up_data["brief_profile"] == "REPLAY_USER_BRIEF"
        assert up_data["is_bot"] is True

        # 6. /api/memories & /api/diaries
        r_mem = await client.get("/api/memories?run_id=run_iso")
        assert r_mem.status_code == 200
        assert (await r_mem.get_json())["read_only"] is True

        r_diaries = await client.get("/api/diaries?run_id=run_iso")
        assert r_diaries.status_code == 200
        diaries_data = await r_diaries.get_json()
        assert diaries_data["read_only"] is True
        assert diaries_data["can_generate"] is False

        r_diary = await client.get("/api/diaries/2026-01-01?run_id=run_iso")
        assert r_diary.status_code == 200
        assert (await r_diary.get_json())["diary"][
            "public_diary"
        ] == "REPLAY_DIARY_TEXT"

        # 7. /api/media/<sha>?run_id=run_iso -> empty live cache, 200 from dataset
        assert (await client.get(f"/api/media/{media_sha}")).status_code == 404
        r_media = await client.get(f"/api/media/{media_sha}?run_id=run_iso")
        assert r_media.status_code == 200
        assert await r_media.get_data() == _PNG_1X1
        assert (
            r_media.headers.get("Content-Security-Policy")
            == "default-src 'none'; sandbox"
        )
        assert r_media.headers.get("X-Content-Type-Options") == "nosniff"

        # 8. /api/stickers/<id>/image?run_id=run_iso
        r_stk = await client.get(
            f"/api/stickers/{replay_sticker_id}/image?run_id=run_iso"
        )
        assert r_stk.status_code == 200
        assert await r_stk.get_data() == _PNG_1X1

        # 9. Invalid/missing run_id on read endpoints
        assert (await client.get("/api/chats?run_id=../evil")).status_code == 400
        assert (await client.get("/api/chats?run_id=missing_run")).status_code == 404

        # 10. Hard 403 on write endpoints with run_id in query OR JSON body
        assert (
            await client.post(
                "/api/profiles/user/2001/bot-status?run_id=run_iso",
                json={"is_bot": False},
            )
        ).status_code == 403
        assert (
            await client.post(
                "/api/profiles/user/2001/bot-status",
                json={"run_id": "run_iso", "is_bot": False},
            )
        ).status_code == 403
        assert (
            await client.put(
                "/api/memories/users/2001/affinity?run_id=run_iso",
                json={"affinity_score": 80, "affinity_locked": True},
            )
        ).status_code == 403
        assert (
            await client.put(
                "/api/memories/users/2001/affinity",
                json={
                    "run_id": "run_iso",
                    "affinity_score": 80,
                    "affinity_locked": True,
                },
            )
        ).status_code == 403
        assert (
            await client.post(
                "/api/napcat/dry-run?run_id=run_iso",
                json={"dry_run": False},
            )
        ).status_code == 403
        assert (
            await client.post(
                "/api/napcat/dry-run",
                json={"run_id": "run_iso", "dry_run": False},
            )
        ).status_code == 403


@pytest.mark.asyncio
async def test_lru_max_open_eviction_and_immutable_vs_running_uri(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)
    eval_dir = tmp_path / "eval"
    _create_dataset_bundle(
        eval_dir, dataset_id="ds_lru", group_id="1001", group_name="LRU Group"
    )

    statuses = ["completed", "failed", "cancelled", "running", "completed", "completed"]
    for idx, st in enumerate(statuses, start=1):
        rid = f"run_{idx}"
        rdir = _write_run_meta(
            eval_dir,
            run_id=rid,
            dataset_id="ds_lru",
            status=st,
            started_at=1700000000 + idx,
        )
        await _init_full_db(
            rdir / "replay.db",
            cfg,
            group_id="1001",
            user_id="2001",
            msg_text=f"msg {idx}",
            reply_text=f"reply {idx}",
            trace_id=f"tr_{idx}",
            model_name=f"model_{idx}",
            group_summary=f"gsum {idx}",
            user_brief=f"ubrief {idx}",
            is_bot=False,
            diary_date="2026-01-01",
            diary_text=f"diary {idx}",
        )

    registry = ReplayRunRegistry(max_open=4)
    handles = []
    for idx in range(1, 7):
        h = await registry.get(f"run_{idx}", eval_dir=eval_dir, app_config=cfg)
        handles.append(h)

    # LRU keeps only latest 4 open; run_1 and run_2 must be evicted and closed
    assert registry.open_run_ids == ["run_3", "run_4", "run_5", "run_6"]
    assert handles[0].db._conn is None
    assert handles[1].db._conn is None
    assert handles[2].db._conn is not None

    # Sealed (completed/failed/cancelled) -> immutable=1; running -> mode=ro only
    for h, st in zip(handles, statuses, strict=True):
        assert h.db.sqlite_uri is not None
        assert h.model_call_store.sqlite_uri is not None
        if st in {"completed", "failed", "cancelled"}:
            assert h.immutable is True
            assert "mode=ro&immutable=1" in h.db.sqlite_uri
            assert "mode=ro&immutable=1" in h.model_call_store.sqlite_uri
        else:
            assert h.immutable is False
            assert h.db.sqlite_uri.endswith("?mode=ro")
            assert h.model_call_store.sqlite_uri.endswith("?mode=ro")

    await registry.close_all()
    assert registry.open_run_ids == []
    for h in handles:
        assert h.db._conn is None

    # Also verify WebUIServer.stop() closes its replay registry handles cleanly
    server = WebUIServer(
        WebUIConfig(),
        config_path=cfg_path,
        host="127.0.0.1",
        port=0,
        eval_dir=eval_dir,
    )
    await server.replay_registry.get("run_1", eval_dir=eval_dir, app_config=cfg)
    assert server.replay_registry.open_run_ids == ["run_1"]
    await server.stop()
    assert server.replay_registry.open_run_ids == []


def test_static_frontend_replay_lab_contract() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    html_text = (repo_root / "spectra" / "static" / "webui.html").read_text(
        encoding="utf-8"
    )
    js_path = repo_root / "spectra" / "static" / "webui.js"
    js_text = js_path.read_text(encoding="utf-8")

    assert 'data-page="eval-replay"' in html_text
    assert 'id="chat-replay-banner"' in html_text
    assert 'id="btn-chat-replay-exit"' in html_text
    assert 'id="page-eval-replay"' in html_text
    assert "chatReplayRunId" in js_text
    assert "enterChatReplayMode" in js_text
    assert "exitChatReplayMode" in js_text

    res = subprocess.run(
        ["node", "--check", str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.asyncio
async def test_registry_concurrent_eviction_refcount_and_fingerprint_rotation(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    eval_dir = tmp_path / "eval"
    _create_dataset_bundle(
        eval_dir, dataset_id="ds_conc", group_id="1001", group_name="Conc Group"
    )

    for idx in range(1, 7):
        rid = f"run_{idx}"
        rdir = _write_run_meta(
            eval_dir,
            run_id=rid,
            dataset_id="ds_conc",
            status="running" if idx == 1 else "completed",
            started_at=1700000000 + idx,
        )
        await _init_full_db(
            rdir / "replay.db",
            cfg,
            group_id="1001",
            user_id="2001",
            msg_text=f"msg_{idx}",
            reply_text=f"reply_{idx}",
            trace_id=f"tr_{idx}",
            model_name=f"model_{idx}",
            group_summary=f"gsum_{idx}",
            user_brief=f"ubrief_{idx}",
            is_bot=False,
            diary_date="2026-01-01",
            diary_text=f"diary_{idx}",
        )

    registry = ReplayRunRegistry(max_open=4)

    # 1. Hold run_1 in-flight while run_2..run_6 force LRU eviction + evict() wait
    evict_task: asyncio.Task[None] | None = None
    async with registry.acquire("run_1", eval_dir=eval_dir, app_config=cfg) as h1:
        assert h1.immutable is False
        # P2-3: read-only ModelCallStore write methods no-op immediately
        assert (
            h1.model_call_store.record(
                ModelCallEvent(
                    scene="speaker",
                    role_label="speaker",
                    protocol="openai_chat",
                    provider_host="mock.local",
                    endpoint_path="/v1/chat/completions",
                    model="noop",
                    status="ok",
                    http_status=200,
                    started_at=1700000000.0,
                    latency_ms=1.0,
                    usage=TokenUsage(),
                    request_payload=None,
                    response_payload=None,
                    reasoning_content="",
                    output_text="",
                    error_code="",
                    error_body="",
                )
            )
            is None
        )
        assert h1.model_call_store.attach_trace_id([1], "tr_1") == 0

        for idx in range(2, 7):
            async with registry.acquire(
                f"run_{idx}", eval_dir=eval_dir, app_config=cfg
            ) as hx:
                assert hx.db._conn is not None

        # run_1 was evicted from _handles, yet remains open because h1 is in-flight!
        assert "run_1" not in registry.open_run_ids
        assert h1.db._conn is not None
        sessions = await h1.message_store.list_chat_sessions(
            chat_type="all", q="", limit=10
        )
        assert len(sessions) == 1

        # Concurrent evict("run_1") must wait until h1 releases
        evict_task = asyncio.create_task(registry.evict("run_1"))
        await asyncio.sleep(0.02)
        assert not evict_task.done()

    assert evict_task is not None
    await asyncio.wait_for(evict_task, timeout=2.0)
    assert h1.db._conn is None

    # 2. P2-1: status transition (running -> completed) + --overwrite inode change
    _write_run_meta(
        eval_dir,
        run_id="run_1",
        dataset_id="ds_conc",
        status="completed",
        started_at=1700000001,
    )
    async with registry.acquire("run_1", eval_dir=eval_dir, app_config=cfg) as h1_done:
        assert h1_done.immutable is True
        assert h1_done.db.sqlite_uri is not None
        assert "mode=ro&immutable=1" in h1_done.db.sqlite_uri

    # Simulate CLI --overwrite replacing replay.db with a brand new inode
    run1_db = eval_dir / "runs" / "run_1" / "replay.db"
    fresh_db = tmp_path / "fresh_replay.db"
    await _init_full_db(
        fresh_db,
        cfg,
        group_id="1001",
        user_id="2001",
        msg_text="OVERWRITTEN_MSG",
        reply_text="OVERWRITTEN_REPLY",
        trace_id="tr_overwritten",
        model_name="overwritten-model",
        group_summary="overwritten summary",
        user_brief="overwritten brief",
        is_bot=False,
        diary_date="2026-01-01",
        diary_text="overwritten diary",
    )
    fresh_db.replace(run1_db)

    async with registry.acquire("run_1", eval_dir=eval_dir, app_config=cfg) as h1_new:
        assert h1_new is not h1_done
        assert h1_done.db._conn is None
        page = await h1_new.message_store.get_chat_messages_page(
            group_id="1001", user_id=None, before_id=None, limit=10, q=""
        )
        assert any(m["content"] == "OVERWRITTEN_MSG" for m in page["messages"])

    await registry.close_all()
    assert registry.open_run_ids == []
    assert h1_new.db._conn is None
