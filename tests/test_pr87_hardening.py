"""Regression tests for PR #87: PR #84-#86 review hardening (2 P1 + 6 P2)."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from spectra.config import (
    AccessConfig,
    AppConfig,
    MemoryConfig,
    WebUIConfig,
    save_config,
)
from spectra.db import Database
from spectra.llm import LLMResponse
from spectra.memory import MemoryStore
from spectra.messages import _RECALL_TOMBSTONE_MAX_SIZE, MessageStore
from spectra.napcat import InboundMessage, NapCatAdapter
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.sessions import (
    _find_top_level_media_tag_spans,
    format_content_with_duplicate_image_tags,
)
from spectra.webui import create_webui_app

# ---------------------------------------------------------------------------
# P1-1: Recall tombstone prevents pre-save recall race
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_1_recall_tombstone_intercepts_subsequent_append(
    tmp_path: Path,
) -> None:
    async with Database(tmp_path / "p1_1.db") as db:
        store = MessageStore(db)
        await store.init()

        # Recall arrives before the message is saved to DB
        early = await store.mark_message_recalled("pm-100", group_id="g1")
        assert early is None

        # Cross-group message with same platform_message_id must NOT be affected
        other_rec = await store.append_message_record(
            group_id="g2",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="normal message in g2",
            platform_message_id="pm-100",
            media=[{"type": "image", "sha256": "abc"}],
        )
        assert other_rec.recalled is False
        assert other_rec.content == "normal message in g2"
        assert len(other_rec.media) == 1

        # Target group message arrives after recall -> stored directly as recalled
        recalled_rec = await store.append_message_record(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="secret recalled text",
            platform_message_id="pm-100",
            media=[{"type": "image", "sha256": "secret-hash"}],
        )
        assert recalled_rec.recalled is True
        assert recalled_rec.content == "[已撤回]"
        assert recalled_rec.media == []

        persisted = await store.get_message(recalled_rec.id)
        assert persisted is not None
        assert persisted.recalled is True
        assert persisted.content == "[已撤回]"
        assert persisted.media == []

        # Tombstone was consumed; a subsequent insert with same ID is not intercepted
        next_rec = await store.append_message_record(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="subsequent message",
            platform_message_id="pm-100",
        )
        assert next_rec.recalled is False
        assert next_rec.content == "subsequent message"


@pytest.mark.asyncio
async def test_p1_1_recall_tombstone_ttl_and_capacity_bounds(
    tmp_path: Path,
) -> None:
    async with Database(tmp_path / "p1_1_bounds.db") as db:
        store = MessageStore(db)
        await store.init()

        # Expired tombstone does not intercept
        store._recall_tombstones[("g1", "expired-1")] = time.monotonic() - 1.0
        rec = await store.append_message_record(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="not expired-recalled",
            platform_message_id="expired-1",
        )
        assert rec.recalled is False
        assert ("g1", "expired-1") not in store._recall_tombstones

        # Capacity bound evicts oldest tombstones
        for i in range(_RECALL_TOMBSTONE_MAX_SIZE + 50):
            store._record_recall_tombstone(f"pid-{i}", group_id="g1")
        assert len(store._recall_tombstones) == _RECALL_TOMBSTONE_MAX_SIZE
        assert ("g1", "pid-0") not in store._recall_tombstones
        assert (
            "g1",
            f"pid-{_RECALL_TOMBSTONE_MAX_SIZE + 49}",
        ) in store._recall_tombstones


@pytest.mark.asyncio
async def test_p1_1_napcat_handle_event_skips_deferred_vision_on_tombstone(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "p1_1_napcat.db"
    cfg.access.group_mode = "whitelist"
    cfg.access.group_whitelist = ["10001"]
    cfg.napcat.bot_name = "Spectra"
    cfg.vision.enabled = True
    cfg.vision.api_key = "test-key"

    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()

        dispatched: list[InboundMessage] = []

        async def _on_message(msg: InboundMessage) -> None:
            dispatched.append(msg)

        adapter = NapCatAdapter(cfg, msg_store, on_message=_on_message)

        spawned_deferred: list[dict[str, Any]] = []

        def _fake_spawn_deferred(**kwargs: Any) -> None:
            spawned_deferred.append(kwargs)

        adapter._spawn_deferred_vision_task = _fake_spawn_deferred  # type: ignore[method-assign]

        # Simulate a slow preprocessing step during which group_recall arrives
        recall_ready = asyncio.Event()
        proceed_save = asyncio.Event()

        async def _slow_resolve_member_name(
            group_id: str,
            user_id: str,
            routing: Any = None,
        ) -> str:
            recall_ready.set()
            await proceed_save.wait()
            return "TargetUser"

        adapter._resolve_member_name = _slow_resolve_member_name  # type: ignore[method-assign]

        event: dict[str, Any] = {
            "post_type": "message",
            "message_type": "group",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 20001,
            "message_id": 778899,
            "time": 1700000100,
            "sender": {"user_id": 20001, "nickname": "Alice"},
            "message": [
                {"type": "at", "data": {"qq": "30001"}},
                {"type": "text", "data": {"text": " secret before recall"}},
                {
                    "type": "image",
                    "data": {"url": "https://example.invalid/pic.png"},
                },
            ],
        }

        handle_task = asyncio.create_task(adapter.handle_event(event))
        await asyncio.wait_for(recall_ready.wait(), timeout=2.0)

        # Recall arrives before handle_event reaches append_message_record
        recalled = await msg_store.mark_message_recalled("778899", group_id="10001")
        assert recalled is None

        proceed_save.set()
        result = await asyncio.wait_for(handle_task, timeout=2.0)

        assert result is None
        assert dispatched == []
        assert spawned_deferred == []

        rows = await db.fetchall(
            "SELECT content, media_json, recalled FROM messages "
            "WHERE platform_message_id = ?",
            ("778899",),
        )
        assert len(rows) == 1
        assert int(rows[0]["recalled"]) == 1
        assert str(rows[0]["content"]) == "[已撤回]"
        assert str(rows[0]["media_json"]) == "[]"


# ---------------------------------------------------------------------------
# P2-2 & P2-4: SQLite partial indexes, group_member_stats, profile_limits
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_2_messages_partial_indexes_migration(tmp_path: Path) -> None:
    async with Database(tmp_path / "p2_2_idx.db") as db:
        store = MessageStore(db)
        await store.init()
        # Re-init must be idempotent
        await store.init()

        idx_rows = await db.fetchall(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type = 'index' AND tbl_name = 'messages'"
        )
        by_name = {str(r["name"]): str(r["sql"] or "") for r in idx_rows}
        assert "idx_messages_active_group_user" in by_name
        assert "idx_messages_active_group_created" in by_name
        assert "recalled = 0" in by_name["idx_messages_active_group_user"]
        assert "role = 'user'" in by_name["idx_messages_active_group_user"]
        assert "recalled = 0" in by_name["idx_messages_active_group_created"]


@pytest.mark.asyncio
async def test_p2_2_and_p2_4_api_memories_group_member_stats_and_profile_limits(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "p2_2_4.db")
    await db.connect()
    try:
        mem_cfg = MemoryConfig(
            user_brief_profile_max_chars=180,
            user_detailed_profile_max_chars=950,
        )
        mem_store = MemoryStore(db, mem_cfg)
        await mem_store.init()
        msg_store = MessageStore(db)
        await msg_store.init()

        cfg_path = tmp_path / "config.json"
        save_config(
            AppConfig(
                access=AccessConfig(owner_qq="10001"),
                memory=mem_cfg,
            ),
            cfg_path,
        )

        # Seed 3 distinct real speakers in group 10001; 2 have brief_profile
        for idx, (uid, name) in enumerate(
            [("u1", "Alpha"), ("u2", "Beta"), ("u3", "Gamma")],
            start=1,
        ):
            await msg_store.append_message(
                group_id="10001",
                user_id=uid,
                sender_name=name,
                role="user",
                content=f"hello from {name}",
                created_at=1000 + idx * 10,
            )
        # Add recalled & dry-run & assistant rows that must NOT inflate totals
        rec_id = await msg_store.append_message(
            group_id="10001",
            user_id="u_recalled",
            sender_name="Ghost",
            role="user",
            content="will recall",
            platform_message_id="pm-rec",
            created_at=1050,
        )
        assert rec_id > 0
        await msg_store.mark_message_recalled("pm-rec", group_id="10001")
        await msg_store.append_message(
            group_id="10001",
            user_id="u_dry",
            sender_name="DryUser",
            role="user",
            content="dry run msg",
            is_dry_run=True,
            created_at=1060,
        )
        await msg_store.append_message(
            group_id="10001",
            user_id="bot",
            sender_name="Spectra",
            role="assistant",
            content="bot reply",
            created_at=1070,
        )

        await mem_store.upsert_user_brief_profile(
            "u1", brief_profile="【一句话】Alpha 爱写代码。", now=2000
        )
        await mem_store.upsert_user_brief_profile(
            "u2", brief_profile="【一句话】Beta 爱打游戏。", now=2000
        )

        # query_webui_memories with limit=1 and q="Alpha" still reports full stats
        direct = await mem_store.query_webui_memories(
            group_id="10001",
            q="Alpha",
            limit=1,
        )
        assert len(direct["users"]) == 1
        assert direct["group_member_stats"] == {"total": 3, "profiled": 2}
        assert "10001" in direct["filter_options"]["group_ids"]

        # Verify consistency with get_webui_group_profile_detail
        detail = await mem_store.get_webui_group_profile_detail("10001")
        assert detail["member_total"] == direct["group_member_stats"]["total"]
        assert (
            detail["profiled_member_count"] == direct["group_member_stats"]["profiled"]
        )

        # Verify /api/memories endpoint returns group_member_stats & profile_limits
        app = create_webui_app(
            WebUIConfig(enabled=True),
            config_path=cfg_path,
            memory_store=mem_store,
        )
        client = app.test_client()
        resp = await client.get("/api/memories?group_id=10001&limit=1&q=Alpha")
        assert resp.status_code == 200
        payload = await resp.get_json()
        assert payload["group_member_stats"] == {"total": 3, "profiled": 2}
        assert payload["profile_limits"] == {
            "brief_max_chars": 180,
            "detailed_max_chars": 950,
        }
        assert len(payload["users"]) == 1
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# P2-5: Unclosed '[' before media tag does not abort duplicate-image scan
# ---------------------------------------------------------------------------


def test_p2_5_unclosed_bracket_does_not_break_media_tag_scan() -> None:
    text = "看下数组 arr[0 后面的截图 [图片: 报错信息]"
    spans = _find_top_level_media_tag_spans(text)
    assert len(spans) == 1
    start, end, kind, desc = spans[0]
    assert text[start:end] == "[图片: 报错信息]"
    assert kind == "图片"
    assert desc == "报错信息"

    seen: dict[str, str] = {"hash-err": "小明"}
    formatted = format_content_with_duplicate_image_tags(
        text,
        [{"type": "image", "sha256": "hash-err"}],
        sender_name="小红",
        seen_image_hashes=seen,
    )
    assert "与前面小明发的是同一张" in formatted
    assert "arr[0" in formatted


# ---------------------------------------------------------------------------
# P2-6: _fit_profile_text honors profile_reasoning_effort & strips MD fences
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_6_fit_profile_text_honors_reasoning_effort_and_strips_fences(
    tmp_path: Path,
) -> None:
    async with Database(tmp_path / "p2_6.db") as db:
        msg_store = MessageStore(db)
        await msg_store.init()

        cfg = AppConfig()
        cfg.memory.profile_reasoning_effort = ""
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()

        captured_kwargs: list[dict[str, Any]] = []

        async def _fake_complete(*args: Any, **kwargs: Any) -> LLMResponse:
            captured_kwargs.append(dict(kwargs))
            return LLMResponse(
                content="```markdown\n【一句话】热爱编程的群友，常聊工程实践。\n```"
            )

        fake_llm = MagicMock()
        fake_llm.complete = AsyncMock(side_effect=_fake_complete)

        mgr = ProfileSynthesisManager(
            config=cfg,
            message_store=msg_store,
            memory_store=mem_store,
            llm_client=fake_llm,
        )

        long_text = "【一句话】" + "很长的描述内容" * 30
        fitted = await mgr._fit_profile_text(
            long_text,
            limit=60,
            kind="用户公开简版",
            session_key="test:compress",
        )
        assert "```" not in fitted
        assert fitted == "【一句话】热爱编程的群友，常聊工程实践。"
        assert len(captured_kwargs) == 1
        # Empty profile_reasoning_effort must pass None (not hardcoded "none")
        assert captured_kwargs[0].get("reasoning_effort_override") is None

        # Non-empty profile_reasoning_effort is forwarded verbatim
        cfg.memory.profile_reasoning_effort = "low"
        captured_kwargs.clear()
        await mgr._fit_profile_text(
            long_text,
            limit=60,
            kind="用户公开简版",
            session_key="test:compress2",
        )
        assert len(captured_kwargs) == 1
        assert captured_kwargs[0].get("reasoning_effort_override") == "low"


# ---------------------------------------------------------------------------
# P1-2, P2-1, P2-3, P2-4: Frontend static asset verification
# ---------------------------------------------------------------------------


def test_frontend_hardening_invariants() -> None:
    webui_js = (
        Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    ).read_text(encoding="utf-8")

    # Zero innerHTML
    assert "innerHTML" not in webui_js

    # P1-2: memoriesReqSeq guard in loadMemories
    assert "memoriesReqSeq: 0" in webui_js
    assert "const reqSeq = ++state.memoriesReqSeq;" in webui_js
    assert webui_js.count("if (reqSeq !== state.memoriesReqSeq) return;") >= 2

    # P2-1: detached anchor protection in popover positioning
    assert "resolvePopoverAnchorRect" in webui_js
    assert "anchorEl.isConnected" in webui_js
    assert "profileAnchorUid" in webui_js

    # P2-2: group_member_stats consumed in renderMemories
    assert "data.group_member_stats" in webui_js

    # P2-3: single consolidated Escape handler (no standalone popover keydown listener)
    standalone_esc = re.search(
        r'document\.addEventListener\("keydown",\s*\(ev\)\s*=>\s*\{\s*'
        r'if\s*\(ev\.key === "Escape" && state\.profilePopoverOpen\)',
        webui_js,
    )
    assert standalone_esc is None
    assert 'state.chatDrawerMode === "profile"' in webui_js

    # P2-4: no hardcoded obsolete "≤100字" label; reads profile_limits dynamically
    assert "≤100字" not in webui_js
    assert "state.memoriesData?.profile_limits" in webui_js
