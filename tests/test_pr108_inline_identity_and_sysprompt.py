"""Tests for PR #108: inline identity badges, @bot_name, and speaker_system.md."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from spectra.config import AppConfig, SessionConfig, WebUIConfig
from spectra.db import Database
from spectra.director import build_director_history_messages
from spectra.eval_replay import _derive_event_flags
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import _MIGRATIONS, MessageStore
from spectra.napcat import NapCatAdapter, _format_qq_markdown
from spectra.personas import PersonaStore
from spectra.proactive import ProactiveChatScheduler, ProactiveStateRecord
from spectra.prompts import DEFAULT_SPEAKER_SYSTEM_PROMPT, PromptLoader
from spectra.sessions import (
    SessionStore,
    extract_bot_user_ids_from_profile_snapshot,
    format_director_dynamic_reminder,
    format_private_identity_reminder,
    resolve_sender_identity_badge,
)
from spectra.webui import create_webui_app

TZ = ZoneInfo("Asia/Shanghai")


# ---------------------------------------------------------------------------
# 1. messages v8 sender_role migration & read-only legacy DB compatibility
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_messages_v7_to_v8_sender_role_migration_and_normalization(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "v7_upgrade.db"
    db = Database(db_path)
    await db.connect()
    try:
        # Simulate an existing v7 database (first 7 migrations only).
        await db.migrate("messages", _MIGRATIONS[:7])
        cols_v7 = {
            str(r["name"]) for r in await db.fetchall("PRAGMA table_info(messages)")
        }
        assert "msg_uuid" in cols_v7
        assert "sender_role" not in cols_v7

        # Upgrade via MessageStore.init() -> v8.
        store = MessageStore(db)
        await store.init()
        cols_v8 = {
            str(r["name"]) for r in await db.fetchall("PRAGMA table_info(messages)")
        }
        assert "sender_role" in cols_v8

        r_owner = await store.append_message_record(
            group_id="g100",
            user_id="u1001",
            sender_name="群主甲",
            role="user",
            content="群主来了",
            created_at=1700000100,
            sender_role="OWNER",
        )
        r_admin = await store.append_message_record(
            group_id="g100",
            user_id="u1002",
            sender_name="管理乙",
            role="user",
            content="管理来了",
            created_at=1700000110,
            sender_role="admin",
        )
        r_member = await store.append_message_record(
            group_id="g100",
            user_id="u1003",
            sender_name="成员丙",
            role="user",
            content="普通群友",
            created_at=1700000120,
            sender_role="member",
        )
        assert r_owner.sender_role == "owner"
        assert r_admin.sender_role == "admin"
        assert r_member.sender_role == ""

        loaded_owner = await store.get_message(r_owner.id)
        loaded_admin = await store.get_message(r_admin.id)
        loaded_member = await store.get_message(r_member.id)
        assert loaded_owner is not None and loaded_owner.sender_role == "owner"
        assert loaded_admin is not None and loaded_admin.sender_role == "admin"
        assert loaded_member is not None and loaded_member.sender_role == ""

        # Verify NULL stored in DB for non-owner/admin.
        raw_row = await db.fetchone(
            "SELECT sender_role FROM messages WHERE id = ?",
            (r_member.id,),
        )
        assert raw_row is not None and raw_row["sender_role"] is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_readonly_legacy_v7_db_without_sender_role_column(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_v7.db"
    db_rw = Database(db_path)
    await db_rw.connect()
    try:
        await db_rw.migrate("messages", _MIGRATIONS[:7])
        await db_rw.execute(
            "INSERT INTO messages "
            "(group_id, user_id, sender_name, role, content, created_at, msg_uuid) "
            "VALUES ('g200', 'u2001', '成员甲', 'user', '历史消息', "
            "1700000200, 'msg_abcdef123456')"
        )
        session_store_rw = SessionStore(
            db_rw,
            MessageStore(db_rw),
            SessionConfig(),
        )
        await session_store_rw.init()
        await session_store_rw.get_or_create("group:g200", now=1700000200)
    finally:
        await db_rw.close()

    # Open read-only without running v8 migration.
    db_ro = Database(db_path, read_only=True)
    await db_ro.connect()
    try:
        m_store = MessageStore(db_ro)
        await m_store.init()
        rec = await m_store.get_message(1)
        assert rec is not None
        assert rec.sender_role == ""
        assert rec.msg_uuid == "msg_abcdef123456"

        s_store = SessionStore(db_ro, m_store, SessionConfig())
        session = await s_store.get_or_create("group:g200", now=1700000200)
        msgs = await s_store.build_director_group_messages(
            session=session,
            group_id="g200",
            system_prompt="base",
        )
        assert any("成员甲: 历史消息" in str(m["content"]) for m in msgs)
    finally:
        await db_ro.close()


# ---------------------------------------------------------------------------
# 2. Inline identity badges, KV Prefix Cache invariance & reminder cleanup
# ---------------------------------------------------------------------------


def test_resolve_sender_identity_badge_strict_priority() -> None:
    owners = frozenset({"u_owner"})
    bots = frozenset({"u_bot", "u_owner", "u_gowner", "u_admin"})

    # Priority 1: [主人] beats everything
    assert (
        resolve_sender_identity_badge(
            user_id="u_owner",
            sender_role="owner",
            owner_ids=owners,
            bot_user_ids=bots,
            is_group=True,
        )
        == "[主人]"
    )
    # Priority 2: [群主] beats [bot]
    assert (
        resolve_sender_identity_badge(
            user_id="u_gowner",
            sender_role="owner",
            owner_ids=owners,
            bot_user_ids=bots,
            is_group=True,
        )
        == "[群主]"
    )
    # Priority 3: [管理员] beats [bot]
    assert (
        resolve_sender_identity_badge(
            user_id="u_admin",
            sender_role="admin",
            owner_ids=owners,
            bot_user_ids=bots,
            is_group=True,
        )
        == "[管理员]"
    )
    # Priority 4: [bot]
    assert (
        resolve_sender_identity_badge(
            user_id="u_bot",
            sender_role="member",
            owner_ids=owners,
            bot_user_ids=bots,
            is_group=True,
        )
        == "[bot]"
    )
    # Priority 5: regular member -> ""
    assert (
        resolve_sender_identity_badge(
            user_id="u_plain",
            sender_role="",
            owner_ids=owners,
            bot_user_ids=bots,
            is_group=True,
        )
        == ""
    )
    # Private chat ignores group sender_role
    assert (
        resolve_sender_identity_badge(
            user_id="u_gowner",
            sender_role="owner",
            owner_ids=owners,
            bot_user_ids=frozenset(),
            is_group=False,
        )
        == ""
    )
    assert (
        resolve_sender_identity_badge(
            user_id="u_owner",
            sender_role="",
            owner_ids=owners,
            is_group=False,
        )
        == "[主人]"
    )


def test_extract_bot_user_ids_from_profile_snapshot() -> None:
    snapshot = (
        "## 本群核心活跃成员印象\n"
        "- 工具Bot(u_bot1)：【群内其他 AI】群里的工具助手。\n"
        "- 小甲(u_owner)：活跃群友，喜欢写代码。\n"
        "- 助手二号(u_bot2): 【群内其他AI】天气查询工具。\n"
    )
    assert extract_bot_user_ids_from_profile_snapshot(snapshot) == frozenset(
        {"u_bot1", "u_bot2"}
    )
    assert extract_bot_user_ids_from_profile_snapshot("") == frozenset()


@pytest.mark.asyncio
async def test_group_speaker_inline_badges_collision_and_prefix_cache_invariance(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "speaker_badges.db")
    await db.connect()
    try:
        m_store = MessageStore(db)
        await m_store.init()
        s_store = SessionStore(db, m_store, SessionConfig(timezone="Asia/Shanghai"))
        await s_store.init()

        t0 = 1700000000
        await m_store.append_message(
            group_id="g1",
            user_id="u_owner",
            sender_name="小甲",
            role="user",
            content="我回来了",
            created_at=t0,
        )
        await m_store.append_message(
            group_id="g1",
            user_id="u_gowner",
            sender_name="小乙",
            role="user",
            content="欢迎",
            created_at=t0 + 60,
            sender_role="owner",
        )
        await m_store.append_message(
            group_id="g1",
            user_id="u_admin",
            sender_name="小丙",
            role="user",
            content="报到",
            created_at=t0 + 120,
            sender_role="admin",
        )
        await m_store.append_message(
            group_id="g1",
            user_id="u_bot_0065",
            sender_name="工具Bot",
            role="user",
            content="滴答",
            created_at=t0 + 180,
        )
        await m_store.append_message(
            group_id="g1",
            user_id="u_human_0099",
            sender_name="工具Bot",
            role="user",
            content="我也叫这个名",
            created_at=t0 + 240,
        )
        await m_store.append_message(
            group_id="g1",
            user_id="u_late_bot",
            sender_name="新助手",
            role="user",
            content="刚进群",
            created_at=t0 + 300,
        )

        # Frozen profile_snapshot knows u_bot_0065 as AI and pre-registers collision
        # for 工具Bot, but does NOT know u_late_bot (causal KV cache invariance).
        frozen_snapshot = (
            "## 本群核心活跃成员印象\n"
            "- 工具Bot(u_bot_0065)：【群内其他 AI】群内工具 bot。\n"
            "- 工具Bot(u_human_0099)：真人群友。\n"
        )
        session = await s_store.get_or_create("group:g1", now=t0)
        await db.execute(
            "UPDATE sessions SET profile_snapshot = ? WHERE session_key = ?",
            (frozen_snapshot, "group:g1"),
        )
        session = await s_store.get_or_create("group:g1", now=t0)

        reminder = format_director_dynamic_reminder(
            timestamp=t0 + 300,
            tz=TZ,
            target_sender="小甲",
            target_identity_role="owner",
            active_other_bots=["工具Bot", "新助手"],
        )
        assert "身份确认" not in reminder
        assert "外部机器人（仅背景参考" not in reminder

        msgs = await s_store.build_director_group_messages(
            session=session,
            group_id="g1",
            system_prompt="base",
            dynamic_reminder=reminder,
            owner_ids=frozenset({"u_owner"}),
        )
        user_turn = msgs[-1]["content"]
        assert "] [主人] 小甲: 我回来了" in user_turn
        assert "] [群主] 小乙: 欢迎" in user_turn
        assert "] [管理员] 小丙: 报到" in user_turn
        # Collision suffix stays on nickname after [bot] badge
        assert "] [bot] 工具Bot#65: 滴答" in user_turn
        assert "] 工具Bot#99: 我也叫这个名" in user_turn
        # u_late_bot is NOT in frozen snapshot -> no [bot] badge retroactively
        assert "] 新助手: 刚进群" in user_turn
        assert "[bot] 新助手" not in user_turn
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_private_chat_owner_inline_badge_and_no_reminder(tmp_path: Path) -> None:
    db = Database(tmp_path / "private_badges.db")
    await db.connect()
    try:
        m_store = MessageStore(db)
        await m_store.init()
        s_store = SessionStore(db, m_store, SessionConfig(timezone="Asia/Shanghai"))
        await s_store.init()

        assert format_private_identity_reminder("owner") == ""
        assert format_private_identity_reminder("") == ""

        await m_store.append_message(
            group_id=None,
            user_id="u_owner",
            sender_name="小甲",
            role="user",
            content="晚饭吃啥",
            created_at=1700001000,
        )
        owner_ctx = await s_store.build_context(
            session_key="private:u_owner",
            group_id=None,
            user_id="u_owner",
            system_prompt="base",
            owner_ids=frozenset({"u_owner"}),
        )
        assert owner_ctx[-1]["content"].startswith("[主人] 晚饭吃啥")
        assert "当前对话对象是你的主人" not in owner_ctx[-1]["content"]

        await m_store.append_message(
            group_id=None,
            user_id="u_guest",
            sender_name="访客",
            role="user",
            content="你好呀",
            created_at=1700001010,
        )
        guest_ctx = await s_store.build_context(
            session_key="private:u_guest",
            group_id=None,
            user_id="u_guest",
            system_prompt="base",
            owner_ids=frozenset({"u_owner"}),
        )
        assert guest_ctx[-1]["content"].startswith("你好呀")
        assert "[主人]" not in guest_ctx[-1]["content"]

        # Fallback batch formatting also respects owner_ids in private chat.
        fb = s_store.format_inbound_batch(
            [
                SimpleNamespace(
                    user_id="u_owner",
                    sender_name="小甲",
                    content="在吗",
                    timestamp=1700001020,
                )
            ],
            is_group=False,
            include_datetime_reminder=False,
            owner_ids=frozenset({"u_owner"}),
        )
        assert fb == "[主人] 在吗"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_proactive_private_chat_owner_aligns_sysprompt_and_inline_badge(
    tmp_path: Path,
) -> None:
    """Proactive owner DM includes speaker_system.md and [主人] badge for KV cache."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    loader = PromptLoader(prompts_dir)
    loader.save_speaker_system_prompt("定制系统底座：主动与常规共享。")

    db = Database(tmp_path / "proactive_owner.db")
    await db.connect()
    try:
        m_store = MessageStore(db)
        await m_store.init()
        cfg = AppConfig()
        cfg.access.owner_qq = "u_owner"
        cfg.session.prompts_dir = prompts_dir
        cfg.memory.enabled = False
        cfg.diary.enabled = False
        cfg.stickers.enabled = False
        cfg.poke.enabled = False

        s_store = SessionStore(db, m_store, cfg.session)
        await s_store.init()
        p_store = PersonaStore(db, prompts_dir=prompts_dir, prompt_loader=loader)
        await p_store.init()

        await m_store.append_message(
            group_id=None,
            user_id="u_owner",
            sender_name="小甲",
            role="user",
            content="刚忙完",
            created_at=1700001500,
        )

        captured_contexts: list[list[dict[str, Any]]] = []

        class _StubLLM:
            async def run_tool_loop(
                self, messages: list[dict[str, Any]], **_kwargs: Any
            ) -> AgentResult:
                captured_contexts.append(list(messages))
                return AgentResult(
                    content="[NO_REPLY]",
                    steps=1,
                    usage=TokenUsage(),
                    messages=list(messages),
                )

        class _StubAdapter:
            def is_dry_run(self, _gid: Any, *, user_id: str = "") -> bool:
                del user_id
                return False

            async def send_reply(self, _text: str, **_kwargs: Any) -> int | None:
                return None

        scheduler = ProactiveChatScheduler(
            db=db,
            config=cfg,
            message_store=m_store,
            session_store=s_store,
            persona_store=p_store,
            llm_client=_StubLLM(),  # type: ignore[arg-type]
            adapter=_StubAdapter(),  # type: ignore[arg-type]
        )
        await scheduler.init()
        local_dt = datetime.fromtimestamp(1700001600, tz=TZ)
        await scheduler._trigger_for_user_body(
            "u_owner",
            state=ProactiveStateRecord(
                user_id="u_owner",
                unanswered_count=0,
                last_user_msg_at=1700001500,
                last_proactive_at=0,
                next_trigger_at=1700001600,
                updated_at=1700001500,
            ),
            now_ts=1700001600,
            local_dt=local_dt,
        )

        assert len(captured_contexts) == 1
        ctx = captured_contexts[0]
        assert "定制系统底座：主动与常规共享。" in ctx[0]["content"]
        assert ctx[1]["content"].startswith("[主人] 刚忙完")
    finally:
        await db.close()


def test_director_history_messages_inline_badges() -> None:
    turns = build_director_history_messages(
        [
            {
                "id": 123,
                "role": "user",
                "user_id": "u_gowner",
                "sender_name": "小乙",
                "sender_role": "owner",
                "content": "开会了",
                "created_at": 1700000000,
            },
            {
                "id": 124,
                "role": "user",
                "user_id": "u_bot",
                "sender_name": "工具Bot",
                "sender_role": "",
                "content": "收到",
                "created_at": 1700000060,
            },
            {
                "id": 125,
                "role": "user",
                "user_id": "u_owner",
                "sender_name": "小甲",
                "sender_role": "admin",
                "content": "我也来",
                "created_at": 1700000120,
            },
            {
                "id": 126,
                "role": "user",
                "user_id": "u_plain",
                "sender_name": "成员丁",
                "sender_role": "",
                "content": "围观",
                "created_at": 1700000180,
            },
        ],
        tz=TZ,
        owner_ids=frozenset({"u_owner"}),
        bot_user_ids=frozenset({"u_bot"}),
    )
    assert len(turns) == 1
    body = turns[0]["content"]
    assert "#123 [群主] 小乙: 开会了" in body
    assert "#124 [bot] 工具Bot: 收到" in body
    assert "#125 [主人] 小甲: 我也来" in body
    assert "#126 成员丁: 围观" in body


# ---------------------------------------------------------------------------
# 3. napcat.py @self -> @{bot_name} & legacy @Bot replay compatibility
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_napcat_at_self_renders_bot_name_and_never_at_bot(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "napcat_at.db")
    await db.connect()
    try:
        m_store = MessageStore(db)
        await m_store.init()
        cfg = AppConfig()
        cfg.napcat.bot_name = "星芽"

        received = []

        async def _on_msg(inbound: Any) -> None:
            received.append(inbound)

        adapter = NapCatAdapter(cfg, m_store, on_message=_on_msg)
        event = {
            "post_type": "message",
            "message_type": "group",
            "self_id": 90001,
            "group_id": 80001,
            "user_id": 70001,
            "message_id": 50001,
            "time": 1700002000,
            "sender": {"nickname": "测试群友", "role": "admin"},
            "message": [
                {"type": "at", "data": {"qq": "90001"}},
                {"type": "text", "data": {"text": " 晚上好"}},
            ],
        }
        inbound = await adapter.handle_event(event)
        assert inbound is not None
        assert inbound.is_mentioned_bot is True
        assert inbound.content == "@星芽 晚上好"
        assert "@Bot" not in inbound.content
        assert inbound.sender_role == "admin"

        stored = await m_store.get_message(inbound.db_id)
        assert stored is not None
        assert stored.sender_role == "admin"
        assert stored.content == "@星芽 晚上好"

        # Empty bot_name without member lookup falls back to @自己 (never @Bot).
        cfg.napcat.bot_name = ""
        event2 = {**event, "message_id": 50002}
        inbound2 = await adapter.handle_event(event2)
        assert inbound2 is not None
        assert inbound2.is_mentioned_bot is True
        assert inbound2.content == "@自己 晚上好"
        assert "@Bot" not in inbound2.content
    finally:
        await db.close()


def test_qq_markdown_self_mention_uses_bot_name_and_replay_compat() -> None:
    md = "[@bot](mqqapi://markdown/mention?at_type=1&at_uin=90001) 你好"
    cleaned, mentions, _ = _format_qq_markdown(md, self_id="90001", bot_name="星芽")
    assert "＠星芽" in cleaned
    assert "＠Bot" not in cleaned
    assert "90001" in mentions

    # eval_replay recognizes both legacy @Bot and new @{bot_name}.
    is_m_old, _, _ = _derive_event_flags(
        content="@Bot 帮我看看",
        reply_to_message_id=None,
        media_json="[]",
        bot_user_ids=frozenset({"90001"}),
        assistant_platform_ids=frozenset(),
        bot_names=frozenset({"星芽", "Spectra"}),
    )
    is_m_new, _, _ = _derive_event_flags(
        content="@星芽 帮我看看",
        reply_to_message_id=None,
        media_json="[]",
        bot_user_ids=frozenset({"90001"}),
        assistant_platform_ids=frozenset(),
        bot_names=frozenset({"星芽", "Spectra"}),
    )
    assert is_m_old is True
    assert is_m_new is True

    # Negative cases: @other(qq) sharing bot_name or CJK prefix must NOT false-match.
    is_m_same_name, starts_other_1, _ = _derive_event_flags(
        content="@Spectra(22222) 晚上开黑吗",
        reply_to_message_id=None,
        media_json="[]",
        bot_user_ids=frozenset({"90001"}),
        assistant_platform_ids=frozenset(),
        bot_names=frozenset({"星芽", "Spectra"}),
    )
    is_m_cjk_prefix_at, starts_other_2, _ = _derive_event_flags(
        content="@星芽球(33333) 来打游戏",
        reply_to_message_id=None,
        media_json="[]",
        bot_user_ids=frozenset({"90001"}),
        assistant_platform_ids=frozenset(),
        bot_names=frozenset({"星芽", "Spectra"}),
    )
    is_m_cjk_prefix_plain, _, _ = _derive_event_flags(
        content="@星芽球 来打游戏",
        reply_to_message_id=None,
        media_json="[]",
        bot_user_ids=frozenset({"90001"}),
        assistant_platform_ids=frozenset(),
        bot_names=frozenset({"星芽", "Spectra"}),
    )
    assert is_m_same_name is False
    assert starts_other_1 is True
    assert is_m_cjk_prefix_at is False
    assert starts_other_2 is True
    assert is_m_cjk_prefix_plain is False


# ---------------------------------------------------------------------------
# 4. PromptLoader speaker_system.md hot-reload + WebUI API + Node ESM test
# ---------------------------------------------------------------------------


def test_prompt_loader_speaker_system_hot_reload_save_reset(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    loader = PromptLoader(prompts_dir)

    # Missing file falls back to DEFAULT_SPEAKER_SYSTEM_PROMPT.
    assert loader.load_speaker_system_prompt() == DEFAULT_SPEAKER_SYSTEM_PROMPT
    st0 = loader.get_speaker_system_prompt_status()
    assert st0["is_custom"] is False
    assert st0["content"] == DEFAULT_SPEAKER_SYSTEM_PROMPT

    # Save custom content -> atomic write + immediate hot-reload.
    saved = loader.save_speaker_system_prompt("  自定义底座规则 A  ")
    assert saved == "自定义底座规则 A"
    assert loader.load_speaker_system_prompt() == "自定义底座规则 A"
    st1 = loader.get_speaker_system_prompt_status()
    assert st1["is_custom"] is True
    assert st1["content"] == "自定义底座规则 A"

    # Empty content is rejected.
    with pytest.raises(ValueError):
        loader.save_speaker_system_prompt("   ")

    # Reset restores default content on disk and clears is_custom.
    reset_val = loader.reset_speaker_system_prompt()
    assert reset_val == DEFAULT_SPEAKER_SYSTEM_PROMPT
    st2 = loader.get_speaker_system_prompt_status()
    assert st2["is_custom"] is False
    assert st2["content"] == DEFAULT_SPEAKER_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_webui_speaker_system_prompt_api(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    prompts_dir = tmp_path / "prompts"
    cfg_data = {
        "session": {"prompts_dir": str(prompts_dir)},
        "webui": {"auth_token": "test-secret-token"},
    }
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

    app = create_webui_app(
        WebUIConfig(auth_token="test-secret-token"),
        config_path=cfg_path,
    )
    headers = {"Authorization": "Bearer test-secret-token"}

    async with app.test_app() as test_app:
        client = test_app.test_client()

        # Unauthorized rejected.
        unauth = await client.get("/api/prompts/speaker-system")
        assert unauth.status_code == 401

        # GET default.
        resp_get = await client.get("/api/prompts/speaker-system", headers=headers)
        assert resp_get.status_code == 200
        data_get = await resp_get.get_json()
        assert data_get["is_custom"] is False
        assert data_get["content"] == DEFAULT_SPEAKER_SYSTEM_PROMPT

        # PUT empty rejected with 422.
        resp_bad = await client.put(
            "/api/prompts/speaker-system",
            headers=headers,
            json={"content": "   "},
        )
        assert resp_bad.status_code == 422

        # PUT valid custom prompt.
        resp_put = await client.put(
            "/api/prompts/speaker-system",
            headers=headers,
            json={"content": "自定义系统底座内容"},
        )
        assert resp_put.status_code == 200
        data_put = await resp_put.get_json()
        assert data_put["is_custom"] is True
        assert data_put["content"] == "自定义系统底座内容"
        assert (prompts_dir / "speaker_system.md").read_text(
            encoding="utf-8"
        ).strip() == "自定义系统底座内容"

        # POST reset restores default.
        resp_reset = await client.post(
            "/api/prompts/speaker-system/reset",
            headers=headers,
        )
        assert resp_reset.status_code == 200
        data_reset = await resp_reset.get_json()
        assert data_reset["is_custom"] is False
        assert data_reset["content"] == DEFAULT_SPEAKER_SYSTEM_PROMPT


def test_webui_speaker_system_prompt_frontend_esm_and_html() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    html_text = (repo_root / "spectra/static/webui.html").read_text(encoding="utf-8")
    assert 'id="speaker-sysprompt-card"' in html_text
    assert 'id="speaker-sysprompt-editor"' in html_text
    assert 'id="btn-speaker-sysprompt-save"' in html_text
    assert 'id="btn-speaker-sysprompt-reset"' in html_text

    js_url = (repo_root / "spectra/static/webui.js").as_uri()
    script = f"""
import assert from 'node:assert/strict';
import {{ formatSpeakerSystemPromptMeta }} from {json.dumps(js_url)};

const mDefault = formatSpeakerSystemPromptMeta(
  {{ content: '默认内容', is_custom: false }},
  '默认内容'
);
assert.equal(mDefault.badgeText, '默认');
assert.equal(mDefault.isCustom, false);
assert.equal(mDefault.charCountText, '4 字');
assert.equal(mDefault.dirty, false);

const mCustomDirty = formatSpeakerSystemPromptMeta(
  {{ content: '自定义A', is_custom: true }},
  '自定义AB'
);
assert.equal(mCustomDirty.badgeText, '已自定义');
assert.equal(mCustomDirty.isCustom, true);
assert.equal(mCustomDirty.charCountText, '5 字');
assert.equal(mCustomDirty.dirty, true);
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node ESM test failed: {proc.stderr}"


def test_repo_default_speaker_system_md_matches_constant() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    md_path = repo_root / "prompts" / "speaker_system.md"
    assert md_path.is_file()
    assert md_path.read_text(encoding="utf-8").strip() == DEFAULT_SPEAKER_SYSTEM_PROMPT
    assert sqlite3.sqlite_version  # sanity import check
