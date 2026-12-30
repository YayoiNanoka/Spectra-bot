"""Comprehensive tests for PR #142.

Covers:
1. Authoritative outbound sticker persistence & ``render_assistant_history``
2. Sanitization round-trip for ``[已发表情包：…]`` vs ``&&描述&&``
3. Every assistant history consumer & SQL non-empty filter
4. ``begin_dialogs`` Option A (system ``<style-examples>``, zero fake turns)
5. Prompt sync, Anthropic prompt cache breakpoint, and clean WebUI inspection
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from spectra.config import (
    AppConfig,
    NapCatConfig,
    SessionConfig,
    WebUIConfig,
    save_config,
)
from spectra.consolidation import MemoryConsolidator
from spectra.db import Database
from spectra.diary import DiaryManager, DiaryStore, build_hourly_digest
from spectra.director import build_director_history_messages
from spectra.eval_replay import ReplayNapCatAdapter, VirtualClock
from spectra.gate import EntryGate
from spectra.llm import build_anthropic_request
from spectra.messages import (
    MessageRecord,
    MessageStore,
    render_assistant_history,
)
from spectra.model_calls import ModelCallStore
from spectra.model_transport import ModelCallEvent, TokenUsage
from spectra.napcat import (
    InboundMessage,
    NapCatAdapter,
    OutboundSticker,
    sanitize_outbound_reply_text,
)
from spectra.owner_channel import (
    OwnerChannel,
    OwnerDeliveryResult,
    OwnerOutboundMessage,
)
from spectra.personas import (
    PersonaStore,
    format_begin_dialogs_system_section,
)
from spectra.prompts import DEFAULT_SPEAKER_SYSTEM_PROMPT
from spectra.sanitizer import clean_assistant_text
from spectra.sessions import SessionRecord, SessionStore
from spectra.stickers import extract_sticker_queries
from spectra.trace import TraceEntry, TracePayloadStore
from spectra.webui import create_webui_app

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Pure renderer & sanitization round-trip
# ---------------------------------------------------------------------------


def test_render_assistant_history_variants() -> None:
    # Text-only unchanged
    assert render_assistant_history("今天天气不错") == "今天天气不错"

    # Text + sticker
    assert (
        render_assistant_history(
            "哈哈笑死我了",
            [{"kind": "sticker", "caption": "猫猫拍桌大笑"}],
        )
        == "哈哈笑死我了\n[已发表情包：猫猫拍桌大笑]"
    )

    # Sticker-only new format (content == "")
    assert (
        render_assistant_history(
            "",
            [{"kind": "sticker", "caption": "歪头疑惑"}],
        )
        == "[已发表情包：歪头疑惑]"
    )

    # Sticker-only legacy format ([动画表情: ...]) -> rendered exactly once!
    assert (
        render_assistant_history(
            "[动画表情: 歪头疑惑]",
            [{"kind": "sticker", "caption": "歪头疑惑"}],
        )
        == "[已发表情包：歪头疑惑]"
    )
    assert (
        render_assistant_history(
            "[动画表情]",
            [{"kind": "sticker", "caption": "歪头疑惑"}],
        )
        == "[已发表情包：歪头疑惑]"
    )

    # Empty caption & generic placeholder caption
    assert (
        render_assistant_history("", [{"kind": "sticker", "caption": ""}])
        == "[已发表情包]"
    )
    assert (
        render_assistant_history("", [{"kind": "sticker", "caption": "[动画表情]"}])
        == "[已发表情包]"
    )

    # Multiple stickers in stored order
    assert (
        render_assistant_history(
            "两连发",
            [
                {"kind": "sticker", "caption": "第一张"},
                {"kind": "image", "caption": "非表情包忽略"},
                {"kind": "sticker", "description": "第二张"},
            ],
        )
        == "两连发\n[已发表情包：第一张]\n[已发表情包：第二张]"
    )

    # Newlines and brackets in caption sanitized into single-line safe marker
    rendered = render_assistant_history(
        "",
        [{"kind": "sticker", "caption": "猫猫\n[开心]   跳舞"}],
    )
    assert "\n" not in rendered
    assert rendered == "[已发表情包：猫猫 (开心) 跳舞]"

    # Whitespace-only caption falls back to description
    assert (
        render_assistant_history(
            "",
            [{"kind": "sticker", "caption": "   ", "description": "猫猫笑"}],
        )
        == "[已发表情包：猫猫笑]"
    )

    # Empty content + no sticker media -> ""
    assert render_assistant_history("", []) == ""


def test_sanitization_round_trip_and_sticker_query_extraction() -> None:
    marker = render_assistant_history(
        "", [{"kind": "sticker", "caption": "猫猫\n[开心] 鼓掌"}]
    )
    # 1. Survives clean_assistant_text() for history rendering
    assert clean_assistant_text(f"刚才发了这个\n{marker}") == f"刚才发了这个\n{marker}"

    # 2. Unconditionally stripped on outbound reply even with has_stickers=False
    echoed = f"哈哈 {marker} 真搞笑"
    assert sanitize_outbound_reply_text(echoed, has_stickers=False) == "哈哈  真搞笑"
    assert sanitize_outbound_reply_text(echoed, has_stickers=True) == "哈哈  真搞笑"
    assert sanitize_outbound_reply_text("[已发表情包]", has_stickers=False) == ""

    # 3. &&描述&& extraction still works cleanly alongside echoed marker
    raw_model_out = f"好的呀 {marker}\n&&猫猫开心比耶&&"
    reply_text, queries = extract_sticker_queries(raw_model_out, max_queries=2)
    assert queries == ["猫猫开心比耶"]
    assert sanitize_outbound_reply_text(reply_text, has_stickers=True) == "好的呀"


def test_speaker_system_prompt_synced_and_has_sticker_history_rule() -> None:
    disk_text = (REPO_ROOT / "prompts" / "speaker_system.md").read_text(
        encoding="utf-8"
    )
    assert disk_text.strip() == DEFAULT_SPEAKER_SYSTEM_PROMPT.strip()
    assert "[已发表情包：…]" in DEFAULT_SPEAKER_SYSTEM_PROMPT
    assert "&&描述&&" in DEFAULT_SPEAKER_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 2. Authoritative persistence writers (NapCat, OwnerChannel, EvalReplay)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_persistence_writers_store_empty_content_and_authoritative_media(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "persist.db")
    await db.connect()
    try:
        store = MessageStore(db)
        await store.init()

        # 2a. NapCat partial delivery: only delivered sticker is persisted
        cfg = AppConfig(napcat=NapCatConfig(bot_name="Spectra"))
        adapter = NapCatAdapter(cfg, store)

        async def _fake_call_action(action: str, **params: Any) -> dict[str, Any]:
            if action == "send_group_msg":
                msg = params["message"]
                if msg[0].get("data", {}).get("file") == "file:///fail.gif":
                    raise RuntimeError("upload failed")
                return {"message_id": 7001}
            return {}

        adapter.bot.call_action = _fake_call_action  # type: ignore[method-assign]
        res = await adapter.send_reply(
            "",
            group_id="g_partial",
            user_id="u1",
            self_id="99999",
            stickers=[
                OutboundSticker("file:///ok.gif", description="成功猫猫", sticker_id=1),
                OutboundSticker(
                    "file:///fail.gif", description="失败猫猫", sticker_id=2
                ),
            ],
            return_result=True,
        )
        assert res.message_db_id is not None
        assert res.sent_sticker_ids == (1,)
        assert res.failed_sticker_ids == (2,)
        row = await store.get_message(res.message_db_id)
        assert row is not None
        assert row.content == ""
        assert row.media == [
            {
                "kind": "sticker",
                "caption": "成功猫猫",
                "category": "sticker",
                "sticker_id": 1,
            }
        ]

        # 2b. OwnerChannel sticker-only persistence
        cfg.access.owner_qq = "88888"

        class _FakeOwnerTransport:
            name = "fake_owner"
            supports_inbound = False

            def is_available(self) -> bool:
                return True

            async def send(
                self,
                msg: OwnerOutboundMessage,
                *,
                dry_run: bool = False,
            ) -> OwnerDeliveryResult:
                del msg, dry_run
                return OwnerDeliveryResult(
                    ok=True,
                    transport=self.name,
                    platform_message_ids=("owner_msg_1",),
                    sent_sticker_ids=(9,),
                    sent_sticker_indices=(0,),
                )

        owner_ch = OwnerChannel(config=cfg, message_store=store)
        owner_ch.register_transport(_FakeOwnerTransport())  # type: ignore[arg-type]
        await owner_ch.send_direct(
            OwnerOutboundMessage(
                kind="notify",
                text="",
                stickers=(
                    OutboundSticker(
                        "file:///owner.gif", description="早安猫猫", sticker_id=9
                    ),
                ),
                persist_to_history=True,
            )
        )
        owner_rows = await store.get_private_messages("88888", limit=5)
        assert len(owner_rows) == 1
        assert owner_rows[0].content == ""
        assert owner_rows[0].media == [
            {
                "kind": "sticker",
                "caption": "早安猫猫",
                "category": "sticker",
                "sticker_id": 9,
            }
        ]

        # 2c. ReplayNapCatAdapter sticker-only persistence
        replay_adapter = ReplayNapCatAdapter(
            cfg,
            store,
            clock=VirtualClock(initial_ts=1_700_000_000.0),
            self_id="99999",
        )
        rep_id = await replay_adapter.send_reply(
            "",
            group_id="g_replay",
            user_id="u1",
            stickers=[
                OutboundSticker(
                    "file:///rep.gif", description="回放猫猫", sticker_id=12
                )
            ],
        )
        assert rep_id is not None
        rep_row = await store.get_message(rep_id)
        assert rep_row is not None
        assert rep_row.content == ""
        assert rep_row.media == [
            {
                "kind": "sticker",
                "caption": "回放猫猫",
                "category": "sticker",
                "sticker_id": 12,
            }
        ]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Consumer coverage (sessions, tail SQL, chat preview, director, gate,
#    consolidation, diary, napcat quoted summary)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_all_assistant_history_consumers_render_outbound_stickers(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "consumers.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(
            db,
            msg_store,
            SessionConfig(timezone="Asia/Shanghai", datetime_system_prompt=False),
        )
        await sess_store.init()

        tz = ZoneInfo("Asia/Shanghai")
        t0 = int(datetime(2026, 7, 1, 12, 0, tzinfo=tz).timestamp())

        # Private chat: user -> assistant sticker-only (new) -> assistant text+sticker
        # -> recalled assistant sticker-only -> user
        u1 = await msg_store.append_message(
            group_id=None,
            user_id="20001",
            sender_name="阿明",
            role="user",
            content="发个猫猫看看",
            created_at=t0,
        )
        a1 = await msg_store.append_message(
            group_id=None,
            user_id="20001",
            sender_name="Spectra",
            role="assistant",
            content="",
            media=[{"kind": "sticker", "caption": "橘猫打滚", "category": "sticker"}],
            created_at=t0 + 5,
            platform_message_id="pm_a1",
        )
        await msg_store.append_message(
            group_id=None,
            user_id="20001",
            sender_name="Spectra",
            role="assistant",
            content="再来一张",
            media=[{"kind": "sticker", "caption": "白猫贴贴", "category": "sticker"}],
            created_at=t0 + 10,
        )
        a_recalled = await msg_store.append_message(
            group_id=None,
            user_id="20001",
            sender_name="Spectra",
            role="assistant",
            content="",
            media=[{"kind": "sticker", "caption": "已撤回图", "category": "sticker"}],
            created_at=t0 + 12,
            platform_message_id="pm_recalled",
        )
        await msg_store.mark_message_recalled("pm_recalled")
        u2 = await msg_store.append_message(
            group_id=None,
            user_id="20001",
            sender_name="阿明",
            role="user",
            content="真可爱",
            created_at=t0 + 20,
        )

        # 3a. Private build_context renders stickers and skips recalled rows
        priv_ctx = await sess_store.build_context(
            session_key="private:20001",
            group_id=None,
            user_id="20001",
            system_prompt="sys",
        )
        assert [m["role"] for m in priv_ctx] == ["system", "user", "assistant", "user"]
        assert priv_ctx[2]["content"] == (
            "[已发表情包：橘猫打滚]\n再来一张\n[已发表情包：白猫贴贴]"
        )
        assert "已撤回图" not in priv_ctx[2]["content"]

        # 3b. _fetch_tail_messages includes sticker-only assistant row (private)
        priv_tail = await sess_store._fetch_tail_messages(
            group_id=None,
            user_id="20001",
            start_id=u1,
            end_id=u2,
            limit=10,
        )
        assert a1 in [r.id for r in priv_tail]
        assert a_recalled not in [r.id for r in priv_tail]

        # 3c. _format_transcript_message renders assistant sticker
        rec_a1 = await msg_store.get_message(a1)
        assert rec_a1 is not None
        assert (
            sess_store._format_transcript_message(rec_a1, is_group=False)
            == "[Spectra(你)]: [已发表情包：橘猫打滚]"
        )

        # 3d. list_chat_sessions preview never blank for sticker-only last message
        await msg_store.append_message(
            group_id="g_preview",
            user_id="99999",
            sender_name="Spectra",
            role="assistant",
            content="",
            media=[{"kind": "sticker", "caption": "晚安猫猫", "category": "sticker"}],
            created_at=t0 + 30,
        )
        sessions_list = await msg_store.list_chat_sessions(limit=10)
        by_key = {s["session_key"]: s for s in sessions_list}
        assert by_key["group:g_preview"]["last_content"] == "[表情包]"

        # 3e. Group build_director_group_messages + _fetch_tail_messages +
        # list_window_message_texts
        gu1 = await msg_store.append_message(
            group_id="g142",
            user_id="1001",
            sender_name="小周",
            role="user",
            content="今晚吃啥",
            created_at=t0 + 40,
        )
        ga1 = await msg_store.append_message(
            group_id="g142",
            user_id="99999",
            sender_name="Spectra",
            role="assistant",
            content="",
            media=[{"kind": "sticker", "caption": "馋哭了", "category": "sticker"}],
            created_at=t0 + 45,
            platform_message_id="gp_a1",
        )
        gu2 = await msg_store.append_message(
            group_id="g142",
            user_id="1002",
            sender_name="小李",
            role="user",
            content="吃火锅吧",
            created_at=t0 + 50,
        )
        grp_sess = SessionRecord(
            session_key="group:g142",
            episode_id=1,
            episode_start_id=gu1,
            window_start_id=gu1,
            last_message_at=t0 + 50,
            last_extracted_id=0,
            profile_snapshot="",
            updated_at=t0 + 50,
        )
        grp_msgs = await sess_store.build_director_group_messages(
            session=grp_sess,
            group_id="g142",
            system_prompt="sys",
            up_to_id=gu2,
        )
        assert [m["role"] for m in grp_msgs] == ["system", "user", "assistant", "user"]
        assert grp_msgs[2]["content"] == "[已发表情包：馋哭了]"

        grp_tail = await sess_store._fetch_tail_messages(
            group_id="g142",
            user_id="",
            start_id=gu1,
            end_id=gu2,
            limit=10,
        )
        assert ga1 in [r.id for r in grp_tail]

        win_texts = await sess_store.list_window_message_texts(
            group_id="g142", start_id=gu1, up_to_id=gu2
        )
        assert "[已发表情包：馋哭了]" in win_texts

        # 3f. Director Stage-2 history builder
        dir_turns = build_director_history_messages(
            [
                {
                    "id": gu1,
                    "role": "user",
                    "user_id": "1001",
                    "sender_name": "小周",
                    "content": "今晚吃啥",
                    "created_at": t0 + 40,
                },
                {
                    "id": ga1,
                    "role": "assistant",
                    "user_id": "99999",
                    "sender_name": "Spectra",
                    "content": "",
                    "media": [{"kind": "sticker", "caption": "馋哭了"}],
                    "created_at": t0 + 45,
                },
            ],
            tz=tz,
        )
        assert len(dir_turns) == 2
        assert dir_turns[1] == {"role": "assistant", "content": "[已发表情包：馋哭了]"}

        # 3g. Private Jev EntryGate recent_messages
        cfg = AppConfig(napcat=NapCatConfig(bot_name="Spectra"))
        gate = EntryGate(cfg, message_store=msg_store)
        priv_jev = await gate._build_jev_state(
            user_id="20001",
            batch=(
                InboundMessage(
                    message_id="u2_mid",
                    group_id=None,
                    user_id="20001",
                    self_id="99999",
                    sender_name="阿明",
                    content="真可爱",
                    timestamp=t0 + 20,
                    is_mentioned_bot=False,
                    starts_with_at_other=False,
                    db_id=u2,
                ),
            ),
        )
        assert "[Spectra(你)]: [已发表情包：橘猫打滚]" in priv_jev["recent_messages"]
        assert (
            "[Spectra(你)]: 再来一张\n[已发表情包：白猫贴贴]"
            in priv_jev["recent_messages"]
        )

        # 3h. Consolidation transcript renders sticker-only assistant row
        consolidator = MemoryConsolidator(
            config=cfg,
            llm_client=None,  # type: ignore[arg-type]
            memory_store=None,  # type: ignore[arg-type]
            message_store=msg_store,
            session_store=sess_store,
        )
        transcript = consolidator._format_transcript(
            [
                MessageRecord(
                    id=u1,
                    group_id=None,
                    user_id="20001",
                    sender_name="阿明",
                    role="user",
                    content="发个猫猫看看",
                    created_at=t0,
                ),
                rec_a1,
            ],
            is_group=False,
        )
        assert "[已发表情包：橘猫打滚]" in transcript

        # 3i. Diary _fetch_window_messages selects media_json AND build_hourly_digest
        # renders sticker-only assistant row
        diary_mgr = DiaryManager(
            db,
            cfg,
            diary_store=DiaryStore(db, cfg),
            message_store=msg_store,
            persona_store=None,  # type: ignore[arg-type]
            llm_client=None,  # type: ignore[arg-type]
        )
        diary_rows = await diary_mgr._fetch_window_messages(t0 - 1, t0 + 100)
        diary_a1 = next(r for r in diary_rows if r.id == a1)
        assert diary_a1.media == [
            {"kind": "sticker", "caption": "橘猫打滚", "category": "sticker"}
        ]
        digest = build_hourly_digest(
            diary_rows,
            bot_name="Spectra",
            tz=tz,
            samples_per_hour=5,
            max_chars=2000,
        )
        assert "[已发表情包：橘猫打滚]" in digest
        assert "[已发表情包：馋哭了]" in digest

        # 3j. NapCat local quoted-message summary restores assistant sticker
        adapter = NapCatAdapter(cfg, msg_store)
        quoted_tag, is_bot = await adapter._resolve_reply_segment(
            {"id": "gp_a1"},
            "99999",
            {},
            group_id="g142",
            user_id="1002",
        )
        assert is_bot is True
        assert quoted_tag == "[回复 Spectra: [已发表情包：馋哭了]]"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_legacy_readonly_db_without_media_json_degrades_gracefully(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_no_media.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                group_id TEXT,
                user_id TEXT NOT NULL,
                sender_name TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                platform_message_id TEXT,
                reply_to_message_id TEXT,
                is_dry_run INTEGER NOT NULL DEFAULT 0,
                recalled INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO messages (
                group_id, user_id, sender_name, role, content, created_at
            ) VALUES
                ('g_old', 'u1', '小明', 'user', '旧库你好', 1700000100),
                ('g_old', 'bot', 'Spectra', 'assistant', '旧库回复', 1700000110),
                (NULL, 'u2', '小红', 'user', '私聊旧库', 1700000120);
            """
        )
        conn.commit()
    finally:
        conn.close()

    db = Database(db_path, read_only=True, immutable=True)
    await db.connect()
    try:
        cfg = AppConfig(napcat=NapCatConfig(bot_name="Spectra"))
        msg_store = MessageStore(db)
        sess_store = SessionStore(db, msg_store, SessionConfig(timezone="UTC"))
        diary_mgr = DiaryManager(
            db,
            cfg,
            diary_store=DiaryStore(db, cfg),
            message_store=msg_store,
            persona_store=None,  # type: ignore[arg-type]
            llm_client=None,  # type: ignore[arg-type]
        )

        # 1. list_chat_sessions works without media_json
        chat_sessions = await msg_store.list_chat_sessions(limit=10)
        by_key = {s["session_key"]: s for s in chat_sessions}
        assert by_key["group:g_old"]["last_content"] == "旧库回复"
        assert by_key["private:u2"]["last_content"] == "私聊旧库"

        # 2. _fetch_tail_messages works without media_json (group & private)
        grp_tail = await sess_store._fetch_tail_messages(
            group_id="g_old", user_id="", start_id=1, end_id=10, limit=10
        )
        assert [r.content for r in grp_tail] == ["旧库你好", "旧库回复"]
        priv_tail = await sess_store._fetch_tail_messages(
            group_id=None, user_id="u2", start_id=1, end_id=10, limit=10
        )
        assert [r.content for r in priv_tail] == ["私聊旧库"]

        # 3. DiaryManager._fetch_window_messages works without media_json
        diary_rows = await diary_mgr._fetch_window_messages(1700000000, 1700000200)
        assert [r.content for r in diary_rows] == ["旧库你好", "旧库回复", "私聊旧库"]
        assert all(r.media == [] for r in diary_rows)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. begin_dialogs Option A: system <style-examples>, Anthropic cache, WebUI
# ---------------------------------------------------------------------------


def test_format_begin_dialogs_system_section_deterministic_and_validated() -> None:
    assert format_begin_dialogs_system_section(()) == ""
    rendered = format_begin_dialogs_system_section(
        ["早安呀", "早！今天也要元气满满~", "晚安", "晚安好梦"]
    )
    assert rendered == (
        "【语气与回复风格示范】\n"
        "以下均为虚构示例，只学习回复的语气、节奏和表达方式。\n"
        "示例中的人物、事件与对话均未真实发生，严禁作为聊天历史引用或提及。\n\n"
        "<style-examples>\n"
        "示例 1\n"
        "用户：早安呀\n"
        "回复：早！今天也要元气满满~\n\n"
        "示例 2\n"
        "用户：晚安\n"
        "回复：晚安好梦\n"
        "</style-examples>"
    )
    with pytest.raises(ValueError):
        format_begin_dialogs_system_section(["只有一条"])


@pytest.mark.asyncio
async def test_begin_dialogs_option_a_ordering_cache_and_anthropic_breakpoint(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "style_ex.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(
            db,
            msg_store,
            SessionConfig(timezone="Asia/Shanghai", datetime_system_prompt=False),
        )
        await sess_store.init()

        ts = int(datetime(2026, 7, 1, 14, 0, tzinfo=UTC).timestamp())
        m1 = await msg_store.append_message(
            group_id="g_style",
            user_id="1001",
            sender_name="小明",
            role="user",
            content="第一条真实消息",
            created_at=ts,
        )
        session = SessionRecord(
            session_key="group:g_style",
            episode_id=1,
            episode_start_id=m1,
            window_start_id=m1,
            last_message_at=ts,
            last_extracted_id=0,
            profile_snapshot="## 成员印象\n- 小明：话痨",
            updated_at=ts,
            compacted_prefix_summary="【之前聊到的前情】\n聊了天气",
        )

        # With begin_dialogs: strictly base -> style-examples -> profile -> compacted
        msgs = await sess_store.build_director_group_messages(
            session=session,
            group_id="g_style",
            system_prompt="底座设定",
            begin_dialogs=("在吗", "在呀~"),
            up_to_id=m1,
        )
        assert [m["role"] for m in msgs] == ["system", "user"]
        sys_text = msgs[0]["content"]
        assert sys_text.index("底座设定") < sys_text.index("<style-examples>")
        assert sys_text.index("<style-examples>") < sys_text.index("## 成员印象")
        assert sys_text.index("## 成员印象") < sys_text.index("【之前聊到的前情】")
        assert "第一条真实消息" in msgs[1]["content"]

        # Without begin_dialogs: <style-examples> omitted cleanly
        msgs_empty = await sess_store.build_director_group_messages(
            session=session,
            group_id="g_style",
            system_prompt="底座设定",
            begin_dialogs=(),
            up_to_id=m1,
        )
        assert "<style-examples>" not in msgs_empty[0]["content"]

        # Anthropic prompt cache places ephemeral breakpoint on system[-1]
        anthropic_payload = build_anthropic_request(
            model="claude-sonnet-4-5",
            messages=msgs,
            prompt_cache=True,
        )
        assert "<style-examples>" in anthropic_payload["system"][-1]["text"]
        assert anthropic_payload["system"][-1]["cache_control"] == {"type": "ephemeral"}
        assert len(anthropic_payload["messages"]) == 1
        assert anthropic_payload["messages"][0]["role"] == "user"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_webui_endpoints_omit_begin_dialogs_count_inference_and_keep_crud(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "webui_pr142.db"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.trace.path = tmp_path / "trace.jsonl"
    cfg.webui = WebUIConfig(enabled=True, auth_token="tok_pr142")
    cfg_path = tmp_path / "config.yaml"
    save_config(cfg, cfg_path)

    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        persona_store = PersonaStore(db, prompts_dir=cfg.session.prompts_dir)
        await persona_store.init()
        tp_store = TracePayloadStore(db)
        await tp_store.init()

        mc_store = ModelCallStore(tmp_path / "mc.db")
        try:
            llm_msgs = [
                {
                    "role": "system",
                    "content": "sys\n\n"
                    + format_begin_dialogs_system_section(["你好", "嗨！"]),
                },
                {"role": "user", "content": "真实消息"},
            ]
            call_id = mc_store.record(
                ModelCallEvent(
                    scene="speaker",
                    role_label="speaker",
                    protocol="openai",
                    provider_host="api.example.com",
                    endpoint_path="/v1/chat/completions",
                    model="gpt-4o-mini",
                    status="ok",
                    http_status=200,
                    started_at=1700001001.0,
                    latency_ms=12.0,
                    usage=TokenUsage(),
                    request_payload={"model": "gpt-4o-mini", "messages": llm_msgs},
                    response_payload={"choices": []},
                    reasoning_content="",
                    output_text="",
                    error_code="",
                    error_body="",
                    trace_id="trace_pr142",
                    session_key="group:142",
                )
            )
            mc_store.flush()
            await tp_store.save_payload(
                TraceEntry(
                    trace_id="trace_pr142",
                    timestamp="2026-07-01T00:00:00Z",
                    session_key="group:142",
                    group_id="142",
                    user_id="1001",
                    batch_size=1,
                    batch_db_ids=[1],
                    batch_mentioned=True,
                    should_reply=True,
                    shadow=False,
                    reason="mention",
                    effort="default",
                    decision_latency_ms=5.0,
                    reply_db_id=None,
                    has_payload=True,
                ),
                {"context": {"persona_id": "default", "llm_input_messages": llm_msgs}},
            )

            app = create_webui_app(
                cfg.webui,
                config_path=cfg_path,
                message_store=msg_store,
                persona_store=persona_store,
                trace_payload_store=tp_store,
                model_call_store=mc_store,
            )
            client = app.test_client()
            headers = {"Authorization": "Bearer tok_pr142"}

            r_mc = await client.get(f"/api/model-calls/{call_id}", headers=headers)
            assert r_mc.status_code == 200
            d_mc = await r_mc.get_json()
            assert "begin_dialogs_count" not in d_mc
            assert d_mc["request"]["messages"] == llm_msgs

            r_tr = await client.get("/api/traces/trace_pr142", headers=headers)
            assert r_tr.status_code == 200
            d_tr = await r_tr.get_json()
            assert "begin_dialogs_count" not in d_tr["payload"]["context"]
            assert "begin_dialogs_count" not in d_tr["model_calls"][0]

            # Persona CRUD with begin_dialogs remains intact
            r_create = await client.post(
                "/api/personas",
                headers=headers,
                json={
                    "persona_id": "style_p",
                    "system_prompt": "测试人格",
                    "begin_dialogs": ["你好", "嗨呀！"],
                },
            )
            assert r_create.status_code == 201
            created = await r_create.get_json()
            assert created["persona"]["begin_dialogs"] == ["你好", "嗨呀！"]
        finally:
            mc_store.close()
