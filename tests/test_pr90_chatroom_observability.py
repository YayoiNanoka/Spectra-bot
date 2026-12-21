"""Tests for PR #90: Chatroom front-end & back-end observability sync."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from spectra.bot import SpectraBot
from spectra.config import AppConfig, MemoryConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.director import DirectorDecision, DirectorMessageUpdate, DirectorResult
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage
from spectra.webui import create_webui_app


class _AlwaysReplyDirector:
    async def evaluate(self, **kwargs: Any) -> DirectorResult:
        pending = kwargs.get("pending_messages") or []
        target_id = pending[-1]["id"] if pending else None
        updates = [
            DirectorMessageUpdate(
                msg_id=int(m["id"]),
                completeness="complete",
                topic_op="none",
                addressee="open_to_group",
            )
            for m in pending
        ]
        return DirectorResult(
            message_updates=updates,
            decision=DirectorDecision(
                action="reply",
                target_msg_id=target_id,
                should_quote=False,
                effort="default",
                reason="test reply",
                addressee="open_to_group",
            ),
            degraded=False,
        )


async def test_bot_director_payload_includes_bot_context_fields(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.trace.path = tmp_path / "trace.jsonl"

    director = _AlwaysReplyDirector()
    captured_payloads: list[dict[str, Any]] = []

    bot = SpectraBot(cfg, director_client=director)  # type: ignore[arg-type]
    async with bot:
        assert bot.memory_store is not None
        assert bot.message_store is not None

        async def fake_trigger(decision: Any, **kwargs: Any) -> bool:
            ctx = kwargs.get("director_ctx") or {}
            captured_payloads.append(dict(ctx.get("director_payload") or {}))
            return True

        async def fake_trace(**kwargs: Any) -> None:
            captured_payloads.append(dict(kwargs.get("director_payload") or {}))

        bot._handle_trigger_locked = fake_trigger  # type: ignore[method-assign]
        bot._emit_director_trace = fake_trace  # type: ignore[method-assign]

        await bot.memory_store.set_user_bot_status(
            "40001", is_bot=True, reason="confirmed ext bot"
        )

        # Case 1: target message is from an external bot.
        t0 = 1_750_000_000
        bot_db_id = await bot.message_store.append_message(
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotX",
            role="user",
            content="外部机器人发言",
            created_at=t0,
            platform_message_id="p_bot_1",
        )
        m_bot = InboundMessage(
            db_id=bot_db_id,
            message_id="p_bot_1",
            self_id="99999",
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotX",
            content="外部机器人发言",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=t0,
        )
        await bot._process_director_batch_body("90001", (m_bot,), trace_id="t1")
        assert len(captured_payloads) == 1
        p1 = captured_payloads[-1]
        assert p1.get("target_is_bot") is True
        assert "reply_to_is_bot" not in p1
        assert p1.get("active_other_bots") == ["ExtBotX"]

        # Case 2: human quotes the external bot's message.
        t1 = t0 + 10
        human_db_id = await bot.message_store.append_message(
            group_id="90001",
            user_id="40002",
            sender_name="Alice",
            role="user",
            content="哈哈它又触发了",
            created_at=t1,
            platform_message_id="p_human_1",
            reply_to_message_id="p_bot_1",
        )
        m_human = InboundMessage(
            db_id=human_db_id,
            message_id="p_human_1",
            self_id="99999",
            group_id="90001",
            user_id="40002",
            sender_name="Alice",
            content="哈哈它又触发了",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            reply_to_message_id="p_bot_1",
            timestamp=t1,
        )
        await bot._process_director_batch_body("90001", (m_human,), trace_id="t2")
        assert len(captured_payloads) == 2
        p2 = captured_payloads[-1]
        assert "target_is_bot" not in p2
        assert p2.get("reply_to_is_bot") is True
        assert p2.get("active_other_bots") == ["ExtBotX"]

        # Case 3: clean group with no external bots -> none of the 3 fields written.
        t2 = t0 + 20
        clean_db_id = await bot.message_store.append_message(
            group_id="90002",
            user_id="40002",
            sender_name="Alice",
            role="user",
            content="今天天气真好",
            created_at=t2,
            platform_message_id="p_clean_1",
        )
        m_clean = InboundMessage(
            db_id=clean_db_id,
            message_id="p_clean_1",
            self_id="99999",
            group_id="90002",
            user_id="40002",
            sender_name="Alice",
            content="今天天气真好",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=t2,
        )
        await bot._process_director_batch_body("90002", (m_clean,), trace_id="t3")
        assert len(captured_payloads) == 3
        p3 = captured_payloads[-1]
        assert "target_is_bot" not in p3
        assert "reply_to_is_bot" not in p3
        assert "active_other_bots" not in p3


async def test_chatroom_messages_api_sender_is_bot_page_and_incremental(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "spectra.db")
    await db.connect()
    try:
        mem_store = MemoryStore(db, MemoryConfig())
        await mem_store.init()
        msg_store = MessageStore(db)
        await msg_store.init()
        cfg_path = tmp_path / "config.json"
        save_config(AppConfig(), cfg_path)

        await mem_store.set_user_bot_status(
            "40001", is_bot=True, reason="confirmed ext bot"
        )
        # Even if assistant shares an ID marked bot, assistant role must be False.
        await mem_store.set_user_bot_status(
            "99999", is_bot=True, reason="edge case self id"
        )

        m1 = await msg_store.append_message(
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotA",
            role="user",
            content="bot msg 1",
            created_at=1000,
        )
        m2 = await msg_store.append_message(
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotA",
            role="user",
            content="bot msg 2",
            created_at=1005,
        )
        m3 = await msg_store.append_message(
            group_id="90001",
            user_id="40002",
            sender_name="HumanB",
            role="user",
            content="human msg",
            created_at=1010,
        )
        m4 = await msg_store.append_message(
            group_id="90001",
            user_id="99999",
            sender_name="Spectra",
            role="assistant",
            content="assistant reply",
            created_at=1015,
        )

        # Spy on get_user_bot_flags to assert single batch lookup (zero N+1).
        batch_calls: list[list[str]] = []
        orig_get_flags = mem_store.get_user_bot_flags

        async def spy_get_flags(user_ids: Any) -> dict[str, bool]:
            uids_list = list(user_ids)
            batch_calls.append(uids_list)
            return await orig_get_flags(uids_list)

        mem_store.get_user_bot_flags = spy_get_flags  # type: ignore[method-assign]

        app = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            memory_store=mem_store,
            message_store=msg_store,
        )
        async with app.test_app() as test_app:
            client = test_app.test_client()

            # 1) Full pagination path
            resp = await client.get("/api/chats/group:90001/messages?limit=20")
            assert resp.status_code == 200
            data = await resp.get_json()
            msgs = {m["id"]: m for m in data["messages"]}
            assert msgs[m1]["sender_is_bot"] is True
            assert msgs[m2]["sender_is_bot"] is True
            assert msgs[m3]["sender_is_bot"] is False
            assert msgs[m4]["sender_is_bot"] is False
            # Deduplicated single batch call: only 40001 and 40002 (not 99999).
            assert len(batch_calls) == 1
            assert batch_calls[0] == ["40001", "40002"]

            # 2) Incremental after_id path with mixed bot + human + assistant
            m5 = await msg_store.append_message(
                group_id="90001",
                user_id="40001",
                sender_name="ExtBotA",
                role="user",
                content="bot msg 3",
                created_at=1020,
            )
            m6 = await msg_store.append_message(
                group_id="90001",
                user_id="99999",
                sender_name="Spectra",
                role="assistant",
                content="assistant reply 2",
                created_at=1025,
            )
            batch_calls.clear()
            resp_inc = await client.get(
                f"/api/chats/group:90001/messages?after_id={m4}&limit=20"
            )
            assert resp_inc.status_code == 200
            data_inc = await resp_inc.get_json()
            inc_msgs = {m["id"]: m for m in data_inc["messages"]}
            assert inc_msgs[m5]["sender_is_bot"] is True
            assert inc_msgs[m6]["sender_is_bot"] is False
            assert len(batch_calls) == 1
            assert batch_calls[0] == ["40001"]

            # 3) Incremental after_id path with assistant-only -> skips DB lookup
            m7 = await msg_store.append_message(
                group_id="90001",
                user_id="99999",
                sender_name="Spectra",
                role="assistant",
                content="assistant only",
                created_at=1030,
            )
            batch_calls.clear()
            resp_asst = await client.get(
                f"/api/chats/group:90001/messages?after_id={m6}&limit=20"
            )
            assert resp_asst.status_code == 200
            data_asst = await resp_asst.get_json()
            asst_msgs = {m["id"]: m for m in data_asst["messages"]}
            assert asst_msgs[m7]["sender_is_bot"] is False
            assert batch_calls == []
    finally:
        await db.close()


def test_webui_js_syntax_pure_dom_and_pr90_observability_markers() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    js_path = repo_root / "spectra" / "static" / "webui.js"
    css_path = repo_root / "spectra" / "static" / "webui.css"

    node_bin = shutil.which("node")
    if node_bin is not None:
        proc = subprocess.run(
            [node_bin, "--check", str(js_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"

    js = js_path.read_text(encoding="utf-8")
    css = css_path.read_text(encoding="utf-8")

    # Strict pure-DOM check: no innerHTML anywhere in webui.js
    assert "innerHTML" not in js

    # 1. External bot bubble badge & live popover sync
    for marker in (
        "sender_is_bot",
        "dataset.chatUserId",
        "makeChatSenderBotBadge",
        "syncChatStreamUserBotBadges",
        "chat-sender-bot-badge",
    ):
        assert marker in js, f"Missing JS marker: {marker}"

    # 2. Recalled message visual styling
    for marker in (
        "msg.recalled === true",
        "is-recalled",
        "已撤回",
        "（该消息已撤回）",
    ):
        assert marker in js, f"Missing recalled JS marker: {marker}"
    for css_marker in (
        ".chat-mini-badge.is-recalled",
        ".chat-msg-row.is-recalled",
        ".chat-bubble-text.is-recalled-placeholder",
    ):
        assert css_marker in css, f"Missing recalled CSS marker: {css_marker}"

    # 3. Reason maps: both getTracePillMeta (reasonMap) and TRACE_REASON_ZH
    for code in (
        "filtered_at_other_followup",
        "cancelled_recalled",
        "filtered_bot_loop",
        "filtered_external_bot_cooldown",
    ):
        assert js.count(f"{code}:") >= 2, (
            f"Expected {code} in both pill reasonMap and TRACE_REASON_ZH"
        )

    # 4. Director Trace block new signals
    for marker in (
        "DIRECTOR_REPLY_KIND_LABELS",
        "目标：外部机器人",
        "回复类型 (reply_kind)",
        "dir.reply_to_is_bot",
        "引用外部机器人",
        "dir.active_other_bots",
        "窗口活跃外部机器人",
        "dir.continues_at_other",
        "跟进 @他人",
        "dir.addressee_overridden_from_to_self",
        "指向纠偏",
        "dir.mentions_bot_name",
        "dir.mentioned_other_names",
        "dir.would_backoff",
        "演练退避模拟",
    ):
        assert marker in js, f"Missing Director Trace marker: {marker}"

    # 5. Stage 4 delivery block (PR #84 & PR #89)
    for marker in (
        "isRecalledCancelled",
        "目标已撤回",
        "deliv.sticker_nudge",
        "动态表情包轻推 (sticker_nudge)",
        "已触发（尾段已轻推）",
        "deliv.turns_since_last_sticker",
        "距上次实发表情包",
        "近期无发送记录",
    ):
        assert marker in js, f"Missing Stage 4 marker: {marker}"
