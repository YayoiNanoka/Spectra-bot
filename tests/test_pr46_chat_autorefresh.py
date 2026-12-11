"""Tests for PR #46: chatroom incremental auto-refresh, traces, episodes, and UI."""

from __future__ import annotations

import json
import re
from pathlib import Path

from spectra.config import AppConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.messages import MessageStore
from spectra.sessions import SessionStore
from spectra.trace import TraceEntry, TracePayloadStore
from spectra.webui import create_webui_app

_REPO_ROOT = Path(__file__).resolve().parent.parent


async def test_get_chat_messages_after_ascending_and_media_json(tmp_path: Path) -> None:
    db = Database(tmp_path / "msgs.db")
    await db.connect()
    try:
        store = MessageStore(db)
        await store.init()

        media_item = [
            {
                "kind": "image",
                "sha256": "b" * 64,
                "caption": "橘猫",
                "category": "other",
                "mime_type": "image/jpeg",
            }
        ]
        m1 = await store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="第一条",
            created_at=1000,
        )
        m2 = await store.append_message(
            group_id="100",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="[图片: 橘猫]",
            created_at=1001,
            media=media_item,
        )
        m3 = await store.append_message(
            group_id="100",
            user_id="bot",
            sender_name="Spectra",
            role="assistant",
            content="好可爱",
            created_at=1002,
        )
        # Private chat message should not leak into group query
        p1 = await store.append_message(
            group_id=None,
            user_id="u9",
            sender_name="Carol",
            role="user",
            content="私聊你好",
            created_at=1003,
        )
        p2 = await store.append_message(
            group_id=None,
            user_id="u9",
            sender_name="Spectra",
            role="assistant",
            content="私聊回复",
            created_at=1004,
        )

        inc = await store.get_chat_messages_after("group:100", m1, limit=10)
        assert [r.id for r in inc] == [m2, m3]
        assert inc[0].media == media_item
        assert inc[1].media == []

        # Limit cap respected in ascending order
        capped = await store.get_chat_messages_after("group:100", m1, limit=1)
        assert [r.id for r in capped] == [m2]

        # Private chat incremental query
        priv_inc = await store.get_chat_messages_after("private:u9", p1, limit=10)
        assert [r.id for r in priv_inc] == [p2]

        # Empty when caught up or invalid session key
        assert await store.get_chat_messages_after("group:100", m3, limit=10) == []
        assert await store.get_chat_messages_after("invalid:1", 0, limit=10) == []
    finally:
        await db.close()


async def test_api_chat_messages_incremental_auth_and_validation(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(webui=WebUIConfig(auth_token="secret-46"))
    cfg.db.path = db_path
    cfg.trace.path = str(tmp_path / "trace.jsonl")
    save_config(cfg, cfg_path)

    app = create_webui_app(cfg.webui, config_path=cfg_path)
    try:
        client = app.test_client()
        headers = {"Authorization": "Bearer secret-46"}

        # Missing auth -> 401
        unauth = await client.get("/api/chats/group:100/messages?after_id=0")
        assert unauth.status_code == 401

        # Invalid after_id / negative after_id -> 400
        bad_str = await client.get(
            "/api/chats/group:100/messages?after_id=abc", headers=headers
        )
        assert bad_str.status_code == 400

        bad_neg = await client.get(
            "/api/chats/group:100/messages?after_id=-5", headers=headers
        )
        assert bad_neg.status_code == 400

        # Mutual exclusion with before_id -> 400
        conflict = await client.get(
            "/api/chats/group:100/messages?after_id=1&before_id=10", headers=headers
        )
        assert conflict.status_code == 400

        # Invalid since_msg_id -> 400
        bad_since = await client.get(
            "/api/chats/group:100/messages?after_id=1&since_msg_id=-1", headers=headers
        )
        assert bad_since.status_code == 400
    finally:
        await app.config["_close_owned_persona_store"]()


async def test_api_chat_messages_incremental_messages_post_traces_and_episodes(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(webui=WebUIConfig(auth_token="tok-46"))
    cfg.db.path = db_path
    cfg.trace.path = str(tmp_path / "trace.jsonl")
    save_config(cfg, cfg_path)

    db = Database(db_path)
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, cfg.session)
        await sess_store.init()
        tp_store = TracePayloadStore(db)
        await tp_store.init()

        m1 = await msg_store.append_message(
            group_id="200",
            user_id="1001",
            sender_name="Alice",
            role="user",
            content="早上好",
            created_at=2000,
        )
        m2 = await msg_store.append_message(
            group_id="200",
            user_id="1002",
            sender_name="Bob",
            role="user",
            content="今天聊什么",
            created_at=2001,
        )
        # Initial episode covering [m1, m2]
        await db.execute(
            """
            INSERT INTO episodes (
                session_key, episode_id, start_msg_id, end_msg_id,
                started_at, ended_at, open_reason, continuity_probability
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("group:200", 1, m1, m2, 2000.0, 2001.0, "initial", 1.0),
        )
        await db.execute(
            """
            INSERT INTO sessions (
                session_key, episode_id, episode_start_id, window_start_id,
                last_message_at, last_extracted_id, profile_snapshot, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("group:200", 1, m1, m1, 2001, 0, "", 2001),
        )

        # Post-arriving trace for m2 (already on screen before after_id=m2)
        await tp_store.save_payload(
            TraceEntry(
                timestamp="2026-01-01T00:00:01Z",
                source="group",
                session_key="group:200",
                group_id="200",
                user_id="1002",
                batch_size=1,
                batch_mentioned=False,
                should_reply=False,
                reason="skip",
                shadow=False,
                effort="low",
                decision_latency_ms=12,
                trace_id="tr-post-m2",
                batch_db_ids=[m2],
                reply_db_id=None,
            ),
            {"context": {}},
            created_at=2001,
        )

        # New message m3 arrives, episode extends to m3, trace links m2->m3
        m3 = await msg_store.append_message(
            group_id="200",
            user_id="9999",
            sender_name="Spectra",
            role="assistant",
            content="聊聊周末计划吧",
            created_at=2002,
        )
        await sess_store.record_turn("group:200", message_at=2002, message_id=m3)
        await tp_store.save_payload(
            TraceEntry(
                timestamp="2026-01-01T00:00:02Z",
                source="group",
                session_key="group:200",
                group_id="200",
                user_id="1002",
                batch_size=1,
                batch_mentioned=True,
                should_reply=True,
                reason="reply",
                shadow=False,
                effort="medium",
                decision_latency_ms=42,
                trace_id="tr-reply-m3",
                batch_db_ids=[m2],
                reply_db_id=m3,
            ),
            {"context": {}},
            created_at=2002,
        )

        # JSONL-only post-arriving trace (not stored in trace_payloads table)
        jsonl_trace = {
            "timestamp": "2026-01-01T00:00:00Z",
            "source": "group",
            "session_key": "group:200",
            "group_id": "200",
            "user_id": "1001",
            "batch_size": 1,
            "batch_mentioned": False,
            "should_reply": False,
            "reason": "jsonl_only_skip",
            "shadow": False,
            "effort": "low",
            "decision_latency_ms": 8,
            "trace_id": "tr-jsonl-m1",
            "batch_db_ids": [m1],
            "reply_db_id": None,
        }
        (tmp_path / "trace.jsonl").write_text(
            json.dumps(jsonl_trace, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        app = create_webui_app(
            cfg.webui,
            config_path=cfg_path,
            message_store=msg_store,
            session_store=sess_store,
            trace_payload_store=tp_store,
        )
        try:
            client = app.test_client()
            headers = {"Authorization": "Bearer tok-46"}

            # Incremental fetch after m2 with visible window starting at m1
            resp = await client.get(
                f"/api/chats/group:200/messages?after_id={m2}&since_msg_id={m1}",
                headers=headers,
            )
            assert resp.status_code == 200
            body = await resp.get_json()
            assert body["incremental"] is True
            assert body["has_more"] is False
            assert body["latest_id"] == m3
            assert [m["id"] for m in body["messages"]] == [m3]

            trace_ids = {t["trace_id"] for t in body["traces"]}
            assert {"tr-jsonl-m1", "tr-post-m2", "tr-reply-m3"}.issubset(trace_ids)
            assert "tr-jsonl-m1" in body["traces_by_msg_id"][str(m1)]
            assert "tr-post-m2" in body["traces_by_msg_id"][str(m2)]
            assert "tr-reply-m3" in body["traces_by_msg_id"][str(m3)]

            # PR #62: group chats do not return legacy episodes (Topics replace them)
            # and record_turn must not extend legacy group episodes.
            assert body["episodes"] == []
            eps_db = await sess_store.list_episodes_for_range("group:200", m1, m3)
            assert len(eps_db) == 1 and eps_db[0]["end_msg_id"] == m2

            # Incremental fetch when caught up (still returns visible traces)
            resp_idle = await client.get(
                f"/api/chats/group:200/messages?after_id={m3}&since_msg_id={m1}",
                headers=headers,
            )
            assert resp_idle.status_code == 200
            idle_body = await resp_idle.get_json()
            assert idle_body["incremental"] is True
            assert idle_body["has_more"] is False
            assert idle_body["messages"] == []
            assert idle_body["latest_id"] == m3
            assert "tr-reply-m3" in {t["trace_id"] for t in idle_body["traces"]}

            # Backward-compatible normal pagination mode (no after_id)
            resp_page = await client.get(
                "/api/chats/group:200/messages", headers=headers
            )
            assert resp_page.status_code == 200
            page_body = await resp_page.get_json()
            assert "incremental" not in page_body
            assert [m["id"] for m in page_body["messages"]] == [m1, m2, m3]
        finally:
            await app.config["_close_owned_persona_store"]()
    finally:
        await db.close()


def test_frontend_pr46_static_contracts() -> None:
    html = (_REPO_ROOT / "spectra/static/webui.html").read_text(encoding="utf-8")
    css = (_REPO_ROOT / "spectra/static/webui.css").read_text(encoding="utf-8")
    js = (_REPO_ROOT / "spectra/static/webui.js").read_text(encoding="utf-8")

    # HTML & CSS contracts
    assert 'id="chat-auto-refresh-toggle"' in html
    assert 'id="chat-new-msg-pill"' in html
    assert ".chat-auto-refresh-toggle" in css
    assert ".chat-new-msg-pill" in css

    # JS functional contracts
    assert "chat-auto-refresh-toggle" in js
    assert "chat-new-msg-pill" in js
    assert "after_id" in js
    assert "since_msg_id" in js
    assert "visibilitychange" in js
    assert "stopChatPolling" in js

    # stopAllPolling must invoke stopChatPolling()
    match = re.search(r"function stopAllPolling\(\)\s*\{([^}]*)\}", js)
    assert match is not None
    assert "stopChatPolling()" in match.group(1)

    # Filter-aware unread pill & delayed trace visibility contract
    assert "function getFilteredChatMessages()" in js
    assert "visibleAddedCount" in js
    assert "state.chatUnreadNewCount += visibleAddedCount" in js

    # Auth modal open guard in canScheduleChatPoll + closeAuthModal before restart
    can_poll_match = re.search(r"function canScheduleChatPoll\(\)\s*\{([^}]*)\}", js)
    assert can_poll_match is not None
    assert "els.authModal" in can_poll_match.group(1)
    assert "closeAuthModal();\n        startChatPolling();" in js

    # Search debounce & initial load concurrency guards
    assert "state.chatMsgsLoading" in js
    assert "sessionSnapshot && !state.chatMsgsLoading" in js
    assert "querySnapshot === state.chatMsgQuery" in js
    assert "querySnapshot !== state.chatSessionQuery" in js
    assert 'typeSnapshot !== (state.chatTypeFilter || "all")' in js

    # Frontend hygiene: zero innerHTML and zero res.json()
    assert "innerHTML" not in js
    assert "res.json()" not in js
