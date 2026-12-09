"""Tests for PR #55: multi-topic chatroom UI, Director Trace, and overview."""

from __future__ import annotations

import re
from pathlib import Path

from spectra.config import AppConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.messages import MessageStore
from spectra.sessions import SessionStore
from spectra.topics import TopicStore
from spectra.trace import TracePayloadStore
from spectra.webui import create_webui_app

_REPO_ROOT = Path(__file__).resolve().parent.parent


async def test_chat_messages_full_and_incremental_return_topics_and_seq(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "chat_topics.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)

    db = Database(cfg.db.path)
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

        m1, seq1 = await msg_store.append_message_with_seq(
            group_id="1001",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="苍鲤怎么打比较稳？",
            created_at=1000,
        )
        m2, seq2 = await msg_store.append_message_with_seq(
            group_id="1001",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="带破甲副C就行",
            created_at=1005,
        )
        m3, seq3 = await msg_store.append_message_with_seq(
            group_id="1001",
            user_id="u3",
            sender_name="Carol",
            role="user",
            content="晚饭吃拉面还是烤肉",
            created_at=1010,
        )
        m4, seq4 = await msg_store.append_message_with_seq(
            group_id="1001",
            user_id="u4",
            sender_name="Dave",
            role="user",
            content="哈哈哈",
            created_at=1015,
        )

        t1 = await topic_store.promote_topic(
            "group:1001",
            title="苍鲤打法",
            summary="讨论苍鲤配队与破甲",
            seed_msg_ids=[m1, m2],
            current_seq=seq2 or 2,
            now=1006,
        )
        assert t1 is not None
        # Archive topic 1 to verify both archived (referenced) and active topics
        await db.execute(
            "UPDATE topics SET status = 'archived', ended_at = ?, "
            "end_reason = ? WHERE id = ?",
            (1009, "idle_expired", t1.id),
        )
        t2 = await topic_store.promote_topic(
            "group:1001",
            title="晚饭吃什么",
            summary="纠结拉面还是烤肉",
            seed_msg_ids=[m3],
            current_seq=seq3 or 3,
            now=1011,
        )
        assert t2 is not None

        app = create_webui_app(
            WebUIConfig(auth_token=""),
            config_path=cfg_path,
            message_store=msg_store,
            session_store=sess_store,
            trace_payload_store=tp_store,
        )
        client = app.test_client()

        # Full page mode
        resp = await client.get("/api/chats/group:1001/messages?limit=50")
        assert resp.status_code == 200
        data = await resp.get_json()
        assert "episodes" in data
        assert "topics" in data

        msgs_by_id = {m["id"]: m for m in data["messages"]}
        assert msgs_by_id[m1]["topic_id"] == t1.id
        assert msgs_by_id[m1]["group_seq"] == seq1
        assert msgs_by_id[m2]["topic_id"] == t1.id
        assert msgs_by_id[m2]["group_seq"] == seq2
        assert msgs_by_id[m3]["topic_id"] == t2.id
        assert msgs_by_id[m3]["group_seq"] == seq3
        assert msgs_by_id[m4]["topic_id"] is None
        assert msgs_by_id[m4]["group_seq"] == seq4

        topics_by_id = {t["id"]: t for t in data["topics"]}
        assert set(topics_by_id.keys()) == {t1.id, t2.id}
        required_keys = {
            "id",
            "title",
            "summary",
            "status",
            "msg_count",
            "bot_reply_count",
            "participants",
            "end_reason",
            "last_active_at",
        }
        assert required_keys.issubset(topics_by_id[t1.id].keys())
        assert topics_by_id[t1.id]["status"] == "archived"
        assert topics_by_id[t1.id]["end_reason"] == "idle_expired"
        assert topics_by_id[t2.id]["status"] == "active"
        assert topics_by_id[t2.id]["title"] == "晚饭吃什么"

        # Incremental after_id mode
        inc_resp = await client.get(
            f"/api/chats/group:1001/messages?after_id={m2}&limit=50"
        )
        assert inc_resp.status_code == 200
        inc_data = await inc_resp.get_json()
        assert inc_data["incremental"] is True
        assert "episodes" in inc_data
        inc_msgs = {m["id"]: m for m in inc_data["messages"]}
        assert set(inc_msgs.keys()) == {m3, m4}
        assert inc_msgs[m3]["topic_id"] == t2.id
        assert inc_msgs[m3]["group_seq"] == seq3
        assert inc_msgs[m4]["topic_id"] is None
        assert inc_msgs[m4]["group_seq"] == seq4
        inc_topic_ids = {t["id"] for t in inc_data["topics"]}
        assert t2.id in inc_topic_ids
        assert inc_data["topic_by_msg_id"][str(m3)] == t2.id
    finally:
        await db.close()


async def test_incremental_poll_backfills_topic_id_and_archived_status(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "inc_backfill.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)

    db = Database(cfg.db.path)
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

        m1, _ = await msg_store.append_message_with_seq(
            group_id="3003",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="先发一条未归属消息",
            created_at=3000,
        )
        m2, seq2 = await msg_store.append_message_with_seq(
            group_id="3003",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="再发一条未归属消息",
            created_at=3005,
        )

        app = create_webui_app(
            WebUIConfig(auth_token=""),
            config_path=cfg_path,
            message_store=msg_store,
            session_store=sess_store,
            trace_payload_store=tp_store,
        )
        client = app.test_client()

        # Before Director runs: incremental poll with no new messages
        resp0 = await client.get(
            f"/api/chats/group:3003/messages?after_id={m2}&since_msg_id={m1}&limit=50"
        )
        assert resp0.status_code == 200
        d0 = await resp0.get_json()
        assert d0["messages"] == []
        assert d0["topic_by_msg_id"] == {}
        assert d0["topics"] == []

        # Director later promotes m1 & m2 into a topic, then archives it
        t1 = await topic_store.promote_topic(
            "group:3003",
            title="延迟归属话题",
            summary="后补 topic_id 与归档状态测试",
            seed_msg_ids=[m1, m2],
            current_seq=seq2 or 2,
            now=3010,
        )
        assert t1 is not None
        await db.execute(
            "UPDATE topics SET status = 'archived', ended_at = ?, "
            "end_reason = ? WHERE id = ?",
            (3020, "idle_expired", t1.id),
        )

        # Next 3s incremental poll (still 0 new messages) must return backfilled map
        # and the updated archived topic metadata
        resp1 = await client.get(
            f"/api/chats/group:3003/messages?after_id={m2}&since_msg_id={m1}&limit=50"
        )
        assert resp1.status_code == 200
        d1 = await resp1.get_json()
        assert d1["messages"] == []
        assert d1["topic_by_msg_id"] == {str(m1): t1.id, str(m2): t1.id}
        topics_by_id = {t["id"]: t for t in d1["topics"]}
        assert t1.id in topics_by_id
        assert topics_by_id[t1.id]["status"] == "archived"
        assert topics_by_id[t1.id]["end_reason"] == "idle_expired"
    finally:
        await db.close()


async def test_chat_messages_private_and_missing_topics_table_safe(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "no_topics.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)

    db = Database(cfg.db.path)
    await db.connect()
    try:
        # Deliberately do NOT initialize TopicStore so `topics` table does not exist
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, cfg.session)
        await sess_store.init()
        tp_store = TracePayloadStore(db)
        await tp_store.init()

        await msg_store.append_message(
            group_id="2002",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="旧库群消息",
            created_at=2000,
        )
        await msg_store.append_message(
            group_id=None,
            user_id="u9",
            sender_name="Carol",
            role="user",
            content="私聊消息",
            created_at=2001,
        )

        app = create_webui_app(
            WebUIConfig(auth_token=""),
            config_path=cfg_path,
            message_store=msg_store,
            session_store=sess_store,
            trace_payload_store=tp_store,
        )
        client = app.test_client()

        grp_resp = await client.get("/api/chats/group:2002/messages")
        assert grp_resp.status_code == 200
        grp_data = await grp_resp.get_json()
        assert grp_data["topics"] == []
        assert grp_data["messages"][0]["topic_id"] is None

        priv_resp = await client.get("/api/chats/private:u9/messages")
        assert priv_resp.status_code == 200
        priv_data = await priv_resp.get_json()
        assert priv_data["topics"] == []
        assert priv_data["messages"][0]["topic_id"] is None
        assert priv_data["messages"][0]["group_seq"] is None
    finally:
        await db.close()


async def test_overview_returns_sleep_and_director_fields(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "overview.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.sleep.enabled = True
    cfg.sleep.start_time = "03:45"
    cfg.sleep.end_time = "08:00"
    cfg.director.model = "director-mini"
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)

    app = create_webui_app(WebUIConfig(auth_token=""), config_path=cfg_path)
    async with app.test_app():
        client = app.test_client()
        resp = await client.get("/api/overview")
        assert resp.status_code == 200
        data = await resp.get_json()
        assert data["sleep_enabled"] is True
        assert isinstance(data["in_sleep_window"], bool)
        assert data["sleep_start"] == "03:45"
        assert data["sleep_end"] == "08:00"
        assert "director_enabled" not in data
        assert "director_enabled" not in data["features"]
        assert data["director_model"] == "director-mini"
        assert data["features"]["director_model"] == "director-mini"
        assert data["features"]["sleep_enabled"] is True


def test_config_schema_director_prompts_and_sleep_session_chinese() -> None:
    schema = AppConfig.model_json_schema()
    defs = schema.get("$defs", {})

    dir_props = defs["DirectorConfig"]["properties"]
    assert "enabled" not in dir_props
    for key in ("system_prompt", "reply_criteria_prompt"):
        prop = dir_props[key]
        assert prop.get("x_widget") == "textarea"
        assert prop.get("title")
        assert prop.get("description")

    sleep_props = defs["SleepConfig"]["properties"]
    for key in (
        "enabled",
        "start_time",
        "end_time",
        "block_private",
        "allow_owner_private",
        "nightly_context_reset_enabled",
        "nightly_context_reset_time",
    ):
        assert sleep_props[key].get("title")
        assert sleep_props[key].get("description")

    sess_props = defs["SessionConfig"]["properties"]
    for key in (
        "group_context_max_messages",
        "group_context_keep_messages",
        "group_idle_reset_no_active_hours",
        "group_idle_reset_hard_hours",
    ):
        assert sess_props[key].get("title")
        assert sess_props[key].get("description")


def test_frontend_static_contracts_pr55() -> None:
    html = (_REPO_ROOT / "spectra" / "static" / "webui.html").read_text(
        encoding="utf-8"
    )
    js = (_REPO_ROOT / "spectra" / "static" / "webui.js").read_text(encoding="utf-8")
    css = (_REPO_ROOT / "spectra" / "static" / "webui.css").read_text(encoding="utf-8")

    # Strict CSP & safety invariants
    assert "innerHTML" not in js
    assert "res.json(" not in js
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html, re.IGNORECASE)
    assert not re.search(r"\bon[a-z]+\s*=", html, re.IGNORECASE)

    # Multi-topic bar & bubble pills
    assert 'id="chat-topic-bar"' in html
    assert "chat-topic-pill" in js
    assert "topic-color-" in js
    assert "is-archived" in js
    assert "toggleChatTopicFilter" in js
    assert "state.chatTopicFilter" in js
    assert "state.chatTopicsMap" in js

    # Topic filter integrated into getFilteredChatMessages
    m_filter = re.search(
        r"function getFilteredChatMessages\(\)\s*\{(.*?)\n\}", js, re.DOTALL
    )
    assert m_filter is not None
    assert "state.chatTopicFilter" in m_filter.group(1)

    # Director Trace drawer & sleep / stale labels
    assert "reply_aspects" in js
    assert "should_quote" in js
    assert "addressee" in js
    assert "topic_crud" in js
    assert "filtered_sleep" in js
    assert "cancelled_stale" in js
    assert "stale_check" in js
    assert "in_sleep_window" in js
    assert "director_model" in js
    assert "director_enabled" not in js
    assert "topic_by_msg_id" in js
    assert "director_mentioned" in js
    assert "director_degraded" in js
    assert "jev_still_fits" in js
    assert 'director: "群聊场控 (Director)"' in js

    # 8-color palette in CSS
    for idx in range(8):
        assert f".topic-color-{idx}" in css
    assert ".chat-topic-bar" in css
    assert ".chat-topic-pill.is-archived" in css
