"""Tests for PR #62: stop group zombie episode stretching + PR #60 UI polish."""

from __future__ import annotations

import re
from pathlib import Path

from spectra.config import AppConfig, SessionConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.messages import MessageStore
from spectra.sessions import SessionStore
from spectra.webui import create_webui_app

_REPO_ROOT = Path(__file__).resolve().parent.parent


async def test_group_record_turn_and_proactive_turn_do_not_extend_or_create_episodes(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, SessionConfig())
        await sess_store.init()

        g1 = await msg_store.append_message(
            group_id="500",
            user_id="10",
            sender_name="Alice",
            role="user",
            content="旧群消息",
            created_at=1000,
        )
        g2 = await msg_store.append_message(
            group_id="500",
            user_id="99",
            sender_name="Spectra",
            role="assistant",
            content="新群回复",
            created_at=2000,
        )
        # Seed a legacy zombie episode on group:500
        await db.execute(
            """
            INSERT INTO sessions (
                session_key, episode_id, episode_start_id, window_start_id,
                last_message_at, last_extracted_id, profile_snapshot, updated_at
            ) VALUES ('group:500', 1, 0, ?, 1000, 0, '', 1000)
            """,
            (g1,),
        )
        await db.execute(
            """
            INSERT INTO episodes (
                session_key, episode_id, start_msg_id, end_msg_id,
                started_at, ended_at, open_reason, continuity_probability
            ) VALUES ('group:500', 1, ?, ?, 1000.0, 1000.0, 'migrated', NULL)
            """,
            (g1, g1),
        )

        await sess_store.record_turn("group:500", message_at=2000, message_id=g2)
        eps = await sess_store.list_episodes_for_range("group:500", g1, g2)
        assert len(eps) == 1
        assert eps[0]["end_msg_id"] == g1  # Not stretched to g2!

        # record_proactive_turn on a cold group session must not create episodes
        g3 = await msg_store.append_message(
            group_id="501",
            user_id="99",
            sender_name="Spectra",
            role="assistant",
            content="主动群消息",
            created_at=3000,
        )
        closed = await sess_store.record_proactive_turn(
            "group:501", message_id=g3, now=3000
        )
        assert closed is None
        assert await sess_store.list_episodes_for_range("group:501", g3, g3) == []

        # Private sessions keep 100% original episode creation & extension behavior
        p1 = await msg_store.append_message(
            group_id=None,
            user_id="777",
            sender_name="Spectra",
            role="assistant",
            content="早安私聊",
            created_at=4000,
        )
        p2 = await msg_store.append_message(
            group_id=None,
            user_id="777",
            sender_name="Bob",
            role="user",
            content="早安呀",
            created_at=4010,
        )
        assert (
            await sess_store.record_proactive_turn(
                "private:777", message_id=p1, now=4000
            )
            is None
        )
        await sess_store.record_turn("private:777", message_at=4010, message_id=p2)
        priv_eps = await sess_store.list_episodes_for_range("private:777", p1, p2)
        assert len(priv_eps) == 1
        assert (priv_eps[0]["start_msg_id"], priv_eps[0]["end_msg_id"]) == (p1, p2)
    finally:
        await db.close()


async def test_chat_messages_api_hides_group_episodes_and_keeps_private_episodes(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(webui=WebUIConfig(auth_token=""))
    cfg.db.path = str(db_path)
    save_config(cfg, cfg_path)

    db = Database(db_path)
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, SessionConfig())
        await sess_store.init()

        gm1 = await msg_store.append_message(
            group_id="600",
            user_id="1",
            sender_name="A",
            role="user",
            content="群聊消息1",
            created_at=1000,
        )
        gm2 = await msg_store.append_message(
            group_id="600",
            user_id="2",
            sender_name="B",
            role="user",
            content="群聊消息2",
            created_at=1005,
        )
        await db.execute(
            """
            INSERT INTO episodes (
                session_key, episode_id, start_msg_id, end_msg_id,
                started_at, ended_at, open_reason, continuity_probability
            ) VALUES ('group:600', 1, ?, ?, 1000.0, 1005.0, 'migrated', NULL)
            """,
            (gm1, gm2),
        )

        pm1 = await msg_store.append_message(
            group_id=None,
            user_id="800",
            sender_name="Alice",
            role="user",
            content="私聊消息1",
            created_at=2000,
        )
        pm2 = await msg_store.append_message(
            group_id=None,
            user_id="99",
            sender_name="Spectra",
            role="assistant",
            content="私聊回复1",
            created_at=2005,
        )
        await db.execute(
            """
            INSERT INTO sessions (
                session_key, episode_id, episode_start_id, window_start_id,
                last_message_at, last_extracted_id, profile_snapshot, updated_at
            ) VALUES ('private:800', 1, ?, ?, 2005, 0, '', 2005)
            """,
            (pm1, pm1),
        )
        await db.execute(
            """
            INSERT INTO episodes (
                session_key, episode_id, start_msg_id, end_msg_id,
                started_at, ended_at, open_reason, continuity_probability
            ) VALUES ('private:800', 1, ?, ?, 2000.0, 2005.0, 'initial', NULL)
            """,
            (pm1, pm2),
        )

        app = create_webui_app(
            WebUIConfig(auth_token=""),
            config_path=cfg_path,
            message_store=msg_store,
            session_store=sess_store,
        )
        try:
            client = app.test_client()

            # Group full-page and incremental both return episodes == []
            g_full = await client.get("/api/chats/group:600/messages")
            assert g_full.status_code == 200
            assert (await g_full.get_json())["episodes"] == []

            g_inc = await client.get(
                f"/api/chats/group:600/messages?after_id={gm1}&since_msg_id={gm1}"
            )
            assert g_inc.status_code == 200
            assert (await g_inc.get_json())["episodes"] == []

            # Private full-page and incremental still return episodes
            p_full = await client.get("/api/chats/private:800/messages")
            assert p_full.status_code == 200
            p_full_body = await p_full.get_json()
            assert len(p_full_body["episodes"]) == 1
            assert p_full_body["episodes"][0]["start_msg_id"] == pm1
            assert p_full_body["episodes"][0]["end_msg_id"] == pm2

            p_inc = await client.get(
                f"/api/chats/private:800/messages?after_id={pm1}&since_msg_id={pm1}"
            )
            assert p_inc.status_code == 200
            p_inc_body = await p_inc.get_json()
            assert len(p_inc_body["episodes"]) == 1
            assert p_inc_body["episodes"][0]["end_msg_id"] == pm2
        finally:
            await app.config["_close_owned_persona_store"]()
    finally:
        await db.close()


def test_frontend_group_episode_skip_and_pr60_polish_contracts() -> None:
    js = (_REPO_ROOT / "spectra/static/webui.js").read_text(encoding="utf-8")
    css = (_REPO_ROOT / "spectra/static/webui.css").read_text(encoding="utf-8")

    # Security hygiene
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "res.json("):
        assert forbidden not in js

    # 1) Toast z-index > modal backdrop z-index (1200)
    toast_m = re.search(r"\.toast-container\s*\{[^}]*z-index:\s*(\d+)\s*;", css)
    modal_m = re.search(r"\.mc-modal-backdrop\s*\{[^}]*z-index:\s*(\d+)\s*;", css)
    assert toast_m is not None and modal_m is not None
    assert int(toast_m.group(1)) == 1300
    assert int(toast_m.group(1)) > int(modal_m.group(1))

    # 2) ArrowUp/ArrowDown guard includes isContentEditable
    arrow_idx = js.index('(ev.key === "ArrowUp" || ev.key === "ArrowDown")')
    arrow_block = js[arrow_idx : arrow_idx + 700]
    assert "isContentEditable" in arrow_block

    # 3) selectChatSession bumps chatBgReqSeq & loadChatBgCalls checks active session
    sel_idx = js.index("function selectChatSession(sessionKey)")
    sel_block = js[sel_idx : sel_idx + 900]
    assert "state.chatBgReqSeq += 1" in sel_block

    bg_idx = js.index("async function loadChatBgCalls()")
    bg_block = js[bg_idx : bg_idx + 1100]
    assert (
        "reqSeq !== state.chatBgReqSeq || state.chatActiveSessionKey !== sk" in bg_block
    )
    assert (
        "reqSeq === state.chatBgReqSeq && state.chatActiveSessionKey === sk" in bg_block
    )

    # 4) renderChatStream skips buildChatEpisodeGroups for group: sessions
    render_idx = js.index("function renderChatStream()")
    render_block = js[render_idx : render_idx + 1600]
    assert (
        'String(state.chatActiveSessionKey || "").startsWith("group:")' in render_block
    )
    assert "buildChatEpisodeGroups(filtered)" in render_block
