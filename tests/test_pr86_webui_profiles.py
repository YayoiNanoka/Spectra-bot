"""Tests for PR #86: WebUI chatroom profile drawer/popover and memories group views."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from spectra.config import (
    AccessConfig,
    AppConfig,
    MemoryConfig,
    WebUIConfig,
    save_config,
)
from spectra.db import Database
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.webui import create_webui_app


async def _seed_stores(
    tmp_path: Path,
    *,
    owner_qq: str = "",
) -> tuple[Database, MemoryStore, MessageStore, Path]:
    db = Database(tmp_path / "spectra.db")
    await db.connect()
    try:
        mem_store = MemoryStore(db, MemoryConfig())
        await mem_store.init()
        msg_store = MessageStore(db)
        await msg_store.init()
        cfg_path = tmp_path / "config.json"
        cfg = AppConfig(
            access=AccessConfig(owner_qq=owner_qq),
        )
        save_config(cfg, cfg_path)
    except Exception:
        await db.close()
        raise
    return db, mem_store, msg_store, cfg_path


async def test_api_memories_available_groups_and_group_scoped_users(
    tmp_path: Path,
) -> None:
    db, mem_store, msg_store, cfg_path = await _seed_stores(
        tmp_path,
        owner_qq="10002",
    )
    try:
        # Group 10001: has profile + real messages + dry-run/recalled/assistant messages
        await mem_store.upsert_group_profile_summary(
            "10001",
            summary=(
                "【群定位与氛围】活跃技术闲聊群。\n"
                "【常聊话题】Python 与日常。\n"
                "【群内雷区与边界】禁止刷屏。\n"
                "【我的群内定位】自然插话的朋友。"
            ),
            last_source_msg_id=1,
            now=2000,
        )
        # Group 10002: profile-only group (no messages)
        await mem_store.upsert_group_profile_summary(
            "10002",
            summary="【群定位与氛围】安静的备份群。",
            last_source_msg_id=1,
            now=1500,
        )
        # Group 10003: messages-only group (no group_profiles row)
        await msg_store.append_message(
            group_id="10003",
            user_id="20001",
            sender_name="路人甲",
            role="user",
            content="刚建的新群测试发言",
            created_at=5000,
        )

        # Messages in group 10001
        await msg_store.append_message(
            group_id="10001",
            user_id="10001",
            sender_name="旧昵称",
            role="user",
            content="第一条发言",
            created_at=3000,
        )
        await msg_store.append_message(
            group_id="10001",
            user_id="10001",
            sender_name="阿明",
            role="user",
            content="第二条发言",
            created_at=4200,
        )
        # Unprofiled human speaker (also owner) in group 10001
        await msg_store.append_message(
            group_id="10001",
            user_id="10002",
            sender_name="群主小王",
            role="user",
            content="大家好呀",
            created_at=4500,
        )
        # Assistant message, dry-run message, recalled message should be ignored
        await msg_store.append_message(
            group_id="10001",
            user_id="99999",
            sender_name="Bot",
            role="assistant",
            content="机器人回复",
            created_at=4600,
        )
        await msg_store.append_message(
            group_id="10001",
            user_id="30001",
            sender_name="DryRunUser",
            role="user",
            content="静默测试消息",
            created_at=4700,
            is_dry_run=True,
        )
        recalled_id = await msg_store.append_message(
            group_id="10001",
            user_id="30002",
            sender_name="RecalledUser",
            role="user",
            content="已撤回消息",
            created_at=4800,
        )
        await db.execute(
            "UPDATE messages SET recalled = 1 WHERE id = ?", (recalled_id,)
        )

        # User profile with both brief_profile and private fields
        await mem_store.upsert_user_brief_profile(
            "10001",
            brief_profile=(
                "【称呼与性格】阿明，爽朗。\n"
                "【稳定兴趣】咖啡与代码。\n"
                "【跟我相处】常互开玩笑，很熟络。"
            ),
            add_aliases=["小明"],
            now=4300,
        )
        await mem_store.upsert_user_detailed_profile(
            "10001",
            detailed_profile="【称呼与基本底色】SECRET_DM_DETAIL_ONLY_PRIVATE",
            now=4300,
        )
        await mem_store.patch_user_profile(
            "10001",
            private_notes="SECRET_PRIVATE_NOTE_DO_NOT_LEAK",
            now=4300,
        )
        # User outside group 10001
        await mem_store.upsert_user_brief_profile(
            "88888",
            brief_profile="【称呼与性格】其他群成员。",
            now=4400,
        )

        app = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            memory_store=mem_store,
        )
        client = app.test_client()

        # 1. Unfiltered /api/memories keeps full user_profiles + available_groups
        resp_all = await client.get("/api/memories")
        assert resp_all.status_code == 200
        data_all = await resp_all.get_json()
        avail = data_all["available_groups"]
        assert [g["group_id"] for g in avail] == ["10003", "10001", "10002"]
        avail_map = {g["group_id"]: g for g in avail}
        assert avail_map["10003"]["msg_count"] == 1
        assert avail_map["10003"]["has_profile"] is False
        assert (
            avail_map["10001"]["msg_count"] == 4
        )  # 3 human + 1 assistant (excl dry_run & recalled)
        assert avail_map["10001"]["has_profile"] is True
        assert avail_map["10002"]["msg_count"] == 0
        assert avail_map["10002"]["has_profile"] is True

        all_users_map = {u["user_id"]: u for u in data_all["users"]}
        assert "10001" in all_users_map
        assert "88888" in all_users_map
        assert (
            "SECRET_DM_DETAIL_ONLY_PRIVATE"
            in all_users_map["10001"]["detailed_profile"]
        )

        # 2. Group-scoped /api/memories?group_id=10001
        resp_grp = await client.get("/api/memories?group_id=10001")
        assert resp_grp.status_code == 200
        data_grp = await resp_grp.get_json()
        grp_users = data_grp["users"]
        # Ordered by group_last_active_at DESC: 10002 (4500), then 10001 (4200)
        assert [u["user_id"] for u in grp_users] == ["10002", "10001"]

        u_owner = grp_users[0]
        assert u_owner["group_msg_count"] == 1
        assert u_owner["group_last_active_at"] == 4500
        assert u_owner["group_latest_name"] == "群主小王"
        assert u_owner["has_profile"] is False
        assert "detailed_profile" not in u_owner
        assert "private_notes" not in u_owner
        # Owner default affinity computed even without user_profiles row
        assert u_owner["affinity_score"] == 120
        assert u_owner["affinity_locked"] is True
        assert u_owner["affinity_tier"]
        assert u_owner["affinity_tier_label"]

        u_ming = grp_users[1]
        assert u_ming["group_msg_count"] == 2
        assert u_ming["group_last_active_at"] == 4200
        assert u_ming["group_latest_name"] == "阿明"
        assert u_ming["has_profile"] is True
        assert "【跟我相处】" in u_ming["brief_profile"]
        # Privacy red line: no detailed_profile or private_notes leaked
        assert "detailed_profile" not in u_ming
        assert "private_notes" not in u_ming

        # Side-channel check: searching private secret with group_id must NOT match
        resp_secret = await client.get(
            "/api/memories?group_id=10001&q=SECRET_DM_DETAIL_ONLY_PRIVATE"
        )
        assert resp_secret.status_code == 200
        data_secret = await resp_secret.get_json()
        assert data_secret["users"] == []
    finally:
        await db.close()


async def test_api_profiles_group_endpoint_auth_and_stats(tmp_path: Path) -> None:
    db, mem_store, msg_store, cfg_path = await _seed_stores(tmp_path)
    try:
        await mem_store.upsert_group_profile_summary(
            "55555",
            summary="【群定位与氛围】二次元交流群。",
            last_source_msg_id=1,
            now=2000,
        )
        await msg_store.append_message(
            group_id="55555",
            user_id="111",
            sender_name="小A",
            role="user",
            content="hello",
            created_at=2100,
        )
        await msg_store.append_message(
            group_id="55555",
            user_id="222",
            sender_name="小B",
            role="user",
            content="world",
            created_at=2200,
        )
        await msg_store.append_message(
            group_id="55555",
            user_id="999",
            sender_name="Bot",
            role="assistant",
            content="hi",
            created_at=2250,
        )
        await mem_store.upsert_user_brief_profile(
            "111",
            brief_profile="【称呼与性格】小A，热心。",
            now=2300,
        )

        app = create_webui_app(
            WebUIConfig(auth_token="secret-token-86"),
            config_path=cfg_path,
            memory_store=mem_store,
        )
        client = app.test_client()
        headers = {"Authorization": "Bearer secret-token-86"}

        # Unauthorized -> 401
        unauth = await client.get("/api/profiles/group/55555")
        assert unauth.status_code == 401

        # Normal group -> 200 with profile and member stats
        ok_resp = await client.get("/api/profiles/group/55555", headers=headers)
        assert ok_resp.status_code == 200
        payload = await ok_resp.get_json()
        assert payload["group_id"] == "55555"
        assert payload["profile"] is not None
        assert "【群定位与氛围】" in payload["profile"]["summary"]
        assert payload["member_total"] == 2
        assert payload["profiled_member_count"] == 1

        # Empty / unknown group -> 200 with profile=None
        empty_resp = await client.get("/api/profiles/group/999999", headers=headers)
        assert empty_resp.status_code == 200
        empty_data = await empty_resp.get_json()
        assert empty_data["group_id"] == "999999"
        assert empty_data["profile"] is None
        assert empty_data["member_total"] == 0
        assert empty_data["profiled_member_count"] == 0
    finally:
        await db.close()


async def test_api_profiles_user_endpoint_privacy_and_group_stats(
    tmp_path: Path,
) -> None:
    db, mem_store, msg_store, cfg_path = await _seed_stores(tmp_path)
    try:
        await mem_store.upsert_user_brief_profile(
            "77777",
            brief_profile="【称呼与性格】小七，爱猫。\n【跟我相处】经常分享猫猫图。",
            add_aliases=["猫奴小七"],
            now=3000,
        )
        await mem_store.upsert_user_detailed_profile(
            "77777",
            detailed_profile="【我跟他的相处默契】PRIVATE_ONLY_SECRET_TEXT",
            now=3000,
        )
        await mem_store.patch_user_profile(
            "77777",
            private_notes="LEGACY_PRIVATE_SECRET_NOTE",
            now=3000,
        )
        await msg_store.append_message(
            group_id="66666",
            user_id="77777",
            sender_name="小七本七",
            role="user",
            content="看我家猫",
            created_at=3100,
        )
        await msg_store.append_message(
            group_id="66666",
            user_id="77777",
            sender_name="小七本七",
            role="user",
            content="再来一张",
            created_at=3200,
        )

        app = create_webui_app(
            WebUIConfig(auth_token="secret-token-86"),
            config_path=cfg_path,
            memory_store=mem_store,
        )
        client = app.test_client()
        headers = {"Authorization": "Bearer secret-token-86"}

        # Unauthorized -> 401
        unauth = await client.get("/api/profiles/user/77777")
        assert unauth.status_code == 401

        # Default scope=group MUST NOT leak detailed_profile or private_notes
        grp_resp = await client.get(
            "/api/profiles/user/77777?group_id=66666",
            headers=headers,
        )
        assert grp_resp.status_code == 200
        grp_data = await grp_resp.get_json()
        assert grp_data["user_id"] == "77777"
        assert grp_data["has_profile"] is True
        assert "【跟我相处】" in grp_data["brief_profile"]
        assert grp_data["aliases"] == ["猫奴小七"]
        assert grp_data["group_msg_count"] == 2
        assert grp_data["group_last_active_at"] == 3200
        assert grp_data["group_latest_name"] == "小七本七"
        assert "affinity_score" in grp_data
        assert "affinity_tier_label" in grp_data
        assert "detailed_profile" not in grp_data
        assert "private_notes" not in grp_data

        # scope=private returns detailed_profile
        priv_resp = await client.get(
            "/api/profiles/user/77777?scope=private",
            headers=headers,
        )
        assert priv_resp.status_code == 200
        priv_data = await priv_resp.get_json()
        assert "PRIVATE_ONLY_SECRET_TEXT" in priv_data["detailed_profile"]
        assert "【跟我相处】" in priv_data["brief_profile"]

        # Invalid scope -> 400
        bad_scope = await client.get(
            "/api/profiles/user/77777?scope=invalid",
            headers=headers,
        )
        assert bad_scope.status_code == 400

        # Unprofiled user -> 200 with has_profile=False and default affinity
        new_resp = await client.get(
            "/api/profiles/user/88888?scope=group&group_id=66666",
            headers=headers,
        )
        assert new_resp.status_code == 200
        new_data = await new_resp.get_json()
        assert new_data["user_id"] == "88888"
        assert new_data["has_profile"] is False
        assert new_data["brief_profile"] == ""
        assert new_data["group_msg_count"] == 0
        assert new_data["affinity_score"] == 20
        assert "detailed_profile" not in new_data
        assert "private_notes" not in new_data
    finally:
        await db.close()


async def test_webui_static_assets_pr86_elements_and_js_syntax(
    tmp_path: Path,
) -> None:
    app = create_webui_app(WebUIConfig(), config_path=tmp_path / "config.json")
    client = app.test_client()

    html = await (await client.get("/")).get_data(as_text=True)
    assert 'id="btn-chat-profile"' in html
    assert 'id="chat-drawer-title"' in html
    assert 'id="memory-group-pills"' in html
    assert 'id="chat-member-popover"' in html

    js = await (await client.get("/static/webui.js")).get_data(as_text=True)
    for token in (
        "renderStructuredProfile",
        "openChatProfileDrawer",
        "openChatMemberPopover",
        "renderMemoryGroupPills",
        "jumpToMemories",
        "/api/profiles/group/",
        "/api/profiles/user/",
    ):
        assert token in js

    css = await (await client.get("/static/webui.css")).get_data(as_text=True)
    for token in (
        ".profile-slot-card.is-relationship",
        ".chat-member-popover",
        ".memory-group-pills",
        ".memory-member-rel-badge",
    ):
        assert token in css


def test_webui_js_syntax_check() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        return
    js_path = Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    proc = subprocess.run(
        [node_bin, "--check", str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
