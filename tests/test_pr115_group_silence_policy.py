"""Tests for PR #115: 3-mode session silence policy and WebUI panel."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from spectra.bot import SpectraBot, _DirectorGroupState
from spectra.config import (
    HOT_RELOAD_ACCESS_FIELDS,
    AccessConfig,
    AppConfig,
    config_change_requires_restart,
    load_config,
    save_config,
)
from spectra.consolidation import ClosedEpisode, ConsolidationResult, MemoryConsolidator
from spectra.db import Database
from spectra.diary import DiaryManager, DiaryStore
from spectra.memory import MemoryStore
from spectra.messages import MessageRecord, MessageStore
from spectra.napcat import NapCatAdapter
from spectra.personas import PersonaStore
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.sessions import SessionStore
from spectra.webui import create_webui_app

# ---------------------------------------------------------------------------
# 1. Config: HOT_RELOAD_ACCESS_FIELDS & AccessConfig helpers
# ---------------------------------------------------------------------------


def test_hot_reload_access_fields_cover_all_policy_fields_without_restart() -> None:
    expected = {
        "owner_qq",
        "owner_name",
        "owner_aliases",
        "admin_users",
        "ignored_users",
        "group_mode",
        "group_blacklist",
        "group_whitelist",
        "private_mode",
        "private_blacklist",
        "private_whitelist",
    }
    assert expected.issubset(HOT_RELOAD_ACCESS_FIELDS)

    before = AppConfig()
    after = AppConfig(
        access=AccessConfig(
            owner_qq="900001",
            owner_name="测试主人",
            owner_aliases=["主人别名"],
            admin_users=["900002"],
            ignored_users=["2854196310", "900099"],
            group_mode="whitelist",
            group_blacklist=["100001"],
            group_whitelist=["100002"],
            private_mode="whitelist",
            private_blacklist=["200001"],
            private_whitelist=["200002"],
        )
    )
    assert config_change_requires_restart(before, after) is False


def test_access_config_session_allowed_and_set_session_disabled() -> None:
    # Blacklist mode
    acc = AccessConfig(
        owner_qq="900001",
        admin_users=["900002"],
        ignored_users=["900099"],
        group_mode="blacklist",
        group_blacklist=["100001"],
        private_mode="blacklist",
        private_blacklist=["200001"],
    )
    assert acc.is_session_allowed("group:100001") is False
    assert acc.is_session_allowed("group:100002") is True
    assert acc.is_session_allowed("private:200001") is False
    assert acc.is_session_allowed("private:200002") is True
    assert acc.is_session_allowed("private:900001") is True
    assert acc.is_session_allowed("private:900002") is True
    assert acc.is_session_allowed("private:900099") is False
    assert acc.is_session_allowed("invalid_key") is False

    # Disable & re-enable in blacklist mode (dedupe + order preserved)
    acc.set_session_disabled("group:100002", True)
    acc.set_session_disabled("group:100002", True)
    assert acc.group_blacklist == ["100001", "100002"]
    assert acc.is_session_allowed("group:100002") is False

    acc.set_session_disabled("group:100001", False)
    assert acc.group_blacklist == ["100002"]
    assert acc.is_session_allowed("group:100001") is True

    acc.set_session_disabled("private:200002", True)
    assert "200002" in acc.private_blacklist
    assert acc.is_session_allowed("private:200002") is False
    acc.set_session_disabled("private:200002", False)
    assert "200002" not in acc.private_blacklist
    assert acc.is_session_allowed("private:200002") is True

    # Owner cannot be disabled
    with pytest.raises(ValueError, match="主人账号不可彻底停用"):
        acc.set_session_disabled("private:900001", True)

    # Whitelist mode
    wl = AccessConfig(
        owner_qq="900001",
        group_mode="whitelist",
        group_whitelist=["100010"],
        private_mode="whitelist",
        private_whitelist=["200010"],
    )
    assert wl.is_session_allowed("group:100010") is True
    assert wl.is_session_allowed("group:100011") is False
    assert wl.is_session_allowed("private:900001") is True
    assert wl.is_session_allowed("private:200010") is True
    assert wl.is_session_allowed("private:200011") is False

    wl.set_session_disabled("group:100010", True)
    assert wl.group_whitelist == []
    assert wl.is_session_allowed("group:100010") is False

    wl.set_session_disabled("group:100011", False)
    wl.set_session_disabled("group:100011", False)
    assert wl.group_whitelist == ["100011"]
    assert wl.is_session_allowed("group:100011") is True

    wl.set_session_disabled("private:200010", True)
    assert wl.private_whitelist == []
    wl.set_session_disabled("private:200011", False)
    assert wl.private_whitelist == ["200011"]

    with pytest.raises(ValueError):
        wl.set_session_disabled("badkey", True)


# ---------------------------------------------------------------------------
# 2. NapCat: 0-storage/0-vision/0-callback on disabled sessions + list_groups
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_napcat_disabled_group_and_private_drop_all_events(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "napcat_silence.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        cfg = AppConfig(
            access=AccessConfig(
                group_mode="blacklist",
                group_blacklist=["100001"],
                private_mode="blacklist",
                private_blacklist=["200001"],
            )
        )
        msg_called = 0
        poke_called = 0
        recall_called = 0
        vision_called = 0

        async def _on_msg(_m: Any) -> None:
            nonlocal msg_called
            msg_called += 1

        async def _on_poke(_p: Any) -> None:
            nonlocal poke_called
            poke_called += 1

        async def _on_recall(_r: Any) -> None:
            nonlocal recall_called
            recall_called += 1

        class _FakeCaptioner:
            async def caption(self, *_a: Any, **_kw: Any) -> Any:
                nonlocal vision_called
                vision_called += 1
                raise AssertionError("Vision must not be called for disabled session")

        adapter = NapCatAdapter(
            cfg,
            msg_store,
            captioner=_FakeCaptioner(),  # type: ignore[arg-type]
            on_message=_on_msg,
            on_poke=_on_poke,
            on_group_recall=_on_recall,
        )

        # Disabled group message (with image segment)
        res_grp = await adapter.handle_event(
            {
                "self_id": 800000,
                "user_id": 200002,
                "group_id": 100001,
                "message_type": "group",
                "message_id": "m-1",
                "message": [
                    {"type": "text", "data": {"text": "hello"}},
                    {
                        "type": "image",
                        "data": {"url": "https://example.invalid/a.png"},
                    },
                ],
                "sender": {"nickname": "Tester"},
            }
        )
        assert res_grp is None

        # Disabled private message
        res_priv = await adapter.handle_event(
            {
                "self_id": 800000,
                "user_id": 200001,
                "message_type": "private",
                "message_id": "m-2",
                "message": [{"type": "text", "data": {"text": "hi"}}],
                "sender": {"nickname": "BlockedUser"},
            }
        )
        assert res_priv is None

        # Disabled group poke
        res_poke = await adapter.handle_poke_event(
            {
                "post_type": "notice",
                "notice_type": "notify",
                "sub_type": "poke",
                "self_id": 800000,
                "group_id": 100001,
                "user_id": 200002,
                "target_id": 800000,
            }
        )
        assert res_poke is None

        # Disabled group recall
        res_recall = await adapter.handle_group_recall_event(
            {
                "post_type": "notice",
                "notice_type": "group_recall",
                "self_id": 800000,
                "group_id": 100001,
                "user_id": 200002,
                "operator_id": 200002,
                "message_id": "m-1",
            }
        )
        assert res_recall is None

        # Disabled group ban
        res_ban = await adapter.handle_group_ban_event(
            {
                "post_type": "notice",
                "notice_type": "group_ban",
                "sub_type": "ban",
                "self_id": 800000,
                "group_id": 100001,
                "user_id": 800000,
                "operator_id": 200002,
                "duration": 60,
            }
        )
        assert res_ban is None

        assert msg_called == 0
        assert poke_called == 0
        assert recall_called == 0
        assert vision_called == 0
        assert await msg_store.list_chat_sessions(chat_type="all") == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_napcat_list_groups_cache_and_fallback(tmp_path: Path) -> None:
    db = Database(tmp_path / "napcat_groups.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        now = [1000.0]
        calls = 0
        should_fail = False

        adapter = NapCatAdapter(
            AppConfig(),
            msg_store,
            wall_clock_fn=lambda: now[0],
        )

        async def _fake_call_action(action: str, **_kwargs: Any) -> Any:
            nonlocal calls
            assert action == "get_group_list"
            calls += 1
            if should_fail:
                raise RuntimeError("offline")
            return [
                {"group_id": 100001, "group_name": "测试群A"},
                {"group_id": "100002", "group_name": "测试群B"},
                {"group_id": 100001, "group_name": "重复群A"},
                {"group_id": 0, "group_name": "无效群"},
            ]

        adapter._call_action = _fake_call_action  # type: ignore[method-assign]

        first = await adapter.list_groups()
        assert first == [
            {"group_id": "100001", "group_name": "测试群A"},
            {"group_id": "100002", "group_name": "测试群B"},
        ]
        assert calls == 1
        assert adapter._group_name_cache["100001"] == "测试群A"
        assert adapter._group_name_cache["100002"] == "测试群B"

        # Within 60s TTL -> served from cache
        now[0] = 1030.0
        second = await adapter.list_groups()
        assert second == first
        assert calls == 1

        # After 60s TTL -> re-fetch; on failure returns [] safely
        now[0] = 1065.0
        should_fail = True
        third = await adapter.list_groups()
        assert third == []
        assert calls == 2
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Background tasks skip disabled sessions (diary, profile_synthesis, consolidation)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_diary_skips_disabled_group_and_private_sessions(tmp_path: Path) -> None:
    db = Database(tmp_path / "diary_silence.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        persona_store = PersonaStore(db)
        await persona_store.init()
        cfg = AppConfig(
            access=AccessConfig(
                owner_qq="900001",
                group_mode="blacklist",
                group_blacklist=["100001"],
                private_mode="blacklist",
                private_blacklist=["200001"],
            )
        )
        cfg.diary.min_user_messages = 1
        cfg.diary.jev_worth_threshold = 0.0
        diary_store = DiaryStore(db, cfg)
        await diary_store.init()

        # Timestamp inside 2026-05-01 (Asia/Shanghai)
        ts = 1777615200  # 2026-05-01 14:00:00+08:00
        # Disabled group 100001
        await msg_store.append_message(
            group_id="100001",
            user_id="200002",
            role="user",
            sender_name="Alice",
            content="这条禁用群消息不应进入日记",
            created_at=ts,
        )
        # Disabled private 200001
        await msg_store.append_message(
            group_id=None,
            user_id="200001",
            role="user",
            sender_name="Blocked",
            content="这条禁用私聊消息不应进入日记",
            created_at=ts + 10,
        )
        # Allowed group 100002
        await msg_store.append_message(
            group_id="100002",
            user_id="200003",
            role="user",
            sender_name="Bob",
            content="今天天气真好，测试日记生成",
            created_at=ts + 20,
        )

        seen_sessions: list[str] = []

        class _FakeResp:
            def __init__(self, text: str) -> None:
                self.text = text
                self.content = text

        class _FakeLLM:
            async def complete(
                self,
                messages: list[dict[str, Any]],
                **_kw: Any,
            ) -> _FakeResp:
                body = json.dumps(messages, ensure_ascii=False)
                if "group:100001" in body or "禁用群" in body:
                    seen_sessions.append("group:100001")
                if "private:200001" in body or "禁用私聊" in body:
                    seen_sessions.append("private:200001")
                if "group:100002" in body or "测试日记生成" in body:
                    seen_sessions.append("group:100002")
                if "public_diary" in body:
                    return _FakeResp(
                        json.dumps(
                            {
                                "title": "平静一天",
                                "mood": "开心",
                                "tier": "normal",
                                "public_diary": "今天在允许的群里聊得很开心。",
                                "private_diary": "私密日记内容。",
                                "owner_brief": "早安主人。",
                            },
                            ensure_ascii=False,
                        )
                    )
                return _FakeResp(
                    json.dumps(
                        {
                            "mood": "轻松",
                            "summary": "聊了天气。",
                            "highlights": ["天气好"],
                            "unspoken_thought": "",
                            "owner_watch_item": "",
                        },
                        ensure_ascii=False,
                    )
                )

        manager = DiaryManager(
            db,
            cfg,
            diary_store=diary_store,
            message_store=msg_store,
            persona_store=persona_store,
            llm_client=_FakeLLM(),  # type: ignore[arg-type]
        )
        rec, is_empty = await manager._generate_for_date_with_status_body(
            "2026-05-01", force=True
        )
        assert is_empty is False
        assert rec is not None
        assert "group:100001" not in seen_sessions
        assert "private:200001" not in seen_sessions
        session_notes = await diary_store.get_session_diaries("2026-05-01")
        assert [n.session_key for n in session_notes] == ["group:100002"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_profile_synthesis_skips_disabled_sessions(tmp_path: Path) -> None:
    db = Database(tmp_path / "profile_silence.db")
    await db.connect()
    try:
        cfg = AppConfig(
            access=AccessConfig(
                group_mode="blacklist",
                group_blacklist=["100001"],
                private_mode="blacklist",
                private_blacklist=["200001"],
            )
        )
        msg_store = MessageStore(db)
        await msg_store.init()
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()
        await mem_store.add_profile_observation(
            "group",
            group_id="100001",
            note="禁用群观察",
        )
        await mem_store.add_profile_observation(
            "user_private",
            user_id="200001",
            note="禁用私聊观察",
        )

        llm_calls = 0

        class _FailLLM:
            async def generate_json(self, *_a: Any, **_kw: Any) -> str:
                nonlocal llm_calls
                llm_calls += 1
                raise AssertionError("LLM must not be called for disabled sessions")

        synth = ProfileSynthesisManager(
            config=cfg,
            message_store=msg_store,
            memory_store=mem_store,
            llm_client=_FailLLM(),  # type: ignore[arg-type]
        )
        report = await synth.run_once(force=True)
        assert report.groups_evaluated == 0
        assert report.private_users_evaluated == 0
        assert llm_calls == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_consolidation_skips_disabled_episode_and_topic(tmp_path: Path) -> None:
    db = Database(tmp_path / "consol_silence.db")
    await db.connect()
    try:
        cfg = AppConfig(
            access=AccessConfig(
                group_mode="blacklist",
                group_blacklist=["100001"],
            )
        )
        msg_store = MessageStore(db)
        await msg_store.init()
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()
        sess_store = SessionStore(db, msg_store, cfg.session)
        await sess_store.init()
        llm_calls = 0

        class _FailLLM:
            async def generate_json(self, *_a: Any, **_kw: Any) -> str:
                nonlocal llm_calls
                llm_calls += 1
                raise AssertionError("LLM must not be called for disabled session")

        consolidator = MemoryConsolidator(
            config=cfg,
            message_store=msg_store,
            session_store=sess_store,
            memory_store=mem_store,
            llm_client=_FailLLM(),  # type: ignore[arg-type]
        )

        ep = ClosedEpisode(
            session_key="group:100001",
            group_id="100001",
            user_id="",
            episode_id=1,
            start_msg_id=1,
            end_msg_id=10,
            closed_at=1000,
        )
        res_ep = await consolidator.consolidate_episode(ep)
        assert res_ep == ConsolidationResult(
            session_key="group:100001",
            episode_id=1,
            group_profile_updated=False,
            user_profiles_updated=0,
            memories_added=0,
            memories_reinforced=0,
            memories_superseded=0,
            jargon_upserted=0,
        )

        @dataclass
        class _FakeTopic:
            id: int
            session_key: str
            title: str = "测试话题"
            summary: str = ""
            end_reason: str = "expired"
            ended_at: int = 1000

        done_called = False

        async def _on_done(_tid: int) -> None:
            nonlocal done_called
            done_called = True

        fake_rec = MessageRecord(
            id=1,
            group_id="100001",
            user_id="200002",
            role="user",
            sender_name="Alice",
            content="hello",
            created_at=1000,
        )
        res_topic = await consolidator.consolidate_topic(
            _FakeTopic(id=7, session_key="group:100001"),
            [fake_rec],
            on_done=_on_done,
        )
        assert res_topic == ConsolidationResult(
            session_key="group:100001",
            episode_id=7,
            group_profile_updated=False,
            user_profiles_updated=0,
            memories_added=0,
            memories_reinforced=0,
            memories_superseded=0,
            jargon_upserted=0,
        )
        assert done_called is False
        assert llm_calls == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Bot.reload_config clears runtime state for newly disabled groups
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bot_reload_config_clears_runtime_state_for_newly_disabled_group() -> (
    None
):
    cfg = AppConfig(
        access=AccessConfig(
            group_mode="blacklist",
            group_blacklist=[],
        )
    )
    bot = SpectraBot(cfg)

    cleared_gids: list[str | None] = []

    class _FakeGate:
        def clear_group_runtime_state(
            self,
            group_id: str | None = None,
            *,
            exclude_groups: set[str] | None = None,
        ) -> None:
            cleared_gids.append(group_id)

    bot._gate = _FakeGate()  # type: ignore[assignment]
    bot._director_queues["100001"] = []
    bot._pending_group_idle_reset["100001"] = "idle"

    wait_timer = asyncio.create_task(asyncio.sleep(60))
    worker_task = asyncio.create_task(asyncio.sleep(60))
    bot._director_states["100001"] = _DirectorGroupState(held_wait_timer=wait_timer)
    bot._director_workers["100001"] = worker_task

    new_cfg = cfg.model_copy(deep=True)
    new_cfg.access.group_blacklist = ["100001"]
    await bot.apply_hot_config(new_cfg)

    await asyncio.sleep(0)

    assert bot._config.access.is_group_allowed("100001") is False
    assert "100001" in cleared_gids
    assert "100001" not in bot._director_queues
    assert "100001" not in bot._director_states
    assert "100001" not in bot._director_workers
    assert "100001" not in bot._pending_group_idle_reset
    assert wait_timer.cancelled()
    assert worker_task.cancelled()


# ---------------------------------------------------------------------------
# 5. WebUI API: /api/sessions/policies, /api/sessions/policy, /api/chats
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_webui_session_policies_and_three_mode_switching(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "webui_pr115.db"
    cfg = AppConfig(
        db={"path": db_path},
        access=AccessConfig(
            owner_qq="900001",
            owner_name="主人测试",
            admin_users=["900002"],
            group_mode="blacklist",
            group_blacklist=["100002"],
        ),
    )
    cfg.webui.auth_token = "tok-pr115"
    cfg.napcat.dry_run = False
    cfg.napcat.dry_run_overrides = {"group:100003": True}
    save_config(cfg, cfg_path)

    db = Database(db_path)
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        persona_store = PersonaStore(db)
        await persona_store.init()
        await persona_store.set_binding("group", "100001", "default")

        await msg_store.append_message(
            group_id="100001",
            user_id="200001",
            role="user",
            sender_name="MemberA",
            content="hello",
            created_at=1000,
        )
        await msg_store.append_message(
            group_id=None,
            user_id="900001",
            role="user",
            sender_name="主人测试",
            content="hi",
            created_at=1010,
        )
        await msg_store.append_message(
            group_id=None,
            user_id="200005",
            role="user",
            sender_name="FriendFive",
            content="yo",
            created_at=1020,
        )

        class _FakeAdapter:
            def __init__(self) -> None:
                self._group_name_cache = {"100001": "活跃群1", "100002": "停用群2"}
                self._user_name_cache: dict[str, str] = {}

            async def list_groups(self) -> list[dict[str, str]]:
                return [
                    {"group_id": "100001", "group_name": "活跃群1"},
                    {"group_id": "100004", "group_name": "新加入群4"},
                ]

        reloaded_configs: list[AppConfig] = []

        async def _on_saved(updated: AppConfig) -> None:
            reloaded_configs.append(updated)

        app = create_webui_app(
            cfg.webui,
            config_path=cfg_path,
            adapter=_FakeAdapter(),  # type: ignore[arg-type]
            message_store=msg_store,
            persona_store=persona_store,
            on_config_saved=_on_saved,
        )
        headers = {
            "Authorization": "Bearer tok-pr115",
            "Origin": "http://localhost",
            "Sec-Fetch-Site": "same-origin",
        }

        async with app.test_client() as client:
            # 1) GET /api/sessions/policies
            resp = await client.get("/api/sessions/policies", headers=headers)
            assert resp.status_code == 200
            data = await resp.get_json()
            assert data["ok"] is True
            assert data["global"] == {
                "dry_run": False,
                "group_mode": "blacklist",
                "private_mode": "blacklist",
            }
            by_key = {s["session_key"]: s for s in data["sessions"]}
            assert by_key["group:100001"]["mode"] == "live"
            assert by_key["group:100001"]["joined_live"] is True
            assert by_key["group:100001"]["persona_id"] == "default"
            assert by_key["group:100002"]["mode"] == "disabled"
            assert by_key["group:100003"]["mode"] == "dry_run"
            assert by_key["group:100004"]["mode"] == "live"
            assert by_key["group:100004"]["display_name"] == "新加入群4"
            assert by_key["private:900001"]["is_owner"] is True
            assert by_key["private:900001"]["can_disable"] is False
            assert by_key["private:200005"]["can_disable"] is True

            # Groups must appear before private chats
            kinds = [s["kind"] for s in data["sessions"]]
            first_private = kinds.index("private")
            assert all(k == "private" for k in kinds[first_private:])

            # 2) POST /api/sessions/policy: switch group:100001 -> disabled
            r_dis = await client.post(
                "/api/sessions/policy",
                headers=headers,
                json={"session_key": "group:100001", "mode": "disabled"},
            )
            assert r_dis.status_code == 200
            d_dis = await r_dis.get_json()
            assert d_dis["mode"] == "disabled"
            assert d_dis["disabled"] is True
            assert d_dis["hot_reloaded"] is True
            assert d_dis["restart_required"] is False
            assert len(reloaded_configs) == 1
            persisted = load_config(cfg_path)
            assert "100001" in persisted.access.group_blacklist

            # GET /api/chats reflects mode & disabled
            r_chats = await client.get("/api/chats", headers=headers)
            assert r_chats.status_code == 200
            chats_by_key = {
                s["session_key"]: s for s in (await r_chats.get_json())["sessions"]
            }
            assert chats_by_key["group:100001"]["mode"] == "disabled"
            assert chats_by_key["group:100001"]["disabled"] is True
            assert chats_by_key["private:900001"]["is_owner"] is True
            assert chats_by_key["private:900001"]["can_disable"] is False

            # 3) Switch group:100001 -> dry_run (global dry_run=False -> override True)
            r_dry = await client.post(
                "/api/sessions/policy",
                headers=headers,
                json={"session_key": "group:100001", "mode": "dry_run"},
            )
            assert r_dry.status_code == 200
            d_dry = await r_dry.get_json()
            assert d_dry["mode"] == "dry_run"
            assert d_dry["disabled"] is False
            assert d_dry["dry_run_override"] is True
            persisted = load_config(cfg_path)
            assert "100001" not in persisted.access.group_blacklist
            assert persisted.napcat.dry_run_overrides["group:100001"] is True

            # 4) Switch group:100001 -> live (global dry_run=False -> override cleaned!)
            r_live = await client.post(
                "/api/sessions/policy",
                headers=headers,
                json={"session_key": "group:100001", "mode": "live"},
            )
            assert r_live.status_code == 200
            d_live = await r_live.get_json()
            assert d_live["mode"] == "live"
            assert d_live["dry_run_override"] is None
            persisted = load_config(cfg_path)
            assert "group:100001" not in persisted.napcat.dry_run_overrides

            # 5) Owner protection -> 422
            r_owner = await client.post(
                "/api/sessions/policy",
                headers=headers,
                json={"session_key": "private:900001", "mode": "disabled"},
            )
            assert r_owner.status_code == 422

            # 6) Admin protection -> 422
            r_admin = await client.post(
                "/api/sessions/policy",
                headers=headers,
                json={"session_key": "private:900002", "mode": "disabled"},
            )
            assert r_admin.status_code == 422

            # 7) Invalid session_key / mode -> 400
            r_bad_sk = await client.post(
                "/api/sessions/policy",
                headers=headers,
                json={"session_key": "bad", "mode": "live"},
            )
            assert r_bad_sk.status_code == 400
            r_bad_mode = await client.post(
                "/api/sessions/policy",
                headers=headers,
                json={"session_key": "group:100001", "mode": "unknown"},
            )
            assert r_bad_mode.status_code == 400

            # 8) Replay run_id rejected -> 403 (query & body)
            r_rep_q = await client.post(
                "/api/sessions/policy?run_id=replay_001",
                headers=headers,
                json={"session_key": "group:100001", "mode": "disabled"},
            )
            assert r_rep_q.status_code == 403
            r_rep_b = await client.post(
                "/api/sessions/policy",
                headers=headers,
                json={
                    "session_key": "group:100001",
                    "mode": "disabled",
                    "run_id": "replay_001",
                },
            )
            assert r_rep_b.status_code == 403
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Frontend static contracts & Node ESM unit tests
# ---------------------------------------------------------------------------


def test_webui_pr115_static_contracts_and_zero_innerhtml() -> None:
    static_dir = Path(__file__).resolve().parent.parent / "spectra" / "static"
    html_text = (static_dir / "webui.html").read_text(encoding="utf-8")
    css_text = (static_dir / "webui.css").read_text(encoding="utf-8")
    js_text = (static_dir / "webui.js").read_text(encoding="utf-8")

    # Zero innerHTML / outerHTML / insertAdjacentHTML
    assert "innerHTML" not in js_text
    assert "outerHTML" not in js_text
    assert "insertAdjacentHTML" not in js_text

    # Required DOM elements & reserved slot
    assert 'id="chat-session-mode-control"' in html_text
    assert 'id="btn-session-policy-modal"' in html_text
    assert 'id="session-policy-modal"' in html_text
    assert 'id="session-policy-search"' in html_text
    assert 'id="session-policy-filter-tabs"' in html_text
    assert "policy-model-slot" in js_text
    assert ".chat-mini-badge.is-disabled" in css_text
    assert ".session-mode-segmented" in css_text


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_webui_js_pr115_node_esm_helpers() -> None:
    js_path = Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    check_proc = subprocess.run(
        ["node", "--check", str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_proc.returncode == 0, f"node --check failed: {check_proc.stderr}"

    script = f"""
import assert from "node:assert/strict";
import {{
  normalizeSessionPolicyMode,
  resolveChatSessionMode,
  applyGlobalDryRunToSessionItem,
  filterSessionPolicyItems,
}} from {json.dumps(js_path.as_uri())};

assert.equal(normalizeSessionPolicyMode("live"), "live");
assert.equal(normalizeSessionPolicyMode("DRY_RUN"), "dry_run");
assert.equal(normalizeSessionPolicyMode("disabled"), "disabled");
assert.equal(normalizeSessionPolicyMode("other"), "live");

assert.equal(
  resolveChatSessionMode({{ mode: "disabled", disabled: true }}),
  "disabled"
);
assert.equal(
  resolveChatSessionMode({{ mode: "dry_run", disabled: false }}),
  "dry_run"
);
assert.equal(
  resolveChatSessionMode({{ mode: "live", disabled: false }}),
  "live"
);

// Global Dry-Run toggle syncs non-disabled sessions and preserves disabled
const gLive = {{
  session_key: "group:100001",
  chat_type: "group",
  group_id: "100001",
  mode: "live",
  disabled: false,
}};
const gDisabled = {{
  session_key: "group:100002",
  chat_type: "group",
  group_id: "100002",
  mode: "disabled",
  disabled: true,
}};
const gOverrideLive = {{
  session_key: "group:100003",
  chat_type: "group",
  group_id: "100003",
  mode: "live",
  disabled: false,
}};
applyGlobalDryRunToSessionItem(gLive, {{
  dryRun: true,
  dryRunGroups: [],
  dryRunOverrides: {{ "group:100003": false }},
}});
applyGlobalDryRunToSessionItem(gDisabled, {{
  dryRun: true,
  dryRunGroups: [],
  dryRunOverrides: {{}},
}});
applyGlobalDryRunToSessionItem(gOverrideLive, {{
  dryRun: true,
  dryRunGroups: [],
  dryRunOverrides: {{ "group:100003": false }},
}});
assert.equal(gLive.mode, "dry_run");
assert.equal(gLive.is_dry_run, true);
assert.equal(gDisabled.mode, "disabled");
assert.equal(gDisabled.disabled, true);
assert.equal(gOverrideLive.mode, "live");
assert.equal(gOverrideLive.is_dry_run, false);

// Turning global Dry-Run OFF restores non-overridden group to live
applyGlobalDryRunToSessionItem(gLive, {{
  dryRun: false,
  dryRunGroups: [],
  dryRunOverrides: {{}},
}});
assert.equal(gLive.mode, "live");
assert.equal(gLive.is_dry_run, false);

const sample = [
  {{
    session_key: "group:100001",
    kind: "group",
    target_id: "100001",
    display_name: "Alpha群",
    mode: "live",
    persona_id: "p1",
  }},
  {{
    session_key: "group:100002",
    kind: "group",
    target_id: "100002",
    display_name: "Beta群",
    mode: "disabled",
    persona_id: null,
  }},
  {{
    session_key: "private:200001",
    kind: "private",
    target_id: "200001",
    display_name: "私聊好友",
    mode: "dry_run",
    persona_id: "p2",
  }},
];

assert.equal(filterSessionPolicyItems(sample, {{ filter: "all" }}).length, 3);
assert.equal(filterSessionPolicyItems(sample, {{ filter: "group" }}).length, 2);
assert.equal(filterSessionPolicyItems(sample, {{ filter: "private" }}).length, 1);
assert.deepEqual(
  filterSessionPolicyItems(sample, {{ filter: "disabled" }}).map(
    (x) => x.session_key
  ),
  ["group:100002"]
);
assert.deepEqual(
  filterSessionPolicyItems(sample, {{ filter: "all", query: "beta" }}).map(
    (x) => x.session_key
  ),
  ["group:100002"]
);
assert.deepEqual(
  filterSessionPolicyItems(sample, {{ filter: "all", query: "200001" }}).map(
    (x) => x.session_key
  ),
  ["private:200001"]
);
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node ESM test failed: {proc.stderr}\n{proc.stdout}"
