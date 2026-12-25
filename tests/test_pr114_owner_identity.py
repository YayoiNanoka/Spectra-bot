"""PR #114 tests: owner identity resolution, hot-reload, and [主人] propagation."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from spectra.bot import SpectraBot
from spectra.config import (
    HOT_RELOAD_ACCESS_FIELDS,
    AccessConfig,
    AppConfig,
    save_config,
)
from spectra.consolidation import MemoryConsolidator
from spectra.db import Database
from spectra.diary import DiaryManager, DiaryStore, build_hourly_digest
from spectra.llm import AgentResult, LLMResponse, TokenUsage
from spectra.memory import MemoryStore
from spectra.messages import MessageRecord, MessageStore
from spectra.owner_identity import (
    OwnerIdentity,
    OwnerIdentityCache,
    format_owner_identity_anchor,
    resolve_owner_identity,
)
from spectra.personas import PersonaStore
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.sessions import ClosedEpisode, SessionStore


class _FakeLLM:
    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[list[dict[str, Any]]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(messages)
        content = self._responses.pop(0) if self._responses else "{}"
        return LLMResponse(content=content, model="fake-model")

    async def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> AgentResult:
        self.calls.append(list(messages))
        content = self._responses.pop(0) if self._responses else "好的"
        return AgentResult(
            content=content,
            usage=TokenUsage(),
            steps=1,
            messages=list(messages),
        )


class _AsyncNicknameAdapter:
    def __init__(self, nickname: str | None = None, *, delay: float = 0.0) -> None:
        self._nickname = nickname
        self._delay = delay
        self.calls: list[str] = []

    async def get_user_nickname(self, user_id: str) -> str | None:
        self.calls.append(user_id)
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        return self._nickname


class _SyncNicknameAdapter:
    def __init__(self, nickname: str | None = None) -> None:
        self._nickname = nickname
        self.calls: list[str] = []

    def get_user_nickname(self, user_id: str) -> str | None:
        self.calls.append(user_id)
        return self._nickname


class _FailingAdapter:
    async def get_user_nickname(self, user_id: str) -> str | None:
        raise RuntimeError(f"napcat offline for {user_id}")


# ---------------------------------------------------------------------------
# 1. Config & Hot-Reload
# ---------------------------------------------------------------------------


def test_access_config_owner_fields_and_hot_reload_registry(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert cfg.access.owner_name == ""
    assert cfg.access.owner_aliases == []
    assert {"owner_qq", "owner_name", "owner_aliases"}.issubset(
        HOT_RELOAD_ACCESS_FIELDS
    )

    schema = AccessConfig.model_json_schema()
    props = schema["properties"]
    assert props["owner_name"]["title"] == "主人称呼 / 昵称"
    assert "QQ 昵称" in props["owner_name"]["description"]
    assert props["owner_aliases"]["title"] == "主人常用群昵称 / 别名"
    assert "owner_qq" in props["owner_aliases"]["description"]

    # config.example.json stays byte-for-byte synced with AppConfig()
    repo_root = Path(__file__).resolve().parent.parent
    example_path = repo_root / "config.example.json"
    regenerated = tmp_path / "config.example.json"
    save_config(AppConfig(), regenerated)
    assert example_path.read_text(encoding="utf-8") == regenerated.read_text(
        encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# 2. resolve_owner_identity 4-tier priority, alias collection & caching
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_owner_identity_four_tier_priority_and_aliases(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "owner_id.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()

        # Empty owner_qq -> empty identity
        empty = await resolve_owner_identity(AccessConfig(), db=db)
        assert empty == OwnerIdentity("", "", ())
        assert not empty.is_configured
        assert format_owner_identity_anchor(empty) == ""

        # Populate historical messages for owner 100001 (oldest -> newest)
        # Includes recalled, pure digits, bot name, and valid group nicknames.
        await msg_store.append_message(
            group_id="200001",
            user_id="100001",
            sender_name="老群名A",
            role="user",
            content="旧消息1",
            created_at=1000,
        )
        await msg_store.append_message(
            group_id="200002",
            user_id="100001",
            sender_name="阿明",
            role="user",
            content="最近有效消息",
            created_at=2000,
        )
        # Pure digit & bot name & recalled should be ignored
        await msg_store.append_message(
            group_id="200002",
            user_id="100001",
            sender_name="100001",
            role="user",
            content="纯数字名",
            created_at=2100,
        )
        await msg_store.append_message(
            group_id="200002",
            user_id="100001",
            sender_name="Spectra",
            role="user",
            content="撞机器人名",
            created_at=2200,
        )
        rec_id = await msg_store.append_message(
            group_id="200002",
            user_id="100001",
            sender_name="已撤回名",
            role="user",
            content="撤回消息",
            created_at=2300,
        )
        await db.execute("UPDATE messages SET recalled = 1 WHERE id = ?", (rec_id,))

        # Tier 1: explicit owner_name wins over adapter & DB
        async_adapter = _AsyncNicknameAdapter("QQ大名")
        cfg_t1 = AccessConfig(
            owner_qq="100001",
            owner_name="小测试",
            owner_aliases=["群名X", "小测试", "Spectra", "群名X"],
        )
        id_t1 = await resolve_owner_identity(
            cfg_t1,
            adapter=async_adapter,
            db=db,
            excluded_names=("Spectra",),
        )
        assert id_t1.owner_qq == "100001"
        assert id_t1.display_name == "小测试"
        assert async_adapter.calls == []  # did not even need to hit adapter
        assert id_t1.aliases == ("群名X", "阿明", "老群名A")

        # Tier 2a: async adapter.get_user_nickname when owner_name is empty
        cfg_t2 = AccessConfig(owner_qq="100001")
        id_t2a = await resolve_owner_identity(
            cfg_t2,
            adapter=async_adapter,
            db=db,
            excluded_names=("Spectra",),
        )
        assert id_t2a.display_name == "QQ大名"
        assert async_adapter.calls == ["100001"]
        assert id_t2a.aliases == ("阿明", "老群名A")

        # Tier 2b: sync adapter.get_user_nickname
        sync_adapter = _SyncNicknameAdapter("同步昵称")
        id_t2b = await resolve_owner_identity(
            cfg_t2,
            adapter=sync_adapter,
            db=db,
            excluded_names=("Spectra",),
        )
        assert id_t2b.display_name == "同步昵称"
        assert sync_adapter.calls == ["100001"]

        # Tier 2c -> Tier 3: timeout / exception degrades to DB history
        slow_adapter = _AsyncNicknameAdapter("太慢了", delay=0.5)
        id_t3_timeout = await resolve_owner_identity(
            cfg_t2,
            adapter=slow_adapter,
            db=db,
            excluded_names=("Spectra",),
            nickname_timeout_sec=0.05,
        )
        assert id_t3_timeout.display_name == "阿明"
        assert id_t3_timeout.aliases == ("老群名A",)

        id_t3_err = await resolve_owner_identity(
            cfg_t2,
            adapter=_FailingAdapter(),
            db=db,
            excluded_names=("Spectra",),
        )
        assert id_t3_err.display_name == "阿明"

        # Tier 4: fallback literal "主人" when adapter & DB both yield nothing
        id_t4 = await resolve_owner_identity(
            AccessConfig(owner_qq="999999"),
            adapter=_AsyncNicknameAdapter("999999"),
            db=db,
            excluded_names=("Spectra",),
        )
        assert id_t4.display_name == "主人"
        assert id_t4.aliases == ()

        # Alias cap at 8
        many_aliases = [f"别名{i}" for i in range(12)]
        id_cap = await resolve_owner_identity(
            AccessConfig(
                owner_qq="100001",
                owner_name="主名",
                owner_aliases=many_aliases,
            ),
            db=db,
        )
        assert len(id_cap.aliases) == 8
        assert id_cap.aliases == tuple(many_aliases[:8])
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_resolve_owner_identity_distinct_history_survives_high_volume(
    tmp_path: Path,
) -> None:
    """After >64 messages in Group A, Group B's older nickname is still collected."""
    db = Database(tmp_path / "owner_distinct.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()

        # Earlier message in Group B with a distinct group card
        await msg_store.append_message(
            group_id="200002",
            user_id="100001",
            sender_name="群B老昵称",
            role="user",
            content="群B更早的发言",
            created_at=1000,
        )
        # 70 consecutive messages in Group A with the same sender_name
        for idx in range(70):
            await msg_store.append_message(
                group_id="200001",
                user_id="100001",
                sender_name="群A高频名",
                role="user",
                content=f"群A发言{idx}",
                created_at=2000 + idx,
            )

        resolved = await resolve_owner_identity(
            AccessConfig(owner_qq="100001"),
            adapter=_AsyncNicknameAdapter("QQ主昵称"),
            db=db,
        )
        assert resolved.display_name == "QQ主昵称"
        assert resolved.aliases == ("群A高频名", "群B老昵称")

        # Even if the latest 70 messages were pure-digit owner_qq (e.g. DM fallback),
        # Tier-3 fallback still recovers the older valid nickname instead of "主人".
        for idx in range(70):
            await msg_store.append_message(
                group_id=None,
                user_id="100001",
                sender_name="100001",
                role="user",
                content=f"私聊消息{idx}",
                created_at=3000 + idx,
            )
        fallback = await resolve_owner_identity(
            AccessConfig(owner_qq="100001"),
            adapter=None,
            db=db,
        )
        assert fallback.display_name == "群A高频名"
        assert "群B老昵称" in fallback.aliases
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_owner_identity_cache_ttl_and_invalidation() -> None:
    now = [100.0]
    cache = OwnerIdentityCache(ttl_sec=60.0, clock_fn=lambda: now[0])
    adapter = _AsyncNicknameAdapter("初始昵称")
    cfg = AccessConfig(owner_qq="100001")

    first = await cache.get(cfg, adapter=adapter)
    second = await cache.get(cfg, adapter=adapter)
    assert first.display_name == "初始昵称"
    assert second == first
    assert len(adapter.calls) == 1

    # Config change invalidates automatically via signature
    cfg.owner_name = "改名了"
    third = await cache.get(cfg, adapter=adapter)
    assert third.display_name == "改名了"

    # Explicit invalidate + TTL expiry
    cfg.owner_name = ""
    adapter._nickname = "新昵称"
    cache.invalidate()
    fourth = await cache.get(cfg, adapter=adapter)
    assert fourth.display_name == "新昵称"
    assert len(adapter.calls) == 2

    now[0] += 120.0
    adapter._nickname = "过期后昵称"
    fifth = await cache.get(cfg, adapter=adapter)
    assert fifth.display_name == "过期后昵称"
    assert len(adapter.calls) == 3


# ---------------------------------------------------------------------------
# 3. Diary digest [主人] tag + subagent/supervisor owner anchor
# ---------------------------------------------------------------------------


def test_build_hourly_digest_tags_owner_only() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    ts = int(datetime(2026, 5, 1, 14, 30, tzinfo=tz).timestamp())
    records = [
        MessageRecord(
            id=1,
            group_id="200001",
            user_id="100001",
            sender_name="阿明",
            role="user",
            content="今天买了个新手表",
            created_at=ts,
        ),
        MessageRecord(
            id=2,
            group_id="200001",
            user_id="100002",
            sender_name="测试群友",
            role="user",
            content="羡慕了",
            created_at=ts + 10,
        ),
        MessageRecord(
            id=3,
            group_id="200001",
            user_id="self",
            sender_name="Spectra",
            role="assistant",
            content="恭喜入手",
            created_at=ts + 20,
        ),
    ]
    digest = build_hourly_digest(
        records,
        bot_name="Spectra",
        tz=tz,
        samples_per_hour=4,
        max_chars=2000,
        owner_qq="100001",
    )
    assert "[14:30 [主人] 阿明]: 今天买了个新手表" in digest
    assert "[14:30 测试群友]: 羡慕了" in digest
    assert "[主人] 测试群友" not in digest
    assert "[14:30 Spectra(你)]: 恭喜入手" in digest


@pytest.mark.asyncio
async def test_diary_manager_injects_owner_anchor_in_subagent_and_supervisor(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "diary.db")
    await db.connect()
    try:
        cfg = AppConfig()
        cfg.access.owner_qq = "100001"
        cfg.access.owner_aliases = ["群里阿明"]
        cfg.diary.min_user_messages = 1
        cfg.memory.enabled = False

        msg_store = MessageStore(db)
        await msg_store.init()
        persona_store = PersonaStore(db)
        await persona_store.init()
        diary_store = DiaryStore(db, cfg)
        await diary_store.init()

        tz = ZoneInfo(cfg.session.timezone)
        msg_ts = int(datetime(2026, 5, 1, 15, 0, tzinfo=tz).timestamp())
        await msg_store.append_message(
            group_id="200001",
            user_id="100001",
            sender_name="阿明",
            role="user",
            content="刚买了一块新手表好开心",
            created_at=msg_ts,
        )
        await msg_store.append_message(
            group_id="200001",
            user_id="100002",
            sender_name="测试群友",
            role="user",
            content="真不错",
            created_at=msg_ts + 10,
        )
        await msg_store.append_message(
            group_id="200001",
            user_id="self",
            sender_name="Spectra",
            role="assistant",
            content="哇恭喜入手！",
            created_at=msg_ts + 20,
        )

        llm = _FakeLLM(
            responses=[
                json.dumps(
                    {
                        "mood": "开心",
                        "summary": "群里阿明晒了新手表",
                        "highlights": ["阿明买了新手表"],
                        "unspoken_thought": "真替你开心",
                        "owner_watch_item": "",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "title": "新手表的一天",
                        "mood": "开心",
                        "tier": "normal",
                        "public_diary": "今天群里很热闹。",
                        "private_diary": "看到你买了新手表很开心。",
                        "owner_brief": "小测试早上好，昨天看你在群里晒了新手表！",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        adapter = _AsyncNicknameAdapter("小测试")
        mgr = DiaryManager(
            db,
            cfg,
            diary_store=diary_store,
            message_store=msg_store,
            persona_store=persona_store,
            llm_client=llm,  # type: ignore[arg-type]
            adapter=adapter,
        )

        daily = await mgr.generate_for_date("2026-05-01", force=True)
        assert daily is not None
        assert len(llm.calls) == 2

        # Call 1: subagent
        sub_user = llm.calls[0][1]["content"]
        assert "【主人身份】" in sub_user
        assert "小测试" in sub_user
        assert "群里阿明" in sub_user
        assert "[主人] 阿明" in sub_user
        assert "严禁把主人自己的发言或经历写成第三人称陌生人" in sub_user

        # Call 2: supervisor
        sup_user = llm.calls[1][1]["content"]
        assert "【主人身份】" in sup_user
        assert "小测试" in sup_user
        assert "第二人称「你」" in sup_user
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Consolidation transcript [主人] tag + shared prefix owner note
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_consolidation_transcript_and_shared_prefix_tag_owner(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "consol.db")
    await db.connect()
    try:
        cfg = AppConfig()
        cfg.access.owner_qq = "100001"
        cfg.access.owner_name = "小测试"

        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        mem_store = MemoryStore(db, cfg)
        await mem_store.init()
        llm = _FakeLLM()

        consolidator = MemoryConsolidator(
            config=cfg,
            message_store=msg_store,
            session_store=session_store,
            memory_store=mem_store,
            llm_client=llm,  # type: ignore[arg-type]
        )
        tz = ZoneInfo(cfg.session.timezone)
        ts = int(datetime(2026, 5, 1, 10, 0, tzinfo=tz).timestamp())
        recs = [
            MessageRecord(
                id=10,
                group_id="200001",
                user_id="100001",
                sender_name="阿明",
                role="user",
                content="我最近迷上跑步了",
                created_at=ts,
            ),
            MessageRecord(
                id=11,
                group_id="200001",
                user_id="100002",
                sender_name="测试群友",
                role="user",
                content="加油",
                created_at=ts + 5,
            ),
            MessageRecord(
                id=12,
                group_id="200001",
                user_id="self",
                sender_name="Spectra",
                role="assistant",
                content="注意热身",
                created_at=ts + 10,
            ),
        ]

        grp_transcript = consolidator._format_transcript(recs, is_group=True)
        assert "#10 [主人] 阿明(100001): 我最近迷上跑步了" in grp_transcript
        assert "#11 测试群友(100002): 加油" in grp_transcript
        assert "[主人] 测试群友" not in grp_transcript
        assert "Spectra(你): 注意热身" in grp_transcript

        dm_transcript = consolidator._format_transcript([recs[0]], is_group=False)
        assert "[主人] User(100001): 我最近迷上跑步了" in dm_transcript

        ep = ClosedEpisode("group:200001", "200001", "", 1, 10, 12, ts + 20)
        prefix = consolidator._build_shared_prefix(
            episode=ep,
            is_group=True,
            transcript=grp_transcript,
            human_speaker_ids=["100001", "100002"],
        )
        assert '"owner_user_id": "100001"' in prefix["content"]
        assert "## 主人身份说明" in prefix["content"]
        assert "[主人]" in prefix["content"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. Profile synthesis is_owner & owner_identity payload injection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_profile_synthesis_injects_is_owner_and_owner_identity(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "synth.db")
    await db.connect()
    try:
        cfg = AppConfig()
        cfg.access.owner_qq = "100001"
        cfg.access.owner_name = "小测试"
        cfg.access.owner_aliases = ["群名阿明"]

        msg_store = MessageStore(db)
        await msg_store.init()
        mem_store = MemoryStore(db, cfg)
        await mem_store.init()

        await msg_store.append_message(
            group_id="200001",
            user_id="100001",
            sender_name="群名阿明",
            role="user",
            content="今天聊了很多数码产品的话题",
            created_at=1000,
        )
        await msg_store.append_message(
            group_id=None,
            user_id="100001",
            sender_name="小测试",
            role="user",
            content="私聊也聊了很多计划",
            created_at=1100,
        )

        await mem_store.add_profile_observation(
            "group", group_id="200001", note="群里氛围很活跃", now=1000
        )
        await mem_store.add_profile_observation(
            "user_public",
            group_id="200001",
            user_id="100001",
            aliases=["群名阿明"],
            note="喜欢数码产品",
            now=1000,
        )
        await mem_store.add_profile_observation(
            "user_public",
            group_id="200001",
            user_id="100002",
            aliases=["测试群友"],
            note="爱接梗",
            now=1000,
        )
        await mem_store.add_profile_observation(
            "user_private",
            user_id="100001",
            note="喜欢直接坦诚的沟通风格",
            now=1100,
        )

        llm = _FakeLLM(
            responses=[
                json.dumps(
                    {
                        "group_profile": "【群定位与氛围】轻松日常群",
                        "user_brief_updates": [
                            {
                                "user_id": "100001",
                                "brief_profile": "【称呼与性格】小测试，随和爱数码",
                                "affinity_delta": 0,
                            },
                            {
                                "user_id": "100002",
                                "brief_profile": "【称呼与性格】测试群友，幽默",
                                "affinity_delta": 0,
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "detailed_profile": (
                            "【称呼与基本底色】我的主人小测试，坦诚温和。"
                        ),
                        "affinity_delta": 0,
                    },
                    ensure_ascii=False,
                ),
            ]
        )

        synth = ProfileSynthesisManager(
            config=cfg,
            message_store=msg_store,
            memory_store=mem_store,
            llm_client=llm,  # type: ignore[arg-type]
            time_fn=lambda: 2000.0,
        )
        report = await synth.run_once(force=True)
        assert report.groups_updated == 1
        assert report.private_users_updated == 1
        assert len(llm.calls) == 2

        # Group payload
        grp_payload = json.loads(llm.calls[0][1]["content"])
        assert grp_payload["owner_identity"]["owner_qq"] == "100001"
        assert grp_payload["owner_identity"]["display_name"] == "小测试"
        users_by_id = {u["user_id"]: u for u in grp_payload["users_to_update"]}
        assert users_by_id["100001"]["is_owner"] is True
        assert users_by_id["100001"]["owner_name"] == "小测试"
        assert "is_owner" not in users_by_id["100002"]

        # Private payload
        priv_payload = json.loads(llm.calls[1][1]["content"])
        assert priv_payload["is_owner"] is True
        assert priv_payload["owner_name"] == "小测试"
        assert priv_payload["owner_identity"]["owner_qq"] == "100001"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. MemoryStore group snapshot & private profile owner fallback card
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_store_group_snapshot_and_private_profile_owner_card(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "mem.db")
    await db.connect()
    try:
        mem_store = MemoryStore(db, AppConfig())
        await mem_store.init()

        # Private profile with no DB row still returns owner card when is_owner=True
        fallback_card = await mem_store.render_private_profile(
            "100001",
            is_owner=True,
            owner_name="小测试",
            owner_aliases=("群名阿明", "小测试", "Spectra"),
            excluded_aliases=("Spectra",),
        )
        assert "## 当前私聊对象画像" in fallback_card
        assert "- 身份：我的主人（称呼：小测试；常用群名：群名阿明）" in fallback_card

        # Non-owner with no row still returns ""
        assert await mem_store.render_private_profile("100002", is_owner=False) == ""

        # Private profile WITH detailed_profile prepends owner identity line
        await mem_store.upsert_user_detailed_profile(
            "100001", "【称呼与基本底色】性格随和。", last_msg_id=1, now=1000
        )
        with_detail = await mem_store.render_private_profile(
            "100001",
            is_owner=True,
            owner_name="小测试",
            owner_aliases=("群名阿明",),
        )
        assert with_detail.startswith(
            "## 当前私聊对象画像\n"
            "- 身份：我的主人（称呼：小测试；常用群名：群名阿明）\n"
            "【称呼与基本底色】"
        )

        # Group snapshot tags owner line with [主人] + owner_name hint
        await mem_store.upsert_group_profile_summary(
            "200001", "【群定位与氛围】测试群", last_source_msg_id=1, now=1000
        )
        await mem_store.upsert_user_brief_profile(
            "100001",
            "【称呼与性格】爱买数码产品",
            add_aliases=("群名阿明",),
            last_msg_id=1,
            now=1000,
        )
        await mem_store.upsert_user_brief_profile(
            "100002",
            "【称呼与性格】热心群友",
            add_aliases=("测试群友",),
            last_msg_id=1,
            now=1000,
        )

        snap, included = await mem_store.render_group_snapshot_with_top_users(
            "200001",
            ["100001", "100002"],
            owner_qq="100001",
            owner_name="小测试",
        )
        assert included == ("100001", "100002")
        assert "- [主人] 群名阿明(100001)：【称呼与性格】爱买数码产品" in snap
        assert "主人称呼" not in snap
        assert "小测试" not in snap
        assert "- 测试群友(100002)：【称呼与性格】热心群友" in snap

        # Even when owner_name matches alias, no （主人称呼：...） hint is added
        snap_same, _ = await mem_store.render_group_snapshot_with_top_users(
            "200001",
            ["100001"],
            owner_qq="100001",
            owner_name="群名阿明",
        )
        assert "- [主人] 群名阿明(100001)：【称呼与性格】爱买数码产品" in snap_same
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. SpectraBot _run_owner_notify_turn & hot-reload integration
# ---------------------------------------------------------------------------


@dataclass
class _DummySentMessage:
    user_id: str
    text: str


class _DummyBotAdapter:
    def __init__(self, nickname: str = "小测试") -> None:
        self._nickname = nickname
        self.sent: list[_DummySentMessage] = []

    async def get_user_nickname(self, user_id: str) -> str | None:
        return self._nickname

    async def send_reply(
        self,
        text: str,
        *,
        group_id: str | None = None,
        user_id: str = "",
        **kw: Any,
    ) -> list[str]:
        self.sent.append(_DummySentMessage(user_id=user_id, text=text))
        return ["msg-1"]

    async def shutdown(self) -> None:
        return None

    def is_dry_run(self, group_id: str | None = None, **kw: Any) -> bool:
        return False


@pytest.mark.asyncio
async def test_bot_owner_notify_turn_injects_owner_anchor_and_hot_reload(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.access.owner_qq = "100001"
    cfg.access.owner_aliases = ["群名阿明"]
    cfg.memory.enabled = True
    cfg.diary.enabled = False
    cfg.stickers.enabled = False
    cfg.proactive.enabled = False

    llm = _FakeLLM(responses=["小测试早安！昨天看你在群里晒了新手表，真不错呀~"])
    adapter = _DummyBotAdapter(nickname="小测试")

    bot = SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        adapter=adapter,  # type: ignore[arg-type]
        disable_background_schedulers=True,
    )
    await bot.start()
    try:
        result = await bot._run_owner_notify_turn(
            "diary_brief",
            "昨天群里有人晒了新手表",
            "report",
            {},
        )
        assert result.ok
        assert len(llm.calls) == 1
        sent_msgs = llm.calls[0]
        sys_text = sent_msgs[0]["content"]
        user_text = sent_msgs[-1]["content"]
        # Private profile owner fallback card injected even without DB profile
        assert "- 身份：我的主人（称呼：小测试；常用群名：群名阿明）" in sys_text
        # Reminder contains owner identity anchor
        assert "【主人身份】称呼：小测试；常用群名/别名：群名阿明" in user_text
        assert "严禁把主人自己的事写成第三人称陌生人" in user_text

        # Hot-reload updates owner_name & owner_aliases and invalidates cache
        new_cfg = AppConfig()
        new_cfg.access.owner_qq = "100001"
        new_cfg.access.owner_name = "新称呼"
        new_cfg.access.owner_aliases = ["新别名"]
        await bot.apply_hot_config(new_cfg)
        assert bot._config.access.owner_name == "新称呼"
        assert bot._config.access.owner_aliases == ["新别名"]
        resolved = await bot._resolve_owner_identity()
        assert resolved.display_name == "新称呼"
        assert "新别名" in resolved.aliases
    finally:
        await bot.close()
