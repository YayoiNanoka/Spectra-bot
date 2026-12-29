"""PR #122: Strict external confidentiality for owner identity.

Covers:
1. Base system prompt hard red-line in both ``prompts/speaker_system.md`` and
   ``spectra/prompts.py`` (``DEFAULT_SPEAKER_SYSTEM_PROMPT``).
2. ``ReplyRefStore.recall()`` ``allow_owner_placeholder`` isolation (default
   ``False`` drops ``{owner_name}`` variants and skips all-owner-placeholder
   entries; ``True`` expands normally).
3. ``SpectraBot`` end-to-end Speaker turns: group chat (including when the
   owner speaks in a group) and non-owner DM never leak ``owner_name`` into
   ``<system-reminder>``; only 1-on-1 owner DM expands ``{owner_name}``.
4. Group profile snapshot, mid-episode newcomer profile injection, and group
   profile synthesis prompt: retain internal ``[主人]`` tag without cross-group
   ``（主人称呼：...）`` leakage, while keeping private owner profile intact.
5. ``DiaryRunner`` ``public_diary`` guidance prohibits revealing or hinting
   owner identity while keeping ``private_diary`` / ``owner_brief`` intact.
6. WebUI HTML copy documents owner-DM-only ``{owner_name}`` scoping and removes
   the leaky placeholder example.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from spectra.bot import SpectraBot
from spectra.config import AppConfig
from spectra.db import Database
from spectra.diary import DiaryManager, DiaryStore
from spectra.director import DirectorDecision, DirectorResult, ReplyBrief
from spectra.gate import GateDecision, InboundMessage
from spectra.llm import AgentResult, LLMResponse, TokenUsage
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.personas import PersonaStore
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.prompts import DEFAULT_SPEAKER_SYSTEM_PROMPT, PromptLoader
from spectra.reply_refs import ReplyRefStore

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SPEAKER_SYSTEM_MD = _REPO_ROOT / "prompts" / "speaker_system.md"
_WEBUI_HTML = _REPO_ROOT / "spectra" / "static" / "webui.html"


# ---------------------------------------------------------------------------
# 1. System base prompt confidentiality red-line
# ---------------------------------------------------------------------------


def test_speaker_system_prompt_has_owner_confidentiality_redline() -> None:
    md_text = _SPEAKER_SYSTEM_MD.read_text(encoding="utf-8").strip()
    assert md_text == DEFAULT_SPEAKER_SYSTEM_PROMPT.strip()

    loader = PromptLoader(_REPO_ROOT / "prompts")
    assert loader.load_speaker_system_prompt().strip() == md_text

    for text in (md_text, DEFAULT_SPEAKER_SYSTEM_PROMPT):
        assert "[主人]" in text
        assert "仅作内部身份与权限识别" in text
        assert "严禁在公开群聊或对非主人私聊中" in text
        assert "仅在与主人一对一私聊时" in text


# ---------------------------------------------------------------------------
# 2. ReplyRefStore.recall() allow_owner_placeholder isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reply_ref_recall_owner_placeholder_isolation(tmp_path: Path) -> None:
    db = Database(tmp_path / "reply_refs_pr122.db")
    await db.connect()
    try:
        store = ReplyRefStore(db)
        await store.init()

        # Entry A: ALL variants contain {owner_name}
        ref_owner_only = await store.create_ref(
            {
                "title": "主人专属介绍",
                "situation": "有人问你是谁家的小助手",
                "keywords": ["谁家的", "测试暗号"],
                "variants": [
                    "我是{owner_name}家的{bot_name}啦~",
                    "当然是{owner_name}的专属{bot_name}！",
                ],
                "mode": "prefer",
            }
        )
        # Entry B: MIXED variants (safe + {owner_name})
        ref_mixed = await store.create_ref(
            {
                "title": "常规介绍",
                "situation": "有人打招呼问你是谁",
                "keywords": ["测试暗号"],
                "variants": [
                    "DOMO，{user_name}=SAN，{bot_name} DESU！",
                    "我是{owner_name}家的{bot_name}",
                    "普通群友{bot_name}报道！",
                ],
                "mode": "soft",
            }
        )

        # Default allow_owner_placeholder=False: even if owner_name is passed,
        # all-{owner_name} entry is skipped and mixed entry drops {owner_name} variant.
        hits_blocked = await store.recall(
            "触发 测试暗号 一下",
            session_key="group:200001",
            bot_name="测试鲸鲸",
            user_name="群友甲",
            owner_name="机密主名",
            max_items=1,
            rng=random.Random(7),
        )
        assert len(hits_blocked) == 1
        assert hits_blocked[0].ref.id == ref_mixed.id
        rendered_joined = "\n".join(hits_blocked[0].rendered_variants)
        assert "机密主名" not in rendered_joined
        assert "{owner_name}" not in rendered_joined
        assert len(hits_blocked[0].rendered_variants) == 2
        assert "DOMO，群友甲=SAN，测试鲸鲸 DESU！" in hits_blocked[0].rendered_variants
        assert "普通群友测试鲸鲸报道！" in hits_blocked[0].rendered_variants

        # Pure owner-only query returns 0 hits when allow_owner_placeholder=False
        hits_only_blocked = await store.recall(
            "你是谁家的呀",
            session_key="group:200001",
            bot_name="测试鲸鲸",
            user_name="群友甲",
            owner_name="机密主名",
            allow_owner_placeholder=False,
        )
        assert hits_only_blocked == []

        # allow_owner_placeholder=True expands {owner_name} normally
        hits_allowed = await store.recall(
            "你是谁家的呀",
            session_key="private:100001",
            bot_name="测试鲸鲸",
            user_name="机密主名",
            owner_name="机密主名",
            allow_owner_placeholder=True,
            rng=random.Random(7),
        )
        assert len(hits_allowed) == 1
        assert hits_allowed[0].ref.id == ref_owner_only.id
        assert any("机密主名" in v for v in hits_allowed[0].rendered_variants)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. SpectraBot end-to-end: group / non-owner DM never leak; owner DM expands
# ---------------------------------------------------------------------------


def _all_message_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
    return "\n".join(parts)


@pytest.mark.asyncio
async def test_bot_e2e_reply_refs_and_newcomer_profile_owner_confidentiality(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot_pr122.db"
    cfg.napcat.bot_name = "测试鲸鲸"
    cfg.access.owner_qq = "100001"
    cfg.access.owner_name = "机密测试主"
    cfg.director.critic_gate_enabled = False
    cfg.memory.enabled = True
    cfg.kb.enabled = False
    cfg.stickers.enabled = False

    db = Database(cfg.db.path)
    await db.connect()

    reply_ref_store = ReplyRefStore(db)
    await reply_ref_store.init()
    await reply_ref_store.create_ref(
        {
            "title": "主人专属梗",
            "situation": "询问主人是谁",
            "keywords": ["暗号专属"],
            "variants": ["我是{owner_name}家的{bot_name}啦~"],
            "mode": "prefer",
        }
    )
    await reply_ref_store.create_ref(
        {
            "title": "混合介绍梗",
            "situation": "打招呼自我介绍",
            "keywords": ["暗号混合"],
            "variants": [
                "DOMO，{user_name}=SAN，{bot_name} DESU！",
                "我是{owner_name}家的{bot_name}啦~",
            ],
            "mode": "prefer",
        }
    )

    captured_speaker_msgs: list[list[dict[str, Any]]] = []

    llm_client = MagicMock()
    llm_client.config = cfg.llm

    async def _run_tool_loop(
        messages: list[dict[str, Any]], **kwargs: Any
    ) -> AgentResult:
        captured_speaker_msgs.append(list(messages))
        return AgentResult(
            content="收到啦",
            messages=list(messages),
            usage=TokenUsage(),
            steps=1,
        )

    llm_client.run_tool_loop = AsyncMock(side_effect=_run_tool_loop)
    llm_client.complete = AsyncMock(
        return_value=LLMResponse(content="PASS", usage=TokenUsage())
    )

    adapter = MagicMock()
    adapter.send_reply = AsyncMock(return_value=101)
    adapter.is_dry_run = MagicMock(return_value=False)
    adapter.shutdown = AsyncMock()
    adapter.consume_unmute_anchor = MagicMock(return_value=None)
    adapter.get_user_nickname = AsyncMock(return_value="机密测试主")

    bot = SpectraBot(
        cfg,
        db=db,
        llm_client=llm_client,
        adapter=adapter,
        reply_ref_store=reply_ref_store,
        disable_background_schedulers=True,
    )
    await bot.start()
    try:
        msg_store: MessageStore = bot._message_store  # type: ignore[assignment]
        mem_store: MemoryStore = bot._memory_store  # type: ignore[assignment]

        # Seed owner's group brief profile (with a group alias distinct from owner_name)
        await mem_store.upsert_user_brief_profile(
            "100001",
            "【称呼与性格】群里爱聊硬件",
            add_aliases=("群名阿明",),
            last_msg_id=1,
            now=1700000000,
        )
        await mem_store.upsert_group_profile_summary(
            "200001",
            "【群定位】测试群",
            last_source_msg_id=1,
            now=1700000000,
        )

        # Seed an existing group session where 100001 is not in injected_user_ids,
        # so 100001 triggers the mid-episode newcomer profile injection path!
        await bot._session_store.get_or_create("group:200001", now=1700000010)
        await db.execute(
            "UPDATE sessions SET profile_snapshot = ? WHERE session_key = ?",
            ("【群定位】测试群", "group:200001"),
        )
        await bot._session_store.set_injected_speakers("group:200001", ("200002",))

        # Case A: Group chat where owner (100001) triggers refs + newcomer profile
        m_grp_id = await msg_store.append_message(
            group_id="200001",
            user_id="100001",
            role="user",
            content="触发 暗号专属 和 暗号混合",
            sender_name="群名阿明",
            created_at=1700000100,
        )
        inbound_grp = InboundMessage(
            db_id=m_grp_id,
            message_id="m_grp",
            self_id="99999",
            group_id="200001",
            user_id="100001",
            sender_name="群名阿明",
            content="触发 暗号专属 和 暗号混合",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=1700000100,
        )
        dir_res_grp = DirectorResult(
            message_updates=[],
            decision=DirectorDecision(
                action="reply",
                target_msg_id=m_grp_id,
                reply_brief=ReplyBrief(intent="chat", focus="自我介绍"),
            ),
            latency_ms=5.0,
            degraded=False,
        )
        decision_grp = GateDecision(
            session_key="group:200001",
            group_id="200001",
            user_id="100001",
            self_id="99999",
            messages=(inbound_grp,),
            should_reply=True,
            reason="director_reply",
            effort="low",
            reply_to_msg_id="m_grp",
            batch_mentioned=True,
            shadow=False,
        )
        await bot._handle_trigger_locked(
            decision_grp,
            director_ctx={
                "target_msg": inbound_grp,
                "dir_res": dir_res_grp,
                "director_payload": {"action": "reply"},
                "recalled_memories": (),
                "recalled_memory_hits": (),
                "should_quote": False,
                "reply_kind": "initiation",
                "would_backoff": False,
                "kb_recall": None,
                "focus_query_vec": None,
            },
        )
        grp_prompt_text = _all_message_text(captured_speaker_msgs[-1])
        assert "DOMO，群名阿明=SAN，测试鲸鲸 DESU！" in grp_prompt_text
        assert "主人专属梗" not in grp_prompt_text
        assert "机密测试主" not in grp_prompt_text
        assert "主人称呼" not in grp_prompt_text
        # Mid-episode newcomer profile keeps internal [主人] tag cleanly
        assert "[主人] 群名阿明(100001)" in grp_prompt_text

        # Case B: Non-owner private DM (user_id="200002")
        m_other_dm_id = await msg_store.append_message(
            group_id=None,
            user_id="200002",
            role="user",
            content="私聊触发 暗号专属 和 暗号混合",
            sender_name="路人乙",
            created_at=1700000200,
        )
        inbound_other_dm = InboundMessage(
            db_id=m_other_dm_id,
            message_id="m_other_dm",
            self_id="99999",
            group_id=None,
            user_id="200002",
            sender_name="路人乙",
            content="私聊触发 暗号专属 和 暗号混合",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=1700000200,
        )
        decision_other_dm = GateDecision(
            session_key="private:200002",
            group_id=None,
            user_id="200002",
            self_id="99999",
            messages=(inbound_other_dm,),
            should_reply=True,
            reason="private",
            effort="low",
            reply_to_msg_id="m_other_dm",
            batch_mentioned=True,
            shadow=False,
        )
        await bot._handle_trigger_locked(decision_other_dm)
        other_dm_text = _all_message_text(captured_speaker_msgs[-1])
        assert "DOMO，路人乙=SAN，测试鲸鲸 DESU！" in other_dm_text
        assert "主人专属梗" not in other_dm_text
        assert "机密测试主" not in other_dm_text

        # Case C: Owner 1-on-1 private DM (group_id=None, user_id="100001")
        m_owner_dm_id = await msg_store.append_message(
            group_id=None,
            user_id="100001",
            role="user",
            content="私聊触发 暗号专属",
            sender_name="机密测试主",
            created_at=1700000300,
        )
        inbound_owner_dm = InboundMessage(
            db_id=m_owner_dm_id,
            message_id="m_owner_dm",
            self_id="99999",
            group_id=None,
            user_id="100001",
            sender_name="机密测试主",
            content="私聊触发 暗号专属",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=1700000300,
        )
        decision_owner_dm = GateDecision(
            session_key="private:100001",
            group_id=None,
            user_id="100001",
            self_id="99999",
            messages=(inbound_owner_dm,),
            should_reply=True,
            reason="private",
            effort="low",
            reply_to_msg_id="m_owner_dm",
            batch_mentioned=True,
            shadow=False,
        )
        await bot._handle_trigger_locked(decision_owner_dm)
        owner_dm_text = _all_message_text(captured_speaker_msgs[-1])
        assert "主人专属梗" in owner_dm_text
        assert "我是机密测试主家的测试鲸鲸啦~" in owner_dm_text
    finally:
        await bot.close()
        await db.close()


# ---------------------------------------------------------------------------
# 4. Group profile snapshot, private owner profile & profile synthesis prompt
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_group_snapshot_omits_owner_name_hint_while_private_keeps_it(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "profiles_pr122.db")
    await db.connect()
    try:
        cfg = AppConfig()
        cfg.access.owner_qq = "100001"
        cfg.access.owner_name = "机密测试主"
        mem = MemoryStore(db, cfg)
        await mem.init()

        await mem.upsert_group_profile_summary(
            "200001", "【群定位】技术闲聊群", last_source_msg_id=1, now=1000
        )
        await mem.upsert_user_brief_profile(
            "100001",
            "【称呼与性格】喜欢折腾硬件",
            add_aliases=("群名阿明",),
            last_msg_id=1,
            now=1000,
        )
        await mem.upsert_user_detailed_profile(
            "100001",
            "【长期印象】平时晚上爱看技术文章",
            last_msg_id=1,
            now=1000,
        )

        snap, included = await mem.render_group_snapshot_with_top_users(
            "200001",
            ["100001"],
            owner_qq="100001",
            owner_name="机密测试主",
        )
        assert included == ("100001",)
        assert "- [主人] 群名阿明(100001)：【称呼与性格】喜欢折腾硬件" in snap
        assert "主人称呼" not in snap
        assert "机密测试主" not in snap

        # Private owner profile still preserves full owner identity & owner_name
        priv = await mem.render_private_profile(
            "100001",
            is_owner=True,
            owner_name="机密测试主",
            owner_aliases=("群名阿明",),
        )
        assert "主人" in priv
        assert "机密测试主" in priv
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_group_profile_synthesis_prompt_includes_confidentiality_rule(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "synth_pr122.db")
    await db.connect()
    try:
        cfg = AppConfig()
        cfg.access.owner_qq = "100001"
        cfg.access.owner_name = "机密测试主"
        msg_store = MessageStore(db)
        await msg_store.init()
        mem_store = MemoryStore(db, cfg)
        await mem_store.init()

        await msg_store.append_message(
            group_id="200001",
            user_id="100001",
            sender_name="群名阿明",
            role="user",
            content="今天研究了下新的显卡架构",
            created_at=1000,
        )
        await mem_store.add_profile_observation(
            "group", group_id="200001", note="群里讨论显卡", now=1000
        )

        captured_sys_prompts: list[str] = []
        llm_client = MagicMock()

        async def _complete(
            messages: list[dict[str, Any]], **kwargs: Any
        ) -> LLMResponse:
            captured_sys_prompts.append(str(messages[0].get("content", "")))
            return LLMResponse(
                content=json.dumps(
                    {"group_profile": "【群定位】硬件群", "user_brief_updates": []}
                ),
                usage=TokenUsage(),
            )

        llm_client.complete = AsyncMock(side_effect=_complete)
        synth = ProfileSynthesisManager(
            config=cfg,
            message_store=msg_store,
            memory_store=mem_store,
            llm_client=llm_client,
            time_fn=lambda: 2000.0,
        )
        report = await synth.run_once(force=True)
        assert report.groups_updated == 1
        assert captured_sys_prompts
        sys_p = captured_sys_prompts[0]
        assert "群内画像仅作内部认知参考" in sys_p
        assert "严禁把主人的跨群真名、QQ 号或对外称呼“主人”写进群聊互动习惯中" in sys_p
        assert "群聊对外必须保密主人身份" in sys_p
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. Diary public_diary confidentiality constraint
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_diary_public_diary_prompt_forbids_exposing_owner_identity(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "diary_pr122.db")
    await db.connect()
    try:
        cfg = AppConfig()
        cfg.access.owner_qq = "100001"
        cfg.access.owner_name = "机密测试主"
        cfg.diary.enabled = True

        diary_store = DiaryStore(db, cfg)
        await diary_store.init()
        msg_store = MessageStore(db)
        await msg_store.init()
        persona_store = PersonaStore(db)
        await persona_store.init()

        note = await diary_store.upsert_session_diary(
            diary_date="2026-04-12",
            session_key="group:200001",
            group_id="200001",
            user_id="",
            user_msg_count=5,
            bot_msg_count=2,
            worth_score=0.9,
            weight=1.0,
            mood="开心",
            summary="群名阿明在群里聊了新番",
            highlights=["聊新番"],
            unspoken_thought="",
            owner_watch_item="",
        )

        captured_user_prompts: list[str] = []
        llm_client = MagicMock()

        async def _complete(
            messages: list[dict[str, Any]], **kwargs: Any
        ) -> LLMResponse:
            captured_user_prompts.append(str(messages[-1].get("content", "")))
            return LLMResponse(
                content=json.dumps(
                    {
                        "title": "普通的一天",
                        "mood": "开心",
                        "tier": "normal",
                        "public_diary": "今天群名阿明在群里安利了新番。",
                        "private_diary": "今天看到你在群里安利新番啦。",
                        "owner_brief": "今天你在群里聊得很开心。",
                    }
                ),
                usage=TokenUsage(),
            )

        llm_client.complete = AsyncMock(side_effect=_complete)
        manager = DiaryManager(
            db=db,
            config=cfg,
            diary_store=diary_store,
            message_store=msg_store,
            persona_store=persona_store,
            llm_client=llm_client,
        )
        res = await manager._run_supervisor("2026-04-12", [note])
        assert res is not None
        assert captured_user_prompts
        prompt_text = captured_user_prompts[0]
        assert "`public_diary` 面向公开展示，严禁出现“主人”称呼" in prompt_text
        assert "暴露/暗示主人身份" in prompt_text
        assert "只像普通群友一样自然用群昵称" in prompt_text
        assert "private_diary 与 owner_brief" in prompt_text
        assert "自然称呼「主人」，或用第二人称「你」" in prompt_text
        assert "早安问候不要直接使用网名、群昵称或别名" in prompt_text
        assert "「你」或「机密测试主」" not in prompt_text
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. WebUI HTML copy & placeholder hygiene
# ---------------------------------------------------------------------------


def test_webui_html_documents_owner_dm_only_placeholder() -> None:
    html = _WEBUI_HTML.read_text(encoding="utf-8")
    assert "仅在主人一对一私聊生效" in html
    assert "群聊及非主人私聊自动隐藏不触发" in html
    assert "我是{owner_name}家的{bot_name}啦~" not in html
