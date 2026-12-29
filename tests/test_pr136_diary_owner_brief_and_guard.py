"""PR #136 tests: natural owner addressing & public diary confidentiality guard."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from spectra.config import (
    DEFAULT_DIARY_SUPERVISOR_SUMMARY_PROMPT,
    AppConfig,
    save_config,
)
from spectra.db import Database
from spectra.diary import DiaryManager, DiaryStore, SessionDiaryRecord
from spectra.llm import LLMResponse, TokenUsage
from spectra.messages import MessageStore
from spectra.personas import PersonaStore


async def _make_manager(
    tmp_path: Path,
    *,
    llm_content: str,
    owner_qq: str = "100001",
    owner_name: str = "机密测试主",
    note_summary: str = "群名阿明在群里聊了新番",
    note_mood: str = "开心",
    diary_date: str = "2026-04-12",
) -> tuple[Database, DiaryManager, SessionDiaryRecord, list[list[dict[str, Any]]]]:
    db = Database(tmp_path / "diary_pr136.db")
    await db.connect()

    cfg = AppConfig()
    cfg.access.owner_qq = owner_qq
    cfg.access.owner_name = owner_name
    cfg.diary.enabled = True

    diary_store = DiaryStore(db, cfg)
    await diary_store.init()
    msg_store = MessageStore(db)
    await msg_store.init()
    persona_store = PersonaStore(db)
    await persona_store.init()

    note = await diary_store.upsert_session_diary(
        diary_date=diary_date,
        session_key="group:200001",
        group_id="200001",
        user_id="",
        user_msg_count=5,
        bot_msg_count=2,
        worth_score=0.9,
        weight=1.0,
        mood=note_mood,
        summary=note_summary,
        highlights=["聊新番"],
        unspoken_thought="",
        owner_watch_item="",
    )

    captured_messages: list[list[dict[str, Any]]] = []
    llm_client = MagicMock()

    async def _complete(messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        captured_messages.append(messages)
        return LLMResponse(content=llm_content, usage=TokenUsage())

    llm_client.complete = AsyncMock(side_effect=_complete)
    manager = DiaryManager(
        db=db,
        config=cfg,
        diary_store=diary_store,
        message_store=msg_store,
        persona_store=persona_store,
        llm_client=llm_client,
    )
    return db, manager, note, captured_messages


def test_config_example_and_default_supervisor_prompt_owner_brief_copy(
    tmp_path: Path,
) -> None:
    assert (
        "自然称呼主人或用「你」，不用网名开场"
        in DEFAULT_DIARY_SUPERVISOR_SUMMARY_PROMPT
    )
    repo_root = Path(__file__).resolve().parent.parent
    regenerated = tmp_path / "config.example.json"
    save_config(AppConfig(), regenerated)
    assert (repo_root / "config.example.json").read_text(
        encoding="utf-8"
    ) == regenerated.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_supervisor_prompt_restores_natural_owner_addressing(
    tmp_path: Path,
) -> None:
    payload = json.dumps(
        {
            "title": "热闹的一天",
            "mood": "开心",
            "tier": "normal",
            "public_diary": "今天群里大家聊了很多新番。",
            "private_diary": "今天看到主人在群里聊得很开心。",
            "owner_brief": "主人早安！昨天看你在群里安利新番超有意思。",
        },
        ensure_ascii=False,
    )
    db, manager, note, captured = await _make_manager(tmp_path, llm_content=payload)
    try:
        res = await manager._run_supervisor("2026-04-12", [note])
        assert res is not None
        assert len(captured) == 1

        sys_prompt = str(captured[0][0].get("content", ""))
        user_prompt = str(captured[0][-1].get("content", ""))

        # System prompt includes updated owner_brief guidance
        assert "自然称呼主人或用「你」，不用网名开场" in sys_prompt

        # User prompt preserves strict public_diary prohibition
        assert "`public_diary` 面向公开展示，严禁出现“主人”称呼" in user_prompt
        assert "暴露/暗示主人身份" in user_prompt
        assert "只像普通群友一样自然用群昵称" in user_prompt

        # User prompt restores natural 主人 / 你 addressing & forbids nickname greeting
        assert (
            "private_diary 与 owner_brief 是直接写给主人本人看的。"
            "自然称呼「主人」，或用第二人称「你」；"
            "早安问候不要直接使用网名、群昵称或别名。"
            "提到主人自己的经历时，绝不能说「他/她」，"
            "也不要叫主人去围观自己的事。"
        ) in user_prompt
        assert "「你」或「机密测试主」" not in user_prompt
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_guard_empties_public_diary_with_literal_owner(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_snippet = "今天主人在群里发了一段绝密吐槽XYZ987"
    payload = json.dumps(
        {
            "title": "普通的一天",
            "mood": "轻松",
            "tier": "important",
            "public_diary": secret_snippet,
            "private_diary": "主人今天聊得很开心，我也跟着笑了。",
            "owner_brief": "主人早安，昨天你看起来心情不错呀。",
        },
        ensure_ascii=False,
    )
    db, manager, note, _ = await _make_manager(tmp_path, llm_content=payload)
    try:
        with caplog.at_level(logging.WARNING, logger="spectra.diary"):
            res = await manager._run_supervisor("2026-04-12", [note])

        assert res.public_diary == ""
        assert res.title == "普通的一天"
        assert res.mood == "轻松"
        assert res.private_diary == "主人今天聊得很开心，我也跟着笑了。"
        assert res.owner_brief == "主人早安，昨天你看起来心情不错呀。"

        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "2026-04-12" in warnings[0]
        assert "public_diary" in warnings[0]
        assert "XYZ987" not in warnings[0]
        assert secret_snippet not in warnings[0]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_guard_replaces_title_and_mood_containing_literal_owner(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    leaked_title = "陪主人逛街秘密标题ABC"
    leaked_mood = "想念主人秘密心情DEF"
    payload = json.dumps(
        {
            "title": leaked_title,
            "mood": leaked_mood,
            "tier": "heart",
            "public_diary": "今天大家在群里聊了好多有趣的话题。",
            "private_diary": "今天和主人聊天特别治愈。",
            "owner_brief": "主人早安，昨天聊得很开心！",
        },
        ensure_ascii=False,
    )
    db, manager, note, _ = await _make_manager(tmp_path, llm_content=payload)
    try:
        with caplog.at_level(logging.WARNING, logger="spectra.diary"):
            res = await manager._run_supervisor("2026-04-12", [note])

        assert "主人" not in res.title
        assert res.title == "2026-04-12 日记"
        assert "主人" not in res.mood
        assert res.mood == "平静"
        assert res.public_diary == "今天大家在群里聊了好多有趣的话题。"
        assert res.private_diary == "今天和主人聊天特别治愈。"
        assert res.owner_brief == "主人早安，昨天聊得很开心！"

        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "2026-04-12" in warnings[0]
        assert "title" in warnings[0]
        assert "mood" in warnings[0]
        assert "public_diary" not in warnings[0]
        assert "ABC" not in warnings[0]
        assert "DEF" not in warnings[0]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_guard_suppresses_owner_in_missing_public_diary_and_malformed_fallbacks(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Case 1: valid JSON missing public_diary -> fallback summary contains 主人
    fallback_summary = "今天主人在群里安利了一部超棒的新番FALLBACK1"
    payload_missing_pub = json.dumps(
        {
            "title": "热闹的夜晚",
            "mood": "开心",
            "tier": "normal",
            "private_diary": "主人推荐的新番我也好想看。",
            "owner_brief": "主人早安，昨天你安利的新番大家都很感兴趣。",
        },
        ensure_ascii=False,
    )
    db1, manager1, note1, _ = await _make_manager(
        tmp_path / "case1",
        llm_content=payload_missing_pub,
        note_summary=fallback_summary,
    )
    try:
        with caplog.at_level(logging.WARNING, logger="spectra.diary"):
            res1 = await manager1._run_supervisor("2026-04-12", [note1])

        assert res1.public_diary == ""
        assert res1.private_diary == "主人推荐的新番我也好想看。"
        assert res1.owner_brief == "主人早安，昨天你安利的新番大家都很感兴趣。"

        guard_warnings = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.WARNING and "public_diary" in r.getMessage()
        ]
        assert len(guard_warnings) == 1
        assert "2026-04-12" in guard_warnings[0]
        assert "FALLBACK1" not in guard_warnings[0]
    finally:
        await db1.close()

    caplog.clear()

    # Case 2: unparseable JSON where session note mood contains 主人
    db2, manager2, note2, _ = await _make_manager(
        tmp_path / "case2",
        llm_content="not valid json at all {{{",
        note_summary="今天和主人聊了很多私密心事FALLBACK2",
        note_mood="超想主人MOOD2",
    )
    try:
        with caplog.at_level(logging.WARNING, logger="spectra.diary"):
            res2 = await manager2._run_supervisor("2026-04-13", [note2])

        assert res2.public_diary == ""
        assert res2.title == "2026-04-13 日记"
        assert res2.mood == "平静"
        assert res2.private_diary == "今天和主人聊了很多私密心事FALLBACK2"

        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any("2026-04-13" in w and "mood" in w for w in warnings)
        assert all("MOOD2" not in w and "FALLBACK2" not in w for w in warnings)
    finally:
        await db2.close()


@pytest.mark.asyncio
async def test_guard_preserves_clean_public_fields_even_when_private_fields_say_owner(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clean_pub = "今天群里聊起新番，大家都很有兴致，我也顺手记了几部想看的。"
    clean_priv = "今天看到主人兴致勃勃地安利新番，我也跟着开心了一整晚。"
    clean_brief = "主人早安！昨天看你聊新番那么开心，今天也要元气满满哦。"
    payload = json.dumps(
        {
            "title": "微风与新番",
            "mood": "惬意",
            "tier": "important",
            "public_diary": clean_pub,
            "private_diary": clean_priv,
            "owner_brief": clean_brief,
        },
        ensure_ascii=False,
    )
    db, manager, note, _ = await _make_manager(tmp_path, llm_content=payload)
    try:
        with caplog.at_level(logging.WARNING, logger="spectra.diary"):
            res = await manager._run_supervisor("2026-04-12", [note])

        assert res.title == "微风与新番"
        assert res.mood == "惬意"
        assert res.tier == "important"
        assert res.public_diary == clean_pub
        assert res.private_diary == clean_priv
        assert res.owner_brief == clean_brief
        assert [r for r in caplog.records if r.levelno == logging.WARNING] == []
    finally:
        await db.close()
