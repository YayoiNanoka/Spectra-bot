"""PR #72 regressions: PK inversion, identity anchor, gates, prompts & AnySearch."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import httpx
import pytest
from openai import AsyncOpenAI
from tenacity import wait_none

from spectra.bot import _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT, SpectraBot
from spectra.config import (
    DEFAULT_DIARY_JEV_WORTH_FALSE,
    DEFAULT_DIARY_JEV_WORTH_INSTRUCTIONS,
    DEFAULT_DIARY_JEV_WORTH_TRUE,
    DEFAULT_DIARY_SUBAGENT_SESSION_PROMPT,
    DEFAULT_DIRECTOR_PERSONA_CARD,
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT,
    DEFAULT_GROUP_OBSERVATION_PROMPT,
    DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT,
    DEFAULT_JEV_CONTINUITY_FALSE_CRITERIA,
    DEFAULT_JEV_CONTINUITY_INSTRUCTIONS,
    DEFAULT_JEV_CONTINUITY_TRUE_CRITERIA,
    DEFAULT_JEV_EFFORT_DEFAULT_CRITERIA,
    DEFAULT_JEV_EFFORT_HIGH_CRITERIA,
    DEFAULT_JEV_EFFORT_INSTRUCTIONS,
    DEFAULT_JEV_LOW_VALUE_FALSE,
    DEFAULT_JEV_LOW_VALUE_PROMPT,
    DEFAULT_JEV_LOW_VALUE_TRUE,
    DEFAULT_JEV_REPLY_FALSE_CRITERIA,
    DEFAULT_JEV_REPLY_INSTRUCTIONS,
    DEFAULT_JEV_REPLY_TRUE_CRITERIA,
    DEFAULT_JEV_RERANK_FALSE_CRITERIA,
    DEFAULT_JEV_RERANK_INSTRUCTIONS,
    DEFAULT_JEV_RERANK_TRUE_CRITERIA,
    DEFAULT_JEV_STILL_FITS_FALSE,
    DEFAULT_JEV_STILL_FITS_INSTRUCTIONS,
    DEFAULT_JEV_STILL_FITS_TRUE,
    DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT,
    DEFAULT_PRIVATE_OBSERVATION_PROMPT,
    DEFAULT_PRIVATE_PROFILE_SYNTHESIS_PROMPT,
    DEFAULT_STICKER_JEV_NONE_CRITERIA,
    DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS,
    DEFAULT_STICKER_USAGE_PROMPT,
    AppConfig,
    DatabaseConfig,
    DirectorConfig,
    GateConfig,
    JevConfig,
    LLMConfig,
    LoggingConfig,
    MemoryConfig,
    NapCatConfig,
    SessionConfig,
    SleepConfig,
    StickerConfig,
    TraceConfig,
    WebSearchConfig,
    WebUIConfig,
)
from spectra.consolidation import MemoryConsolidator
from spectra.db import Database
from spectra.diary import build_hourly_digest
from spectra.director import DirectorClient
from spectra.gate import GateDecision
from spectra.jev import JevClient
from spectra.llm import LLMClient
from spectra.memory import MemoryStore
from spectra.messages import MessageRecord, MessageStore
from spectra.napcat import InboundMessage
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.sessions import ClosedEpisode, SessionStore
from spectra.web_search import WebSearchToolkit

TZ = ZoneInfo("Asia/Shanghai")


def _chat_completion_json(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-pr72",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    }


def _make_llm_client(
    cfg: LLMConfig,
    handler: Any,
) -> tuple[LLMClient, httpx.AsyncClient, AsyncOpenAI]:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sdk_client = AsyncOpenAI(
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        http_client=http_client,
        max_retries=0,
    )
    llm = LLMClient(cfg, openai_client=sdk_client, retry_wait=wait_none())
    return llm, http_client, sdk_client


def _make_jev_client(
    cfg: JevConfig,
    handler: Any,
) -> tuple[JevClient, httpx.AsyncClient]:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    jev = JevClient(cfg, http_client=http_client)
    return jev, http_client


def _make_director_client(
    cfg: DirectorConfig,
    handler: Any,
) -> tuple[DirectorClient, httpx.AsyncClient]:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = DirectorClient(cfg, http_client=http_client, retry_wait=wait_none())
    return client, http_client


def _make_config(
    tmp_path: Path,
    *,
    low_value_check_enabled: bool = False,
    still_fits_enabled: bool = True,
) -> AppConfig:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    return AppConfig(
        db=DatabaseConfig(path=tmp_path / "bot.db"),
        napcat=NapCatConfig(bot_name="小鲸鱼", dry_run=False),
        llm=LLMConfig(
            base_url="https://api.example.test/v1",
            api_key="sk-test",
            model="gpt-4o-mini",
        ),
        jev=JevConfig(
            enabled=True,
            base_url="https://jev.example.test/decisions",
            api_key="jev-test",
            model="typesafe/jev-1.14",
            still_fits_enabled=still_fits_enabled,
            still_fits_skip_direct=False,
            still_fits_min_new_messages=1,
            still_fits_threshold=0.5,
            low_value_check_enabled=low_value_check_enabled,
            low_value_threshold=0.5,
        ),
        director=DirectorConfig(
            base_url="https://director.example.test/v1",
            api_key="dir-test",
            model="gpt-4o-mini",
            reasoning_effort="none",
        ),
        gate=GateConfig(proactive_mode="on"),
        session=SessionConfig(prompts_dir=prompts_dir, timezone="Asia/Shanghai"),
        sleep=SleepConfig(enabled=False),
        memory=MemoryConfig(enabled=False),
        stickers=StickerConfig(enabled=False),
        logging=LoggingConfig(file_path=tmp_path / "spectra.log"),
        trace=TraceConfig(
            enabled=True,
            path=tmp_path / "traces.jsonl",
            capture_payloads=True,
        ),
        webui=WebUIConfig(enabled=False),
    )


# ---------------------------------------------------------------------------
# 1. P0 PK Inversion: Director + Speaker + Jev post_draft end-to-end
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pk_inversion_director_speaker_and_jev_post_draft(
    tmp_path: Path,
) -> None:
    """Reproduce Batch A reply (id=105) > Batch B ([101..104]) across all 3 layers."""
    cfg = _make_config(tmp_path, low_value_check_enabled=False, still_fits_enabled=True)

    director_payloads: list[dict[str, Any]] = []
    speaker_payloads: list[dict[str, Any]] = []
    jev_payloads: list[dict[str, Any]] = []

    def dir_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        director_payloads.append(body)
        # Return reply so Speaker + Jev post_draft also execute on Batch B.
        decision = {
            "message_updates": [
                {
                    "msg_id": 101,
                    "topic_op": "none",
                    "topic_id": None,
                    "summary_update": None,
                    "title": None,
                    "summary": None,
                    "seed_msg_ids": [],
                }
            ],
            "decision": {
                "addressee": "to_self",
                "action": "reply",
                "target_msg_id": 104,
                "should_quote": False,
                "effort": "low",
                "reply_brief": {
                    "intent": "humor",
                    "direction": "顺嘴接一句三缺一梗",
                    "avoid": "不要复读",
                },
                "reason": "接梗",
            },
        }
        return httpx.Response(
            200, json=_chat_completion_json(json.dumps(decision, ensure_ascii=False))
        )

    def llm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        speaker_payloads.append(body)
        return httpx.Response(
            200,
            json=_chat_completion_json("诶 三个模型都凑齐了就把小鲸鱼落下了喵"),
        )

    def jev_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        jev_payloads.append(body)
        return httpx.Response(
            200,
            json={"answers": {"still_fits": {"probability": 0.12}}},
        )

    dir_client, dir_http = _make_director_client(cfg.director, dir_handler)
    llm_client, llm_http, llm_sdk = _make_llm_client(cfg.llm, llm_handler)
    jev_client, jev_http = _make_jev_client(cfg.jev, jev_handler)

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        jev_client=jev_client,
        director_client=dir_client,
    )
    await bot.start()
    try:
        assert bot.db is not None
        assert bot.message_store is not None
        assert bot.adapter is not None

        send_mock = AsyncMock(return_value=999)
        bot.adapter.send_reply = send_mock  # type: ignore[method-assign]

        gid = "665360915"
        ts0 = int(time.time()) - 40
        # Seed exact DB IDs:
        # 100 = Batch A user message
        # 101..104 = Batch B user messages (arrived while Batch A was running)
        # 105 = Batch A assistant reply persisted AFTER 101..104 (PK inversion!)
        rows_to_insert = [
            (100, gid, "10001", "Eksistere", "user", "[图片: 结算截图]", ts0, 1),
            (
                101,
                gid,
                "10001",
                "Eksistere",
                "user",
                "那我可不得不提这个了",
                ts0 + 3,
                2,
            ),
            (102, gid, "10001", "Eksistere", "user", "四号位汉娜这块", ts0 + 10, 3),
            (
                103,
                gid,
                "10002",
                "鲸团",
                "user",
                "Claude Kimi GLM 都上桌了",
                ts0 + 19,
                4,
            ),
            (104, gid, "10002", "鲸团", "user", "原来四号位就是汉娜", ts0 + 30, 5),
            (
                105,
                gid,
                "99999",
                "小鲸鱼",
                "assistant",
                "诶 这名字怎么全是别家AI的 唯独没有小鲸鱼是吧",
                ts0 + 36,
                6,
            ),
        ]
        for mid, g, uid, name, role, content, created_at, gseq in rows_to_insert:
            await bot.db.execute(
                "INSERT INTO messages "
                "(id, group_id, user_id, sender_name, role, content, created_at, "
                "group_seq, topic_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (mid, g, uid, name, role, content, created_at, gseq),
            )
        await bot.db.execute(
            "INSERT OR REPLACE INTO group_seq_counters (group_id, last_seq) "
            "VALUES (?, ?)",
            (gid, 6),
        )

        batch_b = tuple(
            InboundMessage(
                db_id=mid,
                group_id=gid,
                user_id=uid,
                self_id="99999",
                sender_name=name,
                content=content,
                timestamp=created_at,
                message_id=str(mid),
                is_mentioned_bot=False,
                starts_with_at_other=False,
            )
            for mid, _g, uid, name, _role, content, created_at, _gseq in rows_to_insert[
                1:5
            ]
        )

        assert bot._gate is not None
        bot._gate.record_group_reply(
            gid,
            reply_kind="mentioned",
            proactive=False,
            target_user_id="10002",
            reply_db_id=102,
            dry_run=False,
        )
        await bot._process_director_batch(gid, batch_b)

        # --- Layer 1: Director ---
        assert len(director_payloads) == 1
        dir_msgs = director_payloads[0]["messages"]
        # Stage 2 history must strictly stay <= batch_min_id - 1 (id=100 only),
        # never injecting id=105 into Stage 2 (zero Prefix Cache jitter).
        stage2_and_3 = dir_msgs[1:]
        assert any("#100" in m["content"] for m in stage2_and_3)
        assert not any(m["role"] == "assistant" for m in stage2_and_3)
        # Extract Stage 3 JSON payload from the final user message.
        final_dir_user = dir_msgs[-1]["content"]
        marker = "【当前场控台状态 JSON】\n"
        stage3_raw = (
            final_dir_user.split(marker, 1)[1]
            if marker in final_dir_user
            else final_dir_user
        )
        stage3 = json.loads(stage3_raw)
        assert "just_sent_self_replies" in stage3
        assert len(stage3["just_sent_self_replies"]) == 1
        js = stage3["just_sent_self_replies"][0]
        assert js["id"] == 105
        assert "唯独没有小鲸鱼" in js["content"]
        assert "created_at" not in js
        assert "group_seq" not in js
        assert js["note"] == "晚于整批"
        # Unassigned consistency: 105 (topic_id IS NULL) is in unassigned_msg_ids
        # and NOT duplicated into unassigned_messages.
        assert 105 in stage3["unassigned_msg_ids"]
        assert all(m["id"] != 105 for m in stage3.get("unassigned_messages", []))

        # --- Layer 2: Speaker ---
        assert len(speaker_payloads) == 1
        spk_msgs = speaker_payloads[0]["messages"]
        # Speaker MUST see id=105 as an assistant turn!
        assistant_turns = [m for m in spk_msgs if m["role"] == "assistant"]
        assert any("唯独没有小鲸鱼" in m["content"] for m in assistant_turns)
        # Trailing message MUST be role="user" (carrying <system-reminder>),
        # NEVER ending on role="assistant".
        assert spk_msgs[-1]["role"] == "user"
        assert "<system-reminder>" in spk_msgs[-1]["content"]
        assert "唯独没有小鲸鱼" not in spk_msgs[-1]["content"]

        # --- Layer 3: Jev post_draft ---
        # Even with low_value_check_enabled=False and zero new user msgs after 104,
        # later_assistant_msgs (#105) triggers still_fits and is visible in recent!
        assert len(jev_payloads) == 1
        jev_state = jev_payloads[0]["state"]
        assert "still_fits" in jev_payloads[0]["questions"]
        sf_instructions = jev_payloads[0]["questions"]["still_fits"]["instructions"]
        assert "{bot_name}" not in sf_instructions
        assert "小鲸鱼(你)" in sf_instructions
        assert "meaningful" not in jev_payloads[0]["questions"]
        recent = jev_state.get("recent_messages", [])
        assert any(
            "[小鲸鱼(你)]:" in line and "唯独没有小鲸鱼" in line for line in recent
        )
        # Reply was cancelled by still_fits=0.12 -> never sent!
        send_mock.assert_not_awaited()
    finally:
        await bot.close()
        await dir_http.aclose()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


@pytest.mark.asyncio
async def test_pk_inversion_batch_interleaved_just_sent_note_and_group_seq(
    tmp_path: Path,
) -> None:
    """Batch-interleaved reply (#103 in [#101, #104]) gets accurate interleaved note."""
    cfg = _make_config(tmp_path)
    director_payloads: list[dict[str, Any]] = []

    def dir_handler(req: httpx.Request) -> httpx.Response:
        director_payloads.append(json.loads(req.content.decode("utf-8")))
        decision = {
            "message_updates": [],
            "decision": {
                "addressee": "open_to_group",
                "action": "ignore",
                "reason": "观察",
            },
        }
        return httpx.Response(
            200, json=_chat_completion_json(json.dumps(decision, ensure_ascii=False))
        )

    dir_client, dir_http = _make_director_client(cfg.director, dir_handler)
    llm_client, llm_http, llm_sdk = _make_llm_client(
        cfg.llm, lambda _r: httpx.Response(200, json=_chat_completion_json("ok"))
    )
    bot = SpectraBot(cfg, llm_client=llm_client, director_client=dir_client)
    await bot.start()
    try:
        assert bot.db is not None
        assert bot.message_store is not None
        gid = "665360916"
        ts0 = int(time.time()) - 20
        rows = [
            (101, gid, "10001", "Alice", "user", "第一句", ts0, 1),
            (103, gid, "99999", "小鲸鱼", "assistant", "我刚接了一句", ts0 + 2, 2),
            (104, gid, "10002", "Bob", "user", "哈哈小鲸鱼说得对", ts0 + 4, 3),
        ]
        for mid, g, uid, name, role, content, created_at, gseq in rows:
            await bot.db.execute(
                "INSERT INTO messages "
                "(id, group_id, user_id, sender_name, role, content, created_at, "
                "group_seq, topic_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (mid, g, uid, name, role, content, created_at, gseq),
            )
        await bot.db.execute(
            "INSERT OR REPLACE INTO group_seq_counters (group_id, last_seq) "
            "VALUES (?, ?)",
            (gid, 3),
        )
        batch = (
            InboundMessage(
                db_id=101,
                group_id=gid,
                user_id="10001",
                self_id="99999",
                sender_name="Alice",
                content="第一句",
                timestamp=ts0,
                message_id="101",
                is_mentioned_bot=False,
                starts_with_at_other=False,
            ),
            InboundMessage(
                db_id=104,
                group_id=gid,
                user_id="10002",
                self_id="99999",
                sender_name="Bob",
                content="哈哈小鲸鱼说得对",
                timestamp=ts0 + 4,
                message_id="104",
                is_mentioned_bot=False,
                starts_with_at_other=False,
            ),
        )
        await bot._process_director_batch(gid, batch)
        assert len(director_payloads) == 1
        final_user = director_payloads[0]["messages"][-1]["content"]
        marker = "【当前场控台状态 JSON】\n"
        stage3 = json.loads(
            final_user.split(marker, 1)[1] if marker in final_user else final_user
        )
        js = stage3["just_sent_self_replies"][0]
        assert js["id"] == 103
        assert "group_seq" not in js
        assert "created_at" not in js
        assert js["note"] == "穿插于本批"

        # P2-1: get_group_assistant_messages_after returns newest `limit` in ASC order.
        await bot.message_store.append_message(
            group_id=gid,
            user_id="99999",
            sender_name="小鲸鱼",
            role="assistant",
            content="回复2",
            created_at=ts0 + 6,
        )
        id3 = await bot.message_store.append_message(
            group_id=gid,
            user_id="99999",
            sender_name="小鲸鱼",
            role="assistant",
            content="回复3",
            created_at=ts0 + 7,
        )
        latest_two = await bot.message_store.get_group_assistant_messages_after(
            gid, after_id=100, limit=2
        )
        assert [r.content for r in latest_two] == ["回复2", "回复3"]
        assert latest_two[-1].id == id3
    finally:
        await bot.close()
        await dir_http.aclose()
        await llm_sdk.close()
        await llm_http.aclose()


@pytest.mark.asyncio
async def test_speaker_compaction_anchor_unaffected_by_later_assistant_row(
    tmp_path: Path,
) -> None:
    """prepare_director_group_context window anchor ignores id > batch_max_id."""
    cfg = SessionConfig(
        prompts_dir=tmp_path / "prompts",
        group_context_max_messages=10,
        group_context_keep_messages=4,
    )
    async with Database(":memory:") as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, cfg)
        await sess_store.init()

        gid = "70001"
        ts = 1700000000
        ids: list[int] = []
        for i in range(11):
            mid = await msg_store.append_message(
                group_id=gid,
                user_id="1001",
                sender_name="Alice",
                role="user",
                content=f"msg-{i}",
                created_at=ts + i,
            )
            ids.append(mid)
        # Seed session at ids[0]
        await sess_store.get_or_create(f"group:{gid}", now=ts)
        await db.execute(
            "UPDATE sessions SET window_start_id = ?, last_message_at = ? "
            "WHERE session_key = ?",
            (ids[0], ts + 1, f"group:{gid}"),
        )
        # Insert an assistant reply with id > batch_max_id (ids[10])
        later_aid = await msg_store.append_message(
            group_id=gid,
            user_id="99999",
            sender_name="小鲸鱼",
            role="assistant",
            content="刚发完的回复",
            created_at=ts + 20,
        )
        assert later_aid > ids[10]

        batch = (
            InboundMessage(
                db_id=ids[10],
                group_id=gid,
                user_id="1001",
                self_id="99999",
                sender_name="Alice",
                content="msg-10",
                timestamp=ts + 10,
                message_id="m10",
                is_mentioned_bot=False,
                starts_with_at_other=False,
            ),
        )
        state = await sess_store.prepare_director_group_context(
            session_key=f"group:{gid}",
            group_id=gid,
            batch_messages=batch,
            now=ts + 10,
        )
        # 11 user messages > max(10) -> keeps last 4 of [ids[0..10]] => ids[7].
        assert state.compacted is True
        assert state.session.window_start_id == ids[7]

        # Build messages with no dynamic_reminder -> must still end with user!
        built = await sess_store.build_director_group_messages(
            session=state.session,
            group_id=gid,
            system_prompt="你是小鲸鱼",
            up_to_id=ids[10],
            dynamic_reminder="",
        )
        assert any(
            m["role"] == "assistant" and "刚发完的回复" in m["content"] for m in built
        )
        assert built[-1]["role"] == "user"

        # P1-1: legacy build_context must NOT leak id > up_to_id assistant rows.
        legacy_built = await sess_store.build_context(
            session_key=f"group:{gid}",
            group_id=gid,
            user_id="1001",
            system_prompt="你是小鲸鱼",
            up_to_id=ids[10],
            min_keep_id=ids[0],
            now=ts + 10,
        )
        assert legacy_built[-1]["role"] == "user"
        assert not any("刚发完的回复" in m["content"] for m in legacy_built)


@pytest.mark.asyncio
async def test_jev_post_draft_fallback_recent_when_context_slice_empty(
    tmp_path: Path,
) -> None:
    """Fallback DB query stays <= up_to_id and never mixes new_user_msgs into recent."""
    cfg = _make_config(tmp_path, low_value_check_enabled=True, still_fits_enabled=True)
    jev_calls: list[dict[str, Any]] = []

    def llm_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion_json("哈哈确实"))

    def jev_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        jev_calls.append(body)
        return httpx.Response(
            200,
            json={
                "answers": {
                    "still_fits": {"probability": 0.9},
                    "meaningful": {"probability": 0.1},
                }
            },
        )

    llm, llm_http, llm_sdk = _make_llm_client(cfg.llm, llm_handler)
    jev, jev_http = _make_jev_client(cfg.jev, jev_handler)
    bot = SpectraBot(cfg, llm_client=llm, jev_client=jev)
    await bot.start()
    try:
        assert bot.message_store is not None
        assert bot.session_store is not None
        assert bot.adapter is not None
        bot.adapter.send_reply = AsyncMock(return_value=1)  # type: ignore[method-assign]

        gid = "70002"
        ts = int(time.time())
        # Earlier assistant reply exists in DB before current window_start_id.
        await bot.message_store.append_message(
            group_id=gid,
            user_id="99999",
            sender_name="小鲸鱼",
            role="assistant",
            content="我刚才已经说过这句了",
            created_at=ts - 10,
        )
        uid_msg = await bot.message_store.append_message(
            group_id=gid,
            user_id="1001",
            sender_name="Alice",
            role="user",
            content="今天天气不错",
            created_at=ts,
        )
        # Seed 8 future user messages (id > up_to_id) that must NOT enter recent!
        for i in range(8):
            await bot.message_store.append_message(
                group_id=gid,
                user_id="1002",
                sender_name="Bob",
                role="user",
                content=f"未来新消息-{i}",
                created_at=ts + 1 + i,
            )
        # Start window strictly at uid_msg so context_messages[prefix_len:-1] is [].
        await bot.session_store.get_or_create(f"group:{gid}", now=ts)
        await bot.session_store.update_window(
            f"group:{gid}", window_start_id=uid_msg, now=ts
        )
        msg = InboundMessage(
            db_id=uid_msg,
            group_id=gid,
            user_id="1001",
            self_id="99999",
            sender_name="Alice",
            content="今天天气不错",
            timestamp=ts,
            message_id="m1",
            is_mentioned_bot=False,
            starts_with_at_other=False,
        )
        decision = GateDecision(
            f"group:{gid}",
            gid,
            "1001",
            "99999",
            "m1",
            (msg,),
            False,
            True,
            False,
            "default",
            "jev_proactive",
        )
        sent = await bot._handle_trigger_locked(decision)
        assert sent is False
        assert len(jev_calls) == 1
        assert "meaningful" in jev_calls[0]["questions"]
        assert "still_fits" in jev_calls[0]["questions"]
        sf_instr = jev_calls[0]["questions"]["still_fits"]["instructions"]
        assert "{bot_name}" not in sf_instr
        assert "小鲸鱼(你)" in sf_instr
        recent = jev_calls[0]["state"].get("recent_messages", [])
        assert any(
            "[小鲸鱼(你)]:" in line and "我刚才已经说过这句了" in line
            for line in recent
        )
        assert not any("未来新消息-" in line for line in recent)
        new_msgs = jev_calls[0]["state"].get("new_messages", [])
        assert len(new_msgs) == 8
    finally:
        await bot.close()
        await llm_sdk.close()
        await llm_http.aclose()
        await jev_http.aclose()


# ---------------------------------------------------------------------------
# 2. low_value_check_enabled default False + Stickers send_probability 1.0
# ---------------------------------------------------------------------------


def test_default_config_flags_and_no_forbidden_robot_word() -> None:
    assert JevConfig().low_value_check_enabled is False
    assert StickerConfig().send_probability == pytest.approx(1.0)

    example_path = Path(__file__).resolve().parent.parent / "config.example.json"
    raw = json.loads(example_path.read_text(encoding="utf-8"))
    assert raw["jev"]["low_value_check_enabled"] is False
    assert raw["stickers"]["send_probability"] == pytest.approx(1.0)

    all_default_prompts = (
        DEFAULT_JEV_REPLY_INSTRUCTIONS,
        DEFAULT_JEV_REPLY_TRUE_CRITERIA,
        DEFAULT_JEV_REPLY_FALSE_CRITERIA,
        DEFAULT_JEV_EFFORT_INSTRUCTIONS,
        DEFAULT_JEV_EFFORT_DEFAULT_CRITERIA,
        DEFAULT_JEV_EFFORT_HIGH_CRITERIA,
        DEFAULT_JEV_CONTINUITY_INSTRUCTIONS,
        DEFAULT_JEV_CONTINUITY_TRUE_CRITERIA,
        DEFAULT_JEV_CONTINUITY_FALSE_CRITERIA,
        DEFAULT_JEV_RERANK_INSTRUCTIONS,
        DEFAULT_JEV_RERANK_TRUE_CRITERIA,
        DEFAULT_JEV_RERANK_FALSE_CRITERIA,
        DEFAULT_JEV_STILL_FITS_INSTRUCTIONS,
        DEFAULT_JEV_STILL_FITS_TRUE,
        DEFAULT_JEV_STILL_FITS_FALSE,
        DEFAULT_JEV_LOW_VALUE_PROMPT,
        DEFAULT_JEV_LOW_VALUE_TRUE,
        DEFAULT_JEV_LOW_VALUE_FALSE,
        DEFAULT_DIRECTOR_PERSONA_CARD,
        DEFAULT_DIRECTOR_SYSTEM_PROMPT,
        DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
        DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT,
        DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT,
        DEFAULT_GROUP_OBSERVATION_PROMPT,
        DEFAULT_PRIVATE_OBSERVATION_PROMPT,
        DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT,
        DEFAULT_PRIVATE_PROFILE_SYNTHESIS_PROMPT,
        DEFAULT_STICKER_USAGE_PROMPT,
        DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS,
        DEFAULT_STICKER_JEV_NONE_CRITERIA,
        DEFAULT_DIARY_JEV_WORTH_INSTRUCTIONS,
        DEFAULT_DIARY_JEV_WORTH_TRUE,
        DEFAULT_DIARY_JEV_WORTH_FALSE,
        DEFAULT_DIARY_SUBAGENT_SESSION_PROMPT,
    )
    for text in all_default_prompts:
        assert "机器人" not in text
        assert "Spectra-bot" not in text
    assert "Spectra-bot" not in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT


# ---------------------------------------------------------------------------
# 3. Identity anchor {bot_name}(你) across consolidation, diary & profile synth
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_identity_anchor_in_consolidation_observation_diary_and_synth(
    tmp_path: Path,
) -> None:
    # Diary digest
    t0 = int(datetime(2026, 5, 4, 12, 0, tzinfo=UTC).timestamp())
    digest = build_hourly_digest(
        [
            MessageRecord(1, "g1", "1001", "鲸团", "user", "我打了389伤害", t0),
            MessageRecord(2, "g1", "99999", "Spectra", "assistant", "好猛", t0 + 10),
        ],
        bot_name="小鲸鱼",
        tz=TZ,
        samples_per_hour=4,
        max_chars=500,
    )
    assert "[20:00 鲸团]: 我打了389伤害" in digest
    assert "[20:00 小鲸鱼(你)]: 好猛" in digest

    # Consolidation transcript & observation prompt {persona_name} rendering
    cfg = _make_config(tmp_path)
    cfg.memory.enabled = True
    captured: list[list[dict[str, Any]]] = []

    def llm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured.append(body["messages"])
        if len(captured) == 1:
            return httpx.Response(
                200, json=_chat_completion_json('{"memory_ops":[],"jargon_ops":[]}')
            )
        return httpx.Response(
            200,
            json=_chat_completion_json('{"group_note":"群里很活跃","user_notes":[]}'),
        )

    llm, llm_http, llm_sdk = _make_llm_client(cfg.llm, llm_handler)
    try:
        async with Database(":memory:") as db:
            msg_store = MessageStore(db)
            sess_store = SessionStore(db, msg_store, cfg.session)
            mem_store = MemoryStore(db, cfg.memory)
            await msg_store.init()
            await sess_store.init()
            await mem_store.init()

            m1 = await msg_store.append_message(
                group_id="g1",
                user_id="1001",
                sender_name="鲸团",
                role="user",
                content="我今天通关了",
                created_at=t0,
            )
            m2 = await msg_store.append_message(
                group_id="g1",
                user_id="99999",
                sender_name="小鲸鱼",
                role="assistant",
                content="厉害呀",
                created_at=t0 + 5,
            )
            cons = MemoryConsolidator(
                config=cfg,
                message_store=msg_store,
                session_store=sess_store,
                memory_store=mem_store,
                llm_client=llm,
            )
            await cons.consolidate_episode(
                ClosedEpisode("group:g1", "g1", "1001", 1, m1, m2, t0 + 10)
            )

            assert len(captured) == 2
            assert "小鲸鱼(你): 厉害呀" in captured[0][0]["content"]
            assert "小鲸鱼(你)" in captured[0][1]["content"]
            assert "严禁认领" in captured[0][1]["content"]
            assert "角色「小鲸鱼」" in captured[1][1]["content"]
            assert "Spectra-bot" not in captured[1][1]["content"]
            assert "小鲸鱼(你)" in captured[1][1]["content"]

            # Profile synthesis replaces {persona_name}
            synth_reqs: list[list[dict[str, Any]]] = []

            def synth_handler(req: httpx.Request) -> httpx.Response:
                body = json.loads(req.content.decode("utf-8"))
                synth_reqs.append(body["messages"])
                return httpx.Response(
                    200,
                    json=_chat_completion_json(
                        '{"group_profile":"【群定位与氛围】活跃","user_brief_updates":[]}'
                    ),
                )

            s_llm, s_http, s_sdk = _make_llm_client(cfg.llm, synth_handler)
            try:
                mgr = ProfileSynthesisManager(
                    config=cfg,
                    message_store=msg_store,
                    memory_store=mem_store,
                    llm_client=s_llm,
                )
                await mgr.run_once(force=True)
                assert len(synth_reqs) == 1
                assert "角色「小鲸鱼」" in synth_reqs[0][0]["content"]
                assert "Spectra-bot" not in synth_reqs[0][0]["content"]
            finally:
                await s_sdk.close()
                await s_http.aclose()
    finally:
        await llm_sdk.close()
        await llm_http.aclose()


# ---------------------------------------------------------------------------
# 4-7. Prompts: honesty, fact-checking, soft screenshot/question & stickers
# ---------------------------------------------------------------------------


def test_prompts_cover_honesty_fact_check_soft_style_and_stickers() -> None:
    # Item 4: Director 摇人开黑 ignore + Speaker physical capability honesty
    assert "四缺一" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    assert "yy" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    assert "只在群里文字聊天" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "云观众" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT

    # Item 5: Speaker fact-checking & no-hallucination + [NO_REPLY] preserved
    assert "搜索/查证工具" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "绝不硬编" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "[NO_REPLY]" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT

    # Item 6: PR #80 decoupling & soft prompt for screenshot reading / interrogation
    assert "just_sent_self_replies" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "严禁代写台词或句式" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "默认留空字符串" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "不凭截图念面板说明书" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "换词复述" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT

    # Item 7: Sticker usage rules
    assert "每轮最多带 1 个" in DEFAULT_STICKER_USAGE_PROMPT
    assert "[动画表情]" in DEFAULT_STICKER_USAGE_PROMPT
    assert "[表情包: ...]" in DEFAULT_STICKER_USAGE_PROMPT


# ---------------------------------------------------------------------------
# 8. AnySearch zone parameter compatibility ("cn" / "intl" only, no "global")
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_anysearch_zone_schema_and_validation_drop_global() -> None:
    sent_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"code": 0, "data": {"results": []}})

    cfg = WebSearchConfig(enabled=True, provider="anysearch", anysearch_keys=[])
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    toolkit = WebSearchToolkit(cfg, http_client=http_client)
    try:
        tool = {t.name: t for t in toolkit.build_tools()}["web_search_anysearch"]
        zone_desc = tool.parameters["properties"]["zone"]["description"]
        assert '"cn"' in zone_desc
        assert '"intl"' in zone_desc
        assert '"global"' not in zone_desc

        await tool.handler(query="test global", zone="global")
        await tool.handler(query="test cn", zone="cn")
        await tool.handler(query="test intl", zone="intl")

        assert "zone" not in sent_payloads[0]
        assert sent_payloads[1]["zone"] == "cn"
        assert sent_payloads[2]["zone"] == "intl"
    finally:
        await http_client.aclose()
