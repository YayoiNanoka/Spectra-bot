"""Tests for PR #85: recent_focus removal, topic tail/backfill, 3-layer profile fitting,
first-person prompt upgrades, read-only current_affinity_tier, and sticker prompts.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from spectra.bot import SpectraBot
from spectra.config import (
    DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT,
    DEFAULT_GROUP_OBSERVATION_PROMPT,
    DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT,
    DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT,
    DEFAULT_PRIVATE_PROFILE_SYNTHESIS_PROMPT,
    DEFAULT_STICKER_JEV_NONE_CRITERIA,
    DEFAULT_STICKER_USAGE_PROMPT,
    AccessConfig,
    AppConfig,
    MemoryConfig,
    save_config,
)
from spectra.consolidation import ConsolidationResult, MemoryConsolidator
from spectra.db import Database
from spectra.diary import DiaryStore
from spectra.llm import LLMClient, LLMResponse
from spectra.memory import MemoryStore, _extract_public_brief_text
from spectra.messages import MessageStore
from spectra.profile_synthesis import ProfileSynthesisManager, _trunc
from spectra.sessions import SessionStore
from spectra.topics import TopicStore


def _chat_completion_json(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-pr85",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


def _make_llm(cfg: AppConfig, handler: Any) -> tuple[LLMClient, httpx.AsyncClient, Any]:
    from openai import AsyncOpenAI

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sdk = AsyncOpenAI(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        http_client=http_client,
    )
    return LLMClient(cfg.llm, openai_client=sdk), http_client, sdk


# ---------------------------------------------------------------------------
# 1. recent_focus runtime removal (prompts, search, dashboard API, webui.js)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recent_focus_removed_from_runtime_prompts_search_and_dashboard() -> None:
    async with Database(":memory:") as db:
        store = MemoryStore(db, MemoryConfig())
        await store.init()

        await store.patch_user_profile(
            "u1",
            aliases=["小明"],
            interaction_style="直爽",
            topic_preferences="Rust",
            relationship="熟人",
            recent_focus="独一无二近期焦点TOKEN_RF99",
            private_notes="私聊备注",
            now=1000,
        )
        # User with ONLY recent_focus should produce empty public brief/hint.
        await store.patch_user_profile(
            "u_rf_only",
            recent_focus="只有近期关注TOKEN_RFONLY",
            now=1001,
        )

        pub1 = await store.get_public_user_profile("u1")
        assert pub1 is not None
        assert "TOKEN_RF99" not in _extract_public_brief_text(pub1)
        assert "近期关注" not in _extract_public_brief_text(pub1)

        pub_only = await store.get_public_user_profile("u_rf_only")
        assert pub_only is not None
        assert _extract_public_brief_text(pub_only) == ""
        assert await store.render_public_user_hint("u_rf_only") == ""

        hint = await store.render_public_user_hint("u1")
        assert "TOKEN_RF99" not in hint
        assert "近期关注" not in hint

        priv = await store.render_private_profile("u1")
        assert "TOKEN_RF99" not in priv
        assert "近期关注" not in priv
        assert "私聊备注" in priv

        # Search must NOT match recent_focus.
        dash_search = await store.query_webui_memories(q="TOKEN_RF99")
        assert dash_search["users"] == []

        # Dashboard user payload must NOT expose recent_focus.
        dash_all = await store.query_webui_memories()
        assert len(dash_all["users"]) == 2
        for u in dash_all["users"]:
            assert "recent_focus" not in u


def test_webui_js_has_no_recent_focus_rendering() -> None:
    webui_js = (
        Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    ).read_text("utf-8")
    assert "recent_focus" not in webui_js


# ---------------------------------------------------------------------------
# 2. Topic tail truncation fix (>200 msgs) & startup unconsolidated backfill
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_topic_messages_returns_latest_tail_in_asc_order() -> None:
    async with Database(":memory:") as db:
        msg_store = MessageStore(db)
        topic_store = TopicStore(db)
        await msg_store.init()
        await topic_store.init()

        ids: list[int] = []
        for i in range(1, 215):
            mid = await msg_store.append_message(
                group_id="g1",
                user_id="u1",
                sender_name="小明",
                role="user",
                content=f"msg-{i}",
                created_at=1000 + i,
            )
            ids.append(mid)

        # Promote topic with first message, then assign all remaining messages.
        topic = await topic_store.promote_topic(
            "group:g1",
            [ids[0]],
            title="长话题",
            summary="测试超大话题尾段",
            current_seq=1,
            now=2000,
        )
        assert topic is not None
        for idx, mid in enumerate(ids[1:], start=2):
            await topic_store.assign_message(
                "group:g1", mid, idx, topic.id, sender_name="小明", now=2000 + idx
            )

        # Mark the very last message as recalled and add a dry-run message.
        await db.execute("UPDATE messages SET recalled = 1 WHERE id = ?", (ids[-1],))
        dry_id = await msg_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="dry-tail",
            created_at=3000,
            is_dry_run=True,
        )
        await topic_store.assign_message(
            "group:g1", dry_id, 999, topic.id, sender_name="小明", now=3000
        )

        # Default limit=200 must return latest 200 valid messages in ASC order.
        tail = await topic_store.get_topic_messages("g1", topic.id, limit=200)
        assert len(tail) == 200
        # 214 msgs, msg-214 recalled -> latest valid msg-213, oldest in tail msg-14.
        assert tail[0].content == "msg-14"
        assert tail[-1].content == "msg-213"
        assert [m.id for m in tail] == sorted(m.id for m in tail)

        # include_recalled=True & include_dry_run=True still respected.
        tail_all = await topic_store.get_topic_messages(
            "g1", topic.id, limit=5, include_dry_run=True, include_recalled=True
        )
        assert [m.content for m in tail_all] == [
            "msg-211",
            "msg-212",
            "msg-213",
            "msg-214",
            "dry-tail",
        ]


@pytest.mark.asyncio
async def test_backfill_unconsolidated_topics_window_limit_semaphore_and_dedup() -> (
    None
):
    now_ts = 1_700_000_000
    async with Database(":memory:") as db:
        msg_store = MessageStore(db)
        sess_store = SessionStore(db, msg_store, AppConfig().session)
        mem_store = MemoryStore(db, MemoryConfig())
        topic_store = TopicStore(db)
        await msg_store.init()
        await sess_store.init()
        await mem_store.init()
        await topic_store.init()

        async def _seed_archived_topic(
            gid: str, ended_at: int, *, consolidated: bool = False
        ) -> int:
            mid = await msg_store.append_message(
                group_id=gid,
                user_id="u1",
                sender_name="小明",
                role="user",
                content=f"hello-{gid}-{ended_at}",
                created_at=ended_at - 10,
            )
            topic = await topic_store.promote_topic(
                f"group:{gid}",
                [mid],
                title=f"topic-{gid}-{ended_at}",
                summary="s",
                current_seq=1,
                now=ended_at - 5,
            )
            assert topic is not None
            await db.execute(
                "UPDATE topics SET status = 'archived', ended_at = ?, "
                "consolidated = ? WHERE id = ?",
                (ended_at, 1 if consolidated else 0, topic.id),
            )
            return topic.id

        # 5 recent unconsolidated topics across 5 groups (within 7 days)
        recent_ids = [
            await _seed_archived_topic(f"g{i}", now_ts - i * 3600) for i in range(1, 6)
        ]
        # 1 old unconsolidated topic (> 7 days) -> excluded
        old_id = await _seed_archived_topic("g_old", now_ts - 8 * 86400)
        # 1 already consolidated recent topic -> excluded
        done_id = await _seed_archived_topic("g_done", now_ts - 100, consolidated=True)
        # 1 active topic -> excluded
        active_mid = await msg_store.append_message(
            group_id="g_act",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="active",
            created_at=now_ts - 50,
        )
        active_t = await topic_store.promote_topic(
            "group:g_act", [active_mid], title="active", summary="s", current_seq=1
        )
        assert active_t is not None

        # Verify TopicStore query window & limit
        listed = await topic_store.list_archived_unconsolidated_topics(
            min_ended_at=now_ts - 7 * 86400, limit=3
        )
        assert [t.id for t in listed] == recent_ids[:3]
        assert old_id not in [t.id for t in listed]
        assert done_id not in [t.id for t in listed]
        assert active_t.id not in [t.id for t in listed]

        # Verify Semaphore(2) concurrency limit and dedup in MemoryConsolidator
        cfg = AppConfig()
        cfg.memory.enabled = True
        cfg.memory.consolidation_enabled = True
        dummy_llm = AsyncMock()
        cons = MemoryConsolidator(
            config=cfg,
            message_store=msg_store,
            session_store=sess_store,
            memory_store=mem_store,
            llm_client=dummy_llm,
            time_fn=lambda: float(now_ts),
        )

        in_flight = 0
        max_in_flight = 0
        processed: list[int] = []
        gate = asyncio.Event()

        async def _fake_consolidate_topic(
            topic: Any, recs: Any, *, on_done: Any = None
        ) -> ConsolidationResult:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await gate.wait()
            processed.append(int(topic.id))
            if on_done is not None:
                await on_done(int(topic.id))
            in_flight -= 1
            return ConsolidationResult(session_key=topic.session_key, episode_id=0)

        cons.consolidate_topic = _fake_consolidate_topic  # type: ignore[method-assign]

        count1 = await cons.backfill_unconsolidated_topics(
            topic_store, max_age_days=7, limit=20
        )
        assert count1 == 5

        # Backfill again while all 5 are still enqueued/in-flight must dedup!
        count2 = await cons.backfill_unconsolidated_topics(
            topic_store, max_age_days=7, limit=20
        )
        assert count2 == 0

        await asyncio.sleep(0.05)
        assert in_flight == 2
        assert max_in_flight == 2

        gate.set()
        await cons.flush()
        assert max_in_flight == 2
        assert sorted(processed) == sorted(recent_ids)
        assert cons._enqueued_topic_ids == set()
        await cons.close()


@pytest.mark.asyncio
async def test_bot_start_triggers_nonblocking_topic_backfill(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.memory.enabled = True
    cfg.memory.consolidation_enabled = True
    cfg.diary.enabled = False
    cfg.proactive.enabled = False
    cfg.vision.enabled = False
    cfg.web_search.enabled = False
    cfg.stickers.enabled = False

    bot = SpectraBot(cfg)
    called = asyncio.Event()
    recorded_kwargs: dict[str, Any] = {}

    async with bot:
        assert bot._consolidator is not None
        assert bot._topic_store is not None
        # Wait briefly for the startup backfill task to finish cleanly.
        await asyncio.sleep(0.05)
        assert all(t.done() for t in bot._bg_tasks)

    # Also verify via spy that _run_startup_topic_backfill invokes backfill(7, 20).
    bot2 = SpectraBot(cfg)
    await bot2.start()
    try:
        assert bot2._consolidator is not None
        orig = bot2._consolidator.backfill_unconsolidated_topics

        async def _spy(
            topic_store: Any, *, max_age_days: int = 7, limit: int = 20
        ) -> int:
            recorded_kwargs["max_age_days"] = max_age_days
            recorded_kwargs["limit"] = limit
            called.set()
            return await orig(topic_store, max_age_days=max_age_days, limit=limit)

        bot2._consolidator.backfill_unconsolidated_topics = _spy  # type: ignore[method-assign]
        await bot2._run_startup_topic_backfill()
        assert called.is_set()
        assert recorded_kwargs == {"max_age_days": 7, "limit": 20}
    finally:
        await bot2.close()


# ---------------------------------------------------------------------------
# 3. Profile 3-layer truncation (_trunc + _fit_profile_text + default 160)
# ---------------------------------------------------------------------------


def test_trunc_sentence_clause_and_hard_fallback() -> None:
    # Under limit -> unchanged (stripped)
    assert _trunc("  短文本。 ", 20) == "短文本。"

    # Sentence-end punctuation within [int(limit*0.7), limit]
    s_sent = "他平时很爱写代码。周末经常去爬山。这里后面是超出长度上限的多余说明文字"
    res_sent = _trunc(s_sent, 20)
    assert res_sent == "他平时很爱写代码。周末经常去爬山。"
    assert len(res_sent) <= 20

    # Clause punctuation within [int(limit*0.7), limit] -> replace with 。, len <= limit
    s_clause = "他平时很爱写代码，周末经常去爬山，这里后面是超出长度上限的多余说明"
    res_clause = _trunc(s_clause, 20)
    assert res_clause == "他平时很爱写代码，周末经常去爬山。"
    assert len(res_clause) <= 20

    # Clause punctuation right at index limit - 1 -> replacing it with 。 stays <= limit
    s_edge = "一二三四五六七八九十一二三四五六七八九，超出"
    res_edge = _trunc(s_edge, 20)
    assert res_edge == "一二三四五六七八九十一二三四五六七八九。"
    assert len(res_edge) == 20

    # No punctuation in [int(limit*0.7), limit] -> hard fallback
    s_plain = "abcdefghijklmnopqrstuvwxyz0123456789"
    res_plain = _trunc(s_plain, 20)
    assert res_plain == s_plain[:20]
    assert len(res_plain) == 20


@pytest.mark.asyncio
async def test_fit_profile_text_zero_call_single_compress_and_fallback() -> None:
    cfg = AppConfig()
    assert cfg.memory.user_brief_profile_max_chars == 160

    calls: list[dict[str, Any]] = []
    mode = {"next": "short"}

    class FakeLLM:
        async def complete(
            self,
            messages: Any,
            *,
            effort: str = "default",
            session_key: str | None = None,
            scene: str = "",
            reasoning_effort_override: str | None = None,
            timeout_sec: float | None = None,
        ) -> LLMResponse:
            calls.append(
                {
                    "scene": scene,
                    "reasoning_effort_override": reasoning_effort_override,
                    "timeout_sec": timeout_sec,
                    "session_key": session_key,
                }
            )
            if mode["next"] == "short":
                return LLMResponse(
                    content="【称呼与性格】小张直爽。【跟我相处】爱和我开玩笑。"
                )
            if mode["next"] == "still_long":
                return LLMResponse(
                    content="【称呼与性格】小张非常直爽。平时喜欢打游戏。后面还有一堆依然超限的废话内容一直写个不停"
                )
            if mode["next"] == "empty":
                return LLMResponse(content="   ")
            raise RuntimeError("llm down")

    async with Database(":memory:") as db:
        msg_store = MessageStore(db)
        mem_store = MemoryStore(db, cfg.memory)
        await msg_store.init()
        await mem_store.init()
        mgr = ProfileSynthesisManager(
            config=cfg,
            message_store=msg_store,
            memory_store=mem_store,
            llm_client=FakeLLM(),  # type: ignore[arg-type]
        )

        # Case 1: Under limit -> ZERO LLM calls
        out_ok = await mgr._fit_profile_text(
            "短画像。", 30, kind="brief_profile", session_key="s1"
        )
        assert out_ok == "短画像。"
        assert len(calls) == 0

        # Case 2: Over limit -> 1 profile_compress call with reasoning_effort="none"
        long_text = (
            "【称呼与性格】小张非常直爽热情，平时喜欢在群里聊天和大家分享技术经验，"
            "也喜欢周末打游戏。"
        )
        mode["next"] = "short"
        out_comp = await mgr._fit_profile_text(
            long_text, 30, kind="brief_profile", session_key="s2"
        )
        assert len(calls) == 1
        assert calls[0]["scene"] == "profile_compress"
        assert calls[0]["reasoning_effort_override"] == "none"
        assert out_comp == "【称呼与性格】小张直爽。【跟我相处】爱和我开玩笑。"
        assert len(out_comp) <= 30

        # Case 3: Compressed still over limit -> NO 2nd LLM call, falls back to _trunc
        mode["next"] = "still_long"
        out_still = await mgr._fit_profile_text(
            long_text, 24, kind="brief_profile", session_key="s3"
        )
        assert len(calls) == 2
        assert len(out_still) <= 24
        assert out_still.endswith("。")

        # Case 4: LLM error -> silently falls back to original text -> sentence _trunc
        mode["next"] = "error"
        out_err = await mgr._fit_profile_text(
            "他爱写代码，爱看番，还喜欢半夜和大家聊动漫和电影，超长尾巴",
            25,
            kind="brief_profile",
            session_key="s4",
        )
        assert len(calls) == 3
        assert len(out_err) <= 25
        assert out_err.endswith("。")

        # Case 5: LLM empty response -> silently falls back to original text -> _trunc
        mode["next"] = "empty"
        out_empty = await mgr._fit_profile_text(
            "他爱写代码。爱看番。还喜欢半夜和大家聊动漫和电影",
            14,
            kind="brief_profile",
            session_key="s5",
        )
        assert len(calls) == 4
        assert len(out_empty) <= 14
        assert out_empty == "他爱写代码。爱看番。"


# ---------------------------------------------------------------------------
# 4. Read-only current_affinity_tier in group & private profile synthesis
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_profile_synthesis_injects_readonly_current_affinity_tier() -> None:
    cfg = AppConfig(access=AccessConfig(owner_qq="90001"))
    cfg.memory.enabled = True
    cfg.memory.profile_synthesis_enabled = True

    sent_payloads: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        user_msg = body["messages"][1]["content"]
        sent_payloads.append(json.loads(user_msg))
        if "users_to_update" in user_msg:
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    json.dumps(
                        {
                            "group_profile": "【群定位与氛围】活跃技术群。",
                            "user_brief_updates": [
                                {
                                    "user_id": "90001",
                                    "brief_profile": (
                                        "【称呼与性格】群主稳重。【稳定兴趣】写代码。"
                                        "【跟我相处】常带我一起玩。"
                                    ),
                                    "affinity_delta": 0,
                                },
                                {
                                    "user_id": "20002",
                                    "brief_profile": (
                                        "【称呼与性格】小李安静。【稳定兴趣】看番。"
                                    ),
                                    "affinity_delta": 0,
                                },
                            ],
                        },
                        ensure_ascii=False,
                    )
                ),
            )
        return httpx.Response(
            200,
            json=_chat_completion_json(
                json.dumps(
                    {
                        "detailed_profile": (
                            "【称呼与基本底色】主人温柔。"
                            "【稳定兴趣与生活重心】编程。"
                            "【跟他聊天要注意的】不用太拘谨。"
                            "【我跟他的相处默契】聊得很投机。"
                        ),
                        "affinity_delta": 0,
                    },
                    ensure_ascii=False,
                )
            ),
        )

    llm, http_c, sdk = _make_llm(cfg, handler)
    try:
        async with Database(":memory:") as db:
            msg_store = MessageStore(db)
            mem_store = MemoryStore(db, cfg.memory)
            await msg_store.init()
            await mem_store.init()

            # User 20002 score 45 -> "熟络"; owner 90001 defaults to 100 -> "信赖"
            await mem_store.set_user_affinity("20002", 45, now=1000.0)
            await mem_store.add_profile_observation(
                "group", group_id="g1", note="群里氛围轻松", now=1000
            )
            await mem_store.add_profile_observation(
                "user_public",
                group_id="g1",
                user_id="90001",
                aliases=["群主"],
                note="主动找我聊技术",
                now=1001,
            )
            await mem_store.add_profile_observation(
                "user_public",
                group_id="g1",
                user_id="20002",
                aliases=["小李"],
                note="喜欢聊新番",
                now=1002,
            )
            await mem_store.add_profile_observation(
                "user_private",
                user_id="90001",
                note="私聊聊了周末计划",
                now=1003,
            )

            mgr = ProfileSynthesisManager(
                config=cfg,
                message_store=msg_store,
                memory_store=mem_store,
                llm_client=llm,
                time_fn=lambda: 2000.0,
            )
            report = await mgr.run_once(force=True)
            assert report.groups_updated == 1
            assert report.user_briefs_updated == 2
            assert report.private_users_updated == 1

            assert len(sent_payloads) == 2
            grp_payload, priv_payload = sent_payloads
            by_uid = {u["user_id"]: u for u in grp_payload["users_to_update"]}
            assert by_uid["90001"]["current_affinity_tier"] == "信赖"
            assert by_uid["20002"]["current_affinity_tier"] == "熟络"
            # No raw numeric affinity scores leaked into payload
            for u in grp_payload["users_to_update"]:
                assert "affinity_score" not in u
                assert isinstance(u["current_affinity_tier"], str)

            assert priv_payload["current_affinity_tier"] == "信赖"
            assert "affinity_score" not in priv_payload
    finally:
        await sdk.close()
        await http_c.aclose()


# ---------------------------------------------------------------------------
# 5. Prompts, Diary header, Sticker dual-bottleneck fixes & config.example.json
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompts_diary_stickers_and_config_example_sync(tmp_path: Path) -> None:
    # 1. Observation prompt: capture attitude toward bot + anti-hallucination guardrail
    assert "优先捕捉互动态度" in DEFAULT_GROUP_OBSERVATION_PROMPT
    assert "{persona_name}(你)" in DEFAULT_GROUP_OBSERVATION_PROMPT
    assert "防脑补红线" in DEFAULT_GROUP_OBSERVATION_PROMPT
    assert "严禁把“没找你说话”脑补成“冷淡或讨厌你”" in DEFAULT_GROUP_OBSERVATION_PROMPT

    # 2. Group profile synthesis prompt: 【跟我相处】 + tier + guardrails + buffer
    assert "【跟我相处】" in DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT
    assert "current_affinity_tier" in DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT
    assert "严禁受现有 current_affinity_tier 档位惯性加减分" in (
        DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT
    )
    assert "约 120 字" in DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT
    assert "约 700 字" in DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT

    # 3. Private profile synthesis prompt: 4 sections (first-person last 2) + guardrails
    assert "【跟他聊天要注意的】" in DEFAULT_PRIVATE_PROFILE_SYNTHESIS_PROMPT
    assert "【我跟他的相处默契】" in DEFAULT_PRIVATE_PROFILE_SYNTHESIS_PROMPT
    assert "current_affinity_tier" in DEFAULT_PRIVATE_PROFILE_SYNTHESIS_PROMPT
    assert "严禁受现有 current_affinity_tier 档位惯性加减分" in (
        DEFAULT_PRIVATE_PROFILE_SYNTHESIS_PROMPT
    )

    # 4. Memory extract prompts: first-person 「我」 for direct interaction
    assert "第一人称「我」" in DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT
    assert "第一人称「我」" in DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT

    # 5. Diary impression header
    cfg = AppConfig()
    cfg.db.path = tmp_path / "diary.db"
    async with Database(cfg.db.path) as db:
        dstore = DiaryStore(db, cfg)
        await dstore.init()
        await dstore.upsert_daily_diary(
            diary_date="2026-06-01",
            title="晴天",
            mood="开心",
            tier="normal",
            public_diary="今天天气不错",
            private_diary="",
            owner_brief="",
            session_count=1,
        )
        imp = await dstore.render_fuzzy_impression(
            group_id="g1", is_owner=False, today_date="2026-06-02"
        )
        assert imp.startswith("【我这几天的日记印象】\n")
        assert imp.endswith("（以上是我近几天的大致印象，想细看某天调用 read_diary。）")

    # 6. Sticker dual-bottleneck fixes & calibrated none criteria (PR #117 / #137)
    assert "通用可见的表情或动作画面词" in DEFAULT_STICKER_USAGE_PROMPT
    assert "尾巴打卷" in DEFAULT_STICKER_USAGE_PROMPT
    assert "明显情绪冲突" in DEFAULT_STICKER_JEV_NONE_CRITERIA
    assert "本身均不是拒绝理由" in DEFAULT_STICKER_JEV_NONE_CRITERIA

    # 7. Zero forbidden words across updated prompts
    forbidden = re.compile(
        r"机器人|Spectra-bot|DeepSeek|Claude|鲸团|雷妮|小鲸鱼|大肥鱼|D指导"
    )
    for p in (
        DEFAULT_GROUP_OBSERVATION_PROMPT,
        DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT,
        DEFAULT_PRIVATE_PROFILE_SYNTHESIS_PROMPT,
        DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT,
        DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT,
        DEFAULT_STICKER_USAGE_PROMPT,
        DEFAULT_STICKER_JEV_NONE_CRITERIA,
    ):
        assert forbidden.search(p) is None


def test_config_example_json_byte_sync(tmp_path: Path) -> None:
    example_path = Path(__file__).resolve().parent.parent / "config.example.json"
    regenerated = tmp_path / "config.example.json"
    save_config(AppConfig(), regenerated)
    assert example_path.read_bytes() == regenerated.read_bytes()
