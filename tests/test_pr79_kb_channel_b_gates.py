"""Tests for PR #79: KB Channel B wiring, Channel A gates, GC keepalive & P2 fixes."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from spectra.config import AppConfig, KBConfig
from spectra.db import Database
from spectra.kb import (
    _STICKY_TTL_SECONDS,
    BOT_ASK_EVIDENCE_REF,
    HIT_EVIDENCE_REF,
    KBSourceMessage,
    KBWebDistiller,
    KnowledgeBase,
    is_question_text,
    kb_day,
    validate_usage_quotes,
)
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.web_search import WebCache, norm

_UTC8 = timezone(timedelta(hours=8))


def _ts(y: int, m: int, d: int, h: int = 12, minute: int = 0) -> int:
    return int(datetime(y, m, d, h, minute, tzinfo=_UTC8).timestamp())


class _FakeLLM:
    def __init__(self, responses: list[str] | Any) -> None:
        self._responses = list(responses) if isinstance(responses, list) else responses
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> SimpleNamespace:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if callable(self._responses):
            return SimpleNamespace(content=self._responses(messages, kwargs))
        if not self._responses:
            return SimpleNamespace(content="{}")
        return SimpleNamespace(content=self._responses.pop(0))


class _FakeWebSearch:
    def __init__(self, results_by_query: dict[str, str] | None = None) -> None:
        self._results = results_by_query or {}
        self.queries: list[str] = []
        self.cleanup_calls: int = 0

    async def search(self, query: str, max_results: int = 5) -> str:
        self.queries.append(query)
        return self._results.get(query, self._results.get(norm(query), ""))

    async def cleanup_cache(self, **kwargs: Any) -> int:
        self.cleanup_calls += 1
        return 2

    def build_tools(self) -> tuple[Any, ...]:
        return ()


# ---------------------------------------------------------------------------
# P0-2: KBWebDistiller E2E (promote, public_ref fallback, refresh, shadow, cap)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_distiller_promotes_eligible_from_cache_and_skips_ineligible(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        cache = WebCache(db)
        await cache.init()
        msg_store = MessageStore(db)
        await msg_store.init()

        d1 = _ts(2026, 12, 10, 12)
        d2 = _ts(2026, 12, 11, 12)
        m1 = await msg_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="A",
            role="user",
            content="星穹铁道新活动好肝",
            created_at=d1,
        )
        m2 = await msg_store.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="B",
            role="user",
            content="星穹铁道我也刚打完",
            created_at=d2,
        )
        # Eligible: 2 users across 2 kb_days.
        await kb.record_search_evidence(
            group_id="g1", subject="星穹铁道", user_id="u1", msg_id=m1, now=d1
        )
        await kb.record_search_evidence(
            group_id="g1", subject="星穹铁道", user_id="u2", msg_id=m2, now=d2
        )
        # Ineligible: only 1 user on 1 day.
        await kb.record_search_evidence(
            group_id="g1", subject="只搜一次词", user_id="u1", now=d2
        )
        await cache.put(
            "tavily",
            "星穹铁道",
            json.dumps(
                {
                    "results": [
                        {
                            "url": "https://zh.moegirl.org.cn/崩坏：星穹铁道",
                            "title": "崩坏：星穹铁道",
                            "snippet": "米哈游开发的银河冒险回合制RPG游戏。",
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            fetched_at=d2,
        )

        llm = _FakeLLM(
            [
                json.dumps(
                    {
                        "canonical_name": "崩坏：星穹铁道",
                        "card": "米哈游开发的银河冒险题材回合制RPG游戏。",
                        "same_referent": "yes",
                        "aliases": ["星铁", "星"],
                    },
                    ensure_ascii=False,
                )
            ]
        )
        ws = _FakeWebSearch()
        distiller = KBWebDistiller(kb, db, llm_client=llm, web_search=ws)

        with caplog.at_level(logging.INFO, logger="spectra.kb"):
            report = await distiller.run_web_distillation_once(now=d2 + 100)

        assert report.attempted == 1
        assert report.created == 1
        assert report.searches_used == 0  # served from web_cache
        assert ws.queries == []
        assert "KB web distillation completed" in caplog.text

        ents, total = await kb.list_entities(scope="global", basis="web")
        assert total == 1
        assert ents[0].name == "崩坏：星穹铁道"
        assert "星" not in ents[0].aliases  # single-char filtered


@pytest.mark.asyncio
async def test_web_distiller_public_ref_fallback_and_shadow() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        cache = WebCache(db)
        await cache.init()
        msg_store = MessageStore(db)
        await msg_store.init()

        d1 = _ts(2026, 12, 10, 12)
        d2 = _ts(2026, 12, 11, 12)

        # Case 1: single-hit public_ref with web miss -> fallback to usage candidate.
        m1 = await msg_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="A",
            role="user",
            content="今晚一起吃量子土豆吧",
            created_at=d1,
        )
        await kb.ingest_group_candidate(
            group_id="g1",
            term="量子土豆",
            meaning="外部词",
            kind="public_ref",
            source_messages=[
                KBSourceMessage(m1, "u1", "user", "今晚一起吃量子土豆吧", d1)
            ],
            now=d1,
        )

        # Case 2: public_ref colliding with global card (same_referent='no').
        gid_ent, _ = await kb.upsert_entity(
            scope="global",
            name="煤球",
            card="燃煤压制成的球形燃料",
            basis="web",
            verified=True,
            now=d1 - 100 * 86400,  # stale so not skipped by fresh-global guard
        )
        m2 = await msg_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="A",
            role="user",
            content="煤球今天又偷吃小鱼干了",
            created_at=d2,
        )
        await kb.ingest_group_candidate(
            group_id="g1",
            term="煤球",
            meaning="外号",
            kind="public_ref",
            source_messages=[
                KBSourceMessage(m2, "u1", "user", "煤球今天又偷吃小鱼干了", d2)
            ],
            now=d2,
        )
        await cache.put(
            "tavily",
            "煤球",
            json.dumps(
                {
                    "results": [
                        {
                            "url": "https://zh.wikipedia.org/wiki/煤球",
                            "title": "煤球",
                            "snippet": "传统蜂窝煤和球形煤炭燃料。",
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            fetched_at=d2,
        )

        def _llm_responder(
            messages: list[dict[str, Any]], kwargs: dict[str, Any]
        ) -> str:
            scene = kwargs.get("scene", "")
            user_txt = messages[-1]["content"]
            if scene == "kb_web_distill":
                return json.dumps(
                    {
                        "canonical_name": "煤球",
                        "card": "燃料",
                        "same_referent": "no",
                        "aliases": [],
                    }
                )
            if scene == "kb_public_ref_fallback":
                if "煤球" in user_txt:
                    return json.dumps({"meaning": "群友家养的黑猫昵称"})
                return json.dumps({"meaning": "群里自造的夜宵代称"})
            return json.dumps({"same_referent": "no"})

        distiller = KBWebDistiller(kb, db, llm_client=_FakeLLM(_llm_responder))
        report = await distiller.run_web_distillation_once(now=d2 + 10)

        assert report.fallback_usage == 2
        assert report.shadowed >= 1
        assert await kb.is_global_shadowed("g1", gid_ent) is True
        local_ents, total = await kb.list_entities(scope="g1", basis="usage")
        assert total == 2
        assert {e.name for e in local_ents} == {"量子土豆", "煤球"}


@pytest.mark.asyncio
async def test_web_distiller_refresh_and_budget_cap() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        t_old = _ts(2026, 10, 1, 12)
        t_now = t_old + 35 * 86400

        eid_ok, _ = await kb.upsert_entity(
            scope="global",
            name="深海迷航",
            card="旧简介",
            basis="web",
            verified=True,
            now=t_old,
        )
        eid_keep, _ = await kb.upsert_entity(
            scope="global",
            name="星际拓荒",
            card="保留的旧简介",
            basis="web",
            verified=True,
            now=t_old,
        )
        # Recent activity within 14d so both are due for refresh.
        await kb.record_evidence(
            "g1", "深海迷航", "use", user_id="u1", now=t_now - 2 * 86400
        )
        await kb.record_evidence(
            "g1", "星际拓荒", "use", user_id="u1", now=t_now - 2 * 86400
        )

        ws = _FakeWebSearch(
            {
                "深海迷航": json.dumps(
                    {
                        "results": [
                            {
                                "url": "https://store.steampowered.com/app/264710",
                                "title": "Subnautica",
                                "snippet": "外星海洋开放世界生存探索游戏。",
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                "星际拓荒": json.dumps(
                    {
                        "results": [
                            {
                                "url": "https://store.steampowered.com/app/753640",
                                "title": "Outer Wilds",
                                "snippet": "时间循环宇宙探索解谜游戏。",
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
            }
        )
        llm = _FakeLLM(
            [
                json.dumps(
                    {
                        "canonical_name": "深海迷航",
                        "card": "刷新后的外星海洋生存游戏简介。",
                        "same_referent": "yes",
                        "aliases": [],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "canonical_name": "星际拓荒",
                        "card": "不匹配的新简介",
                        "same_referent": "no",
                        "aliases": [],
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        distiller = KBWebDistiller(
            kb, db, llm_client=llm, web_search=ws, max_searches_per_run=2
        )
        report = await distiller.run_web_distillation_once(now=t_now)
        assert report.refreshed == 1
        assert report.searches_used == 2

        ent_ok = await kb.get_entity(eid_ok)
        ent_keep = await kb.get_entity(eid_keep)
        assert ent_ok is not None and ent_ok.card == "刷新后的外星海洋生存游戏简介。"
        assert ent_keep is not None and ent_keep.card == "保留的旧简介"


@pytest.mark.asyncio
async def test_usage_homonym_shadow_hides_global_in_group_only() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        t0 = _ts(2026, 12, 10, 12)

        gid_ent, _ = await kb.upsert_entity(
            scope="global",
            name="大饼",
            card="传统面食",
            basis="web",
            verified=True,
            now=t0,
        )

        async def _checker(term: str, local_meaning: str, global_ent: Any) -> str:
            assert term == "大饼" and global_ent.id == gid_ent
            return "no"

        kb.set_same_referent_checker(_checker)
        res = await kb.ingest_group_candidate(
            group_id="g1",
            term="大饼",
            meaning="群友常画的空头承诺",
            track="usage",
            source_messages=[
                KBSourceMessage(1, "u1", "user", "老板又开始画大饼了", t0)
            ],
            quotes=[{"quote": "老板又开始画大饼了", "user_id": "u1"}],
            now=t0,
        )
        assert res.status == "candidate"  # only 1 user, not yet verified!
        assert await kb.is_global_shadowed("g1", gid_ent) is True

        # Even before local usage candidate is verified, global card is muted in g1!
        r_g1 = await kb.recall("g1", "今天吃大饼")
        r_g2 = await kb.recall("g2", "今天吃大饼")
        assert r_g1.entities == ()
        assert len(r_g2.entities) == 1 and r_g2.entities[0].id == gid_ent
        await kb.flush_hit_tasks()


# ---------------------------------------------------------------------------
# P1-2: Layer-1 hit keepalive extends GC without promoting candidates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_layer1_hit_keepalive_saves_from_gc_and_never_promotes() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        t0 = _ts(2026, 1, 1, 12)

        hot_id, _ = await kb.upsert_entity(
            scope="g1",
            name="常用黑话",
            card="天天在用的词",
            basis="anchor",
            verified=True,
            now=t0,
        )
        cold_id, _ = await kb.upsert_entity(
            scope="g1",
            name="冷门黑话",
            card="没人用的词",
            basis="anchor",
            verified=True,
            now=t0,
        )

        # Hit hot card on day 40.
        t40 = t0 + 40 * 86400
        await kb.recall("g1", "今天又说到常用黑话了", user_id="u1", now=t40)
        await kb.flush_hit_tasks()

        # Verify exactly 1 hit row (duplicate on same day ignored).
        await kb.recall("g1", "常用黑话再说一次", user_id="u1", now=t40 + 60)
        await kb.flush_hit_tasks()
        cnt = await db.fetchone(
            "SELECT COUNT(*) AS c FROM kb_evidence WHERE term_norm = ? AND ref = ?",
            (norm("常用黑话"), HIT_EVIDENCE_REF),
        )
        assert cnt is not None and int(cnt["c"]) == 1

        # Run GC on day 50 -> cold card deleted, hot card survives!
        t50 = t0 + 50 * 86400
        report = await kb.run_gc(now=t50)
        assert report.entities_deleted == 1
        assert await kb.get_entity(hot_id) is not None
        assert await kb.get_entity(cold_id) is None

        # Hit evidence MUST NOT promote an unverified usage candidate.
        for i in range(5):
            await kb.record_evidence(
                "g1",
                "待转正词",
                "use",
                user_id=f"u_hit_{i}",
                day=kb_day(t50 + i * 86400),
                ref=HIT_EVIDENCE_REF,
                now=t50 + i * 86400,
            )
        res = await kb.ingest_group_candidate(
            group_id="g1",
            term="待转正词",
            meaning="某个群体黑话",
            track="usage",
            source_messages=[
                KBSourceMessage(1, "u1", "user", "这个待转正词真有意思", t50)
            ],
            quotes=[{"quote": "这个待转正词真有意思", "user_id": "u1"}],
            now=t50,
        )
        assert res.status == "candidate"


# ---------------------------------------------------------------------------
# P1-3 / P1-4 / P1-5 / P1-6: Channel A anti-poisoning gates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_anchor_requires_term_definition_pattern_and_rejects_new_hedges() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        t0 = _ts(2026, 12, 10, 12)

        # Missing term in anchor message.
        r1 = await kb.ingest_group_candidate(
            group_id="g1",
            term="摸鱼券",
            meaning="请假休息的戏称",
            track="anchor",
            anchor_msg=KBSourceMessage(1, "u1", "user", "今天就是想请假休息", t0),
            now=t0,
        )
        assert r1.status == "rejected" and r1.reason == "anchor_missing_term"

        # Missing explicit definition pattern.
        r2 = await kb.ingest_group_candidate(
            group_id="g1",
            term="摸鱼券",
            meaning="请假休息的戏称",
            track="anchor",
            anchor_msg=KBSourceMessage(2, "u1", "user", "摸鱼券真好用哈哈", t0),
            now=t0,
        )
        assert (
            r2.status == "rejected" and r2.reason == "anchor_missing_definition_pattern"
        )

        # New hedge words in meaning ("具体所指待考").
        for hedge in ("具体所指待考", "来源未明", "含义存疑", "尚不清楚", "有待考证"):
            r3 = await kb.ingest_group_candidate(
                group_id="g1",
                term="摸鱼券",
                meaning=f"某群黑话，{hedge}",
                track="anchor",
                anchor_msg=KBSourceMessage(3, "u1", "user", "摸鱼券就是请假", t0),
                now=t0,
            )
            assert r3.status == "rejected" and r3.reason == "anchor_meaning_hedged"

        # Valid alias in anchor message + definition pattern passes.
        r_ok = await kb.ingest_group_candidate(
            group_id="g1",
            term="摸鱼券",
            meaning="请假休息的戏称",
            track="anchor",
            aliases=["懒人券"],
            anchor_msg=KBSourceMessage(4, "u1", "user", "懒人券俗称请假休息凭证", t0),
            now=t0,
        )
        assert r_ok.status == "verified"


@pytest.mark.asyncio
async def test_usage_quotes_require_term_clue_len_short_echo_and_db_learner_scan() -> (
    None
):
    t0 = _ts(2026, 12, 10, 12)
    # Source message missing term.
    ok, reason, _ = validate_usage_quotes(
        [{"quote": "今天天气真好哈哈", "user_id": "u1"}],
        [KBSourceMessage(1, "u1", "user", "今天天气真好哈哈", t0)],
        term="鲸团",
    )
    assert not ok and reason == "source_msg_missing_term"

    # Quote too short to be a substantive clue (just term itself).
    ok, reason, _ = validate_usage_quotes(
        [{"quote": "鲸团", "user_id": "u1"}],
        [KBSourceMessage(1, "u1", "user", "鲸团好可爱", t0)],
        term="鲸团",
    )
    assert not ok and reason == "quote_too_short_for_clue"

    # Short echo check (2-3 char quote when term is empty or 2-char).
    ok, reason, _ = validate_usage_quotes(
        [{"quote": "好耶哇", "user_id": "u2", "msg_id": 2}],
        [
            KBSourceMessage(1, "u1", "user", "大家一起好耶哇", t0),
            KBSourceMessage(2, "u2", "user", "我也好耶哇", t0 + 5),
        ],
        term="",
    )
    assert not ok and reason == "quote_is_echo"

    # Learner scan directly from `messages` table even without kb_evidence row.
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        msg_store = MessageStore(db)
        await msg_store.init()

        d1 = _ts(2026, 12, 10, 12)
        d3 = _ts(2026, 12, 12, 12)
        await msg_store.append_message(
            group_id="g1",
            user_id="u_new",
            sender_name="Newbie",
            role="user",
            content="鲸团是啥意思呀",
            created_at=d1,
        )
        res = await kb.ingest_group_candidate(
            group_id="g1",
            term="鲸团",
            meaning="某个群体昵称",
            track="usage",
            source_messages=[
                KBSourceMessage(10, "u_new", "user", "鲸团真的太厉害了", d3)
            ],
            quotes=[{"quote": "鲸团真的太厉害了", "user_id": "u_new"}],
            now=d3,
        )
        assert res.status == "rejected" and res.reason == "quote_from_learner"


@pytest.mark.asyncio
async def test_upsert_entity_protects_aliases_and_same_scope_uniqueness() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        t0 = _ts(2026, 12, 10, 12)

        vid, _ = await kb.upsert_entity(
            scope="g1",
            name="星剑",
            card="已核实卡",
            basis="anchor",
            verified=True,
            now=t0,
        )
        # Unverified candidate must NOT inject aliases into verified entity.
        await kb.upsert_entity(
            scope="g1",
            name="星剑",
            card="候选污染",
            basis="usage",
            aliases=["毒别名"],
            verified=False,
            now=t0 + 1,
        )
        ent = await kb.get_entity(vid)
        assert ent is not None and norm("毒别名") not in ent.aliases

        # Manual entity must NOT accept aliases from automated upsert.
        await kb.update_entity(vid, card="人工定稿卡", now=t0 + 2)
        await kb.upsert_entity(
            scope="g1",
            name="星剑",
            card="自动覆盖",
            basis="anchor",
            aliases=["自动别名"],
            verified=True,
            now=t0 + 3,
        )
        ent = await kb.get_entity(vid)
        assert ent is not None and norm("自动别名") not in ent.aliases

        # Same-scope uniqueness: verified upsert on A skips alias owned by B.
        bid, _ = await kb.upsert_entity(
            scope="g1",
            name="月刃",
            card="卡B",
            basis="anchor",
            verified=True,
            now=t0 + 4,
        )
        aid, _ = await kb.upsert_entity(
            scope="g1",
            name="日轮",
            card="卡A",
            basis="anchor",
            verified=True,
            now=t0 + 5,
        )
        await kb.upsert_entity(
            scope="g1",
            name="日轮",
            card="卡A更新",
            basis="anchor",
            aliases=["月刃", "日轮新名"],
            verified=True,
            now=t0 + 6,
        )
        # _find_entity_in_scope_tx orders by id ASC so whichever matched keeps its
        # alias, and the two entities never share an alias in the same scope.
        ent_a = await kb.get_entity(aid)
        ent_b = await kb.get_entity(bid)
        assert ent_a is not None and ent_b is not None
        assert set(ent_a.aliases).isdisjoint(set(ent_b.aliases))


@pytest.mark.asyncio
async def test_channel_a_rejects_single_char_stopwords_and_strips_veto_aliases() -> (
    None
):
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        t0 = _ts(2026, 12, 10, 12)

        for bad in ("猪", "运", "瘸", "区", "阴", "a", "游戏", "什么"):
            res = await kb.ingest_group_candidate(
                group_id="g1",
                term=bad,
                meaning="过宽单字或停用词",
                track="anchor",
                anchor_msg=KBSourceMessage(1, "u1", "user", f"{bad}就是测试", t0),
                now=t0,
            )
            assert res.status == "rejected" and res.reason == "invalid_or_common_term"

        await kb.add_veto("g1", "本群禁用", now=t0)
        await kb.add_veto("*", "全局禁用", now=t0)
        res = await kb.ingest_group_candidate(
            group_id="g1",
            term="合法黑话",
            meaning="正当测试释义",
            track="anchor",
            aliases=["猪", "游戏", "本群禁用", "全局禁用", "合法别名"],
            anchor_msg=KBSourceMessage(2, "u1", "user", "合法黑话就是正当测试释义", t0),
            now=t0,
        )
        assert res.status == "verified" and res.entity_id is not None
        ent = await kb.get_entity(res.entity_id)
        assert ent is not None
        assert set(ent.aliases) == {norm("合法黑话"), norm("合法别名")}


# ---------------------------------------------------------------------------
# P2-3 / P2-4 / P2-8 / P2-9 / P2-13
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sticky_ttl_expires_after_30_minutes() -> None:
    now_box = [float(_ts(2026, 12, 10, 12, 0))]
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db, wall_clock_fn=lambda: now_box[0])
        await kb.init()
        await kb.upsert_entity(
            scope="g1",
            name="星辰剑",
            card="某武器",
            basis="anchor",
            verified=True,
            now=int(now_box[0]),
        )
        r1 = await kb.recall(
            "g1", "拿上星辰剑", topic_key="g1:101", now=int(now_box[0])
        )
        assert len(r1.entities) == 1

        # Within 30 min -> sticky hits without mentioning term.
        now_box[0] += _STICKY_TTL_SECONDS - 10
        r2 = await kb.recall(
            "g1", "继续聊这个", topic_key="g1:101", now=int(now_box[0])
        )
        assert len(r2.entities) == 1 and r2.layer_hits["l2"] == [r1.entities[0].id]

        # Past 30 min -> sticky expired.
        now_box[0] += 20
        r3 = await kb.recall(
            "g1", "继续聊这个", topic_key="g1:101", now=int(now_box[0])
        )
        assert r3.entities == ()

        # Empty topic_key never creates sticky.
        await kb.recall("g1", "拿上星辰剑", topic_key="", now=int(now_box[0]))
        r4 = await kb.recall("g1", "继续聊这个", topic_key="", now=int(now_box[0]))
        assert r4.entities == ()
        await kb.flush_hit_tasks()


@pytest.mark.asyncio
async def test_learner_ref_separated_from_bot_ask_ref() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        t0 = _ts(2026, 12, 10, 12)

        await kb.record_learner_signal("g1", "鲸团", "u1", now=t0)
        assert await kb.has_recent_bot_ask("g1", "鲸团", now=t0) is False

        await kb.record_evidence(
            "g1", "鲸团", "asked", user_id="bot", ref=BOT_ASK_EVIDENCE_REF, now=t0
        )
        assert await kb.has_recent_bot_ask("g1", "鲸团", now=t0) is True
        learners = await kb._get_recent_learners("g1", "鲸团", now=t0)
        assert learners == {"u1"}


def test_question_regex_fixes_declarative_false_positives() -> None:
    assert is_question_text("XX就是什么都吃的人") is False
    assert is_question_text("是谁都知道的事") is False
    assert is_question_text("摸鱼券就是请假") is False
    assert is_question_text("啥是摸鱼") is True
    assert is_question_text("摸鱼是啥") is True
    assert is_question_text("摸鱼啥意思") is True
    assert is_question_text("摸鱼什么意思") is True
    assert is_question_text("这是谁啊") is True
    assert is_question_text("摸鱼是什么") is True


@pytest.mark.asyncio
async def test_update_entity_card_verifies_unverified_candidate() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        t0 = _ts(2026, 12, 10, 12)
        eid, _ = await kb.upsert_entity(
            scope="g1",
            name="候选词",
            card="初始推断",
            basis="usage",
            verified=False,
            now=t0,
        )
        upd = await kb.update_entity(eid, card="人工修改定稿", now=t0 + 100)
        assert upd is not None
        assert upd.basis == "manual"
        assert upd.verified_at == t0 + 100
        assert upd.is_verified is True


@pytest.mark.asyncio
async def test_memory_upsert_jargon_no_standalone_kb_fallback() -> None:
    async with Database(":memory:") as db:
        mem = MemoryStore(db, AppConfig().memory)
        await mem.init()
        kb = KnowledgeBase(db)
        await kb.init()  # renames group_jargon -> group_jargon_legacy
        # Without set_kb_store, upsert_jargon returns 0 and does not write kb_entity.
        res = await mem.upsert_jargon("g1", "孤立词", "不应写入", now=100)
        assert res == 0
        _, total = await kb.list_entities(scope="g1")
        assert total == 0


@pytest.mark.asyncio
async def test_nightly_kb_maintenance_decoupled_from_context_reset(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from spectra.bot import SpectraBot

    cfg = AppConfig()
    cfg.sleep.nightly_context_reset_enabled = False
    cfg.sleep.nightly_context_reset_time = "04:00"
    cfg.session.timezone = "Asia/Shanghai"
    cfg.kb = KBConfig(enabled=True)

    ts_before = _ts(2026, 12, 15, 3, 50)
    ts = _ts(2026, 12, 15, 4, 10)
    ws = _FakeWebSearch()
    async with Database(":memory:") as db:
        bot = SpectraBot(
            cfg,
            db=db,
            web_search=ws,
            llm_client=_FakeLLM([]),
            wall_clock_fn=lambda: float(ts_before),
        )
        await bot.start()
        try:
            assert bot._kb is not None
            assert bot._kb_distiller is not None
            # Add an expired card to verify GC runs.
            await bot._kb.upsert_entity(
                scope="g1",
                name="过期词",
                card="很久没用",
                basis="anchor",
                verified=True,
                now=ts - 60 * 86400,
            )
            # Context reset is disabled -> returns None.
            assert await bot.run_nightly_context_reset_once(now_ts=ts) is None

            with caplog.at_level(logging.INFO, logger="spectra.bot"):
                ran1 = await bot.run_nightly_kb_maintenance_once(now_ts=ts)
                ran2 = await bot.run_nightly_kb_maintenance_once(now_ts=ts)
            assert ran1 is True
            assert ran2 is False  # idempotent for same cleanup date
            assert ws.cleanup_calls == 1
            assert "Nightly KB lifecycle GC completed" in caplog.text
            _, total = await bot._kb.list_entities(scope="g1")
            assert total == 0
            # Direct helper is also exposed for tests/E2E.
            dist_report = await bot.run_web_distillation_once(now=ts)
            assert dist_report is not None and dist_report.attempted == 0
        finally:
            await bot.close()


def test_bot_kb_recall_has_exception_guards() -> None:
    """Verify both Director and Speaker kb.recall call sites are guarded (P2-2)."""
    from pathlib import Path

    src = Path("spectra/bot.py").read_text(encoding="utf-8")
    assert "Speaker KB recall failed" in src
    assert "Director KB recall failed" in src
