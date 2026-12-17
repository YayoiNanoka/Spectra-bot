"""Comprehensive tests for Knowledge Base PR2 (spectra.kb, web_search, webui, bot)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from spectra.config import (
    AppConfig,
    KBConfig,
    WebSearchConfig,
    WebUIConfig,
    save_config,
)
from spectra.db import Database
from spectra.kb import (
    HARD_MAX_INJECT_CARDS,
    HARD_MAX_INJECT_CHARS,
    USAGE_INFERRED_SUFFIX,
    KBSourceMessage,
    KnowledgeBase,
    WebSource,
    char_3gram_jaccard,
    check_numeric_gate,
    check_web_sources_gate,
    extract_registered_domain,
    filter_web_aliases,
    format_kb_for_director,
    format_kb_for_speaker,
    kb_day,
    norm,
    validate_usage_quotes,
)
from spectra.memory import MemoryStore
from spectra.web_search import (
    WebSearchContext,
    WebSearchToolkit,
    resolve_search_subject,
    web_search_context,
)
from spectra.webui import create_webui_app

_UTC8 = timezone(timedelta(hours=8))
_DAY = 86400


def _ts(year: int, month: int, day: int, hour: int = 12, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, 0, tzinfo=_UTC8).timestamp())


# ---------------------------------------------------------------------------
# 1. Schema, Migration, kb_day, norm & Same-Scope Deduplication
# ---------------------------------------------------------------------------


def test_kb_day_utc8_0400_cutoff() -> None:
    before = int(datetime(2026, 12, 17, 3, 59, 59, tzinfo=_UTC8).timestamp())
    at = int(datetime(2026, 12, 17, 4, 0, 0, tzinfo=_UTC8).timestamp())
    assert kb_day(before) == 20261216
    assert kb_day(at) == 20261217


async def test_schema_columns_and_idempotent_legacy_rename() -> None:
    async with Database(":memory:") as db:
        # Seed legacy group_jargon via MemoryStore first.
        mem = MemoryStore(db, AppConfig().memory)
        await mem.init()
        await mem.upsert_jargon("g1", "老词", "旧释义", confidence=0.8, now=100)

        kb = KnowledgeBase(db)
        await kb.init()
        # Second init must be idempotent.
        await kb.init()

        tables = {
            str(r["name"])
            for r in await db.fetchall(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert "group_jargon" not in tables
        assert "group_jargon_legacy" in tables
        assert {"kb_entity", "kb_alias", "kb_evidence"}.issubset(tables)

        # Legacy row preserved (never DROPped).
        legacy_row = await db.fetchone(
            "SELECT term, meaning FROM group_jargon_legacy WHERE group_id = 'g1'"
        )
        assert legacy_row is not None
        assert legacy_row["term"] == "老词"

        # Exact minimal columns (zero redundant columns).
        ent_cols = {
            str(r["name"]) for r in await db.fetchall("PRAGMA table_info(kb_entity)")
        }
        assert ent_cols == {
            "id",
            "scope",
            "name",
            "card",
            "basis",
            "sources_json",
            "embedding",
            "embedding_model",
            "verified_at",
            "updated_at",
        }
        alias_cols = {
            str(r["name"]) for r in await db.fetchall("PRAGMA table_info(kb_alias)")
        }
        assert alias_cols == {"alias_norm", "entity_id"}
        ev_cols = {
            str(r["name"]) for r in await db.fetchall("PRAGMA table_info(kb_evidence)")
        }
        assert ev_cols == {
            "id",
            "group_id",
            "term_norm",
            "kind",
            "user_id",
            "day",
            "msg_id",
            "ref",
            "created_at",
        }

        # Fresh DB without group_jargon also succeeds cleanly.
    async with Database(":memory:") as db2:
        kb2 = KnowledgeBase(db2)
        await kb2.init()


async def test_same_scope_no_duplicate_cards_and_basis_protection() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()

        id1, merged1 = await kb.upsert_entity(
            scope="g1",
            name="星辰剑",
            card="初始用法释义",
            basis="usage",
            aliases=["星剑"],
            now=100,
        )
        assert not merged1

        # Same scope via alias merges (no duplicate); anchor upgrades usage.
        id2, merged2 = await kb.upsert_entity(
            scope="g1",
            name="星剑",
            card="显式定义：某虚构武器",
            basis="anchor",
            aliases=["XCJ"],
            now=200,
        )
        assert merged2 and id2 == id1
        ent = await kb.get_entity(id1)
        assert ent is not None
        assert ent.basis == "anchor"
        assert {norm("星辰剑"), norm("星剑"), norm("XCJ")}.issubset(set(ent.aliases))

        # usage must NOT downgrade anchor.
        id3, merged3 = await kb.upsert_entity(
            scope="g1",
            name="星辰剑",
            card="试图覆盖为usage",
            basis="usage",
            now=300,
        )
        assert merged3 and id3 == id1
        ent = await kb.get_entity(id1)
        assert ent is not None and ent.basis == "anchor"

        # Editing card promotes to manual; automated anchor cannot overwrite manual.
        updated = await kb.update_entity(id1, card="人工精修释义", now=400)
        assert updated is not None and updated.basis == "manual"
        await kb.upsert_entity(
            scope="g1",
            name="星辰剑",
            card="自动覆盖尝试",
            basis="anchor",
            now=500,
        )
        ent = await kb.get_entity(id1)
        assert ent is not None and ent.basis == "manual" and ent.card == "人工精修释义"

        # Different scope CAN have its own card.
        id_g2, merged_g2 = await kb.upsert_entity(
            scope="g2",
            name="星辰剑",
            card="另一群的含义",
            basis="anchor",
            now=600,
        )
        assert not merged_g2 and id_g2 != id1

        # Total rows in g1 must be exactly 1.
        cnt = await db.fetchone(
            "SELECT COUNT(*) AS c FROM kb_entity WHERE scope = 'g1'"
        )
        assert cnt is not None and int(cnt["c"]) == 1


# ---------------------------------------------------------------------------
# 2. Channel A: Group Term Gates (Numeric, Anchor, Usage, Learner, Echo)
# ---------------------------------------------------------------------------


def test_numeric_gate_allows_term_digits_rejects_dates_versions_and_extra_nums() -> (
    None
):
    assert check_numeric_gate("648", "指最高档充值 648 元") == (True, "ok")
    assert check_numeric_gate("塔2", "某虚构续作 2 代的简称") == (True, "ok")

    ok, _ = check_numeric_gate("新卡", "12月8日上线的新卡")
    assert not ok
    ok, _ = check_numeric_gate("新卡", "v1.2版本加强了")
    assert not ok
    ok, _ = check_numeric_gate("新卡", "0.115补丁重做")
    assert not ok
    ok, _ = check_numeric_gate("新卡", "更新后变强了")
    assert not ok
    ok, _ = check_numeric_gate("小钱钱", "每25金币多打一次")
    assert not ok


async def test_channel_a_anchor_track_and_assistant_exclusion() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        t0 = _ts(2026, 12, 10, 10)

        # Assistant anchor rejected.
        res = await kb.ingest_group_candidate(
            group_id="g1",
            term="摸鱼券",
            meaning="请假休息的戏称",
            track="anchor",
            anchor_msg=KBSourceMessage(1, "bot", "assistant", "摸鱼券就是请假", t0),
            now=t0,
        )
        assert res.status == "rejected" and res.reason == "anchor_from_assistant"

        # Question anchor rejected.
        res = await kb.ingest_group_candidate(
            group_id="g1",
            term="摸鱼券",
            meaning="请假休息的戏称",
            track="anchor",
            anchor_msg=KBSourceMessage(2, "u1", "user", "摸鱼券是不是请假？", t0),
            now=t0,
        )
        assert res.status == "rejected" and res.reason == "anchor_is_question"

        # Rebutted anchor rejected.
        a_msg = KBSourceMessage(3, "u1", "user", "摸鱼券就是加班的意思", t0)
        reb_msg = KBSourceMessage(4, "u2", "user", "不对吧，不是这个意思", t0 + 10)
        res = await kb.ingest_group_candidate(
            group_id="g1",
            term="摸鱼券",
            meaning="加班的意思",
            track="anchor",
            anchor_msg=a_msg,
            source_messages=[a_msg, reb_msg],
            now=t0 + 20,
        )
        assert res.status == "rejected" and res.reason == "anchor_rebutted"

        # Valid declarative human anchor -> verified in group scope (never global).
        ok_msg = KBSourceMessage(
            5, "u1", "user", "摸鱼券就是群里说想躺平的暗号", t0 + 30
        )
        res = await kb.ingest_group_candidate(
            group_id="g1",
            term="摸鱼券",
            meaning="群里说想躺平的暗号",
            track="anchor",
            anchor_msg=ok_msg,
            source_messages=[ok_msg],
            now=t0 + 40,
        )
        assert res.status == "verified" and res.entity_id is not None
        ent = await kb.get_entity(res.entity_id)
        assert ent is not None and ent.scope == "g1" and ent.basis == "anchor"


async def test_channel_a_usage_learner_echo_and_cross_day_consensus() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        d1 = _ts(2026, 12, 10, 12)
        d2 = _ts(2026, 12, 11, 12)

        # u_learn asks about the term on day 1 -> marked as learner for 7 days.
        msgs_d1 = [
            KBSourceMessage(1, "u1", "user", "今晚继续去刷云端迷宫", d1),
            KBSourceMessage(2, "u_learn", "user", "云端迷宫是什么？没见过", d1 + 5),
            KBSourceMessage(3, "bot", "assistant", "我也要刷云端迷宫", d1 + 10),
        ]
        res1 = await kb.ingest_group_candidate(
            group_id="g1",
            term="云端迷宫",
            meaning="某虚构高难副本",
            track="usage",
            source_messages=msgs_d1,
            quotes=[
                {"quote": "今晚继续去刷云端迷宫", "user_id": "u1"},
                {"quote": "我也要刷云端迷宫", "user_id": "bot"},  # assistant ignored
            ],
            now=d1 + 20,
        )
        # Only 1 user, 1 day -> unverified candidate.
        assert res1.status == "candidate" and res1.entity_id is not None
        cand = await kb.get_entity(res1.entity_id)
        assert cand is not None and not cand.is_verified

        # Day 2: u_learn (learner!) repeats -> rejected.
        msgs_d2_learner = [
            KBSourceMessage(4, "u_learn", "user", "听说云端迷宫很难打", d2),
        ]
        res_learn = await kb.ingest_group_candidate(
            group_id="g1",
            term="云端迷宫",
            meaning="某虚构高难副本",
            track="usage",
            source_messages=msgs_d2_learner,
            quotes=[{"quote": "听说云端迷宫很难打", "user_id": "u_learn"}],
            now=d2 + 10,
        )
        assert (
            res_learn.status == "rejected" and res_learn.reason == "quote_from_learner"
        )

        # Day 2: u2 echoes u1's earlier phrase verbatim -> rejected as echo.
        msgs_d2_echo = [
            KBSourceMessage(1, "u1", "user", "今晚继续去刷云端迷宫", d1),
            KBSourceMessage(5, "u2", "user", "哈哈今晚继续去刷云端迷宫", d2 + 20),
        ]
        res_echo = await kb.ingest_group_candidate(
            group_id="g1",
            term="云端迷宫",
            meaning="某虚构高难副本",
            track="usage",
            source_messages=msgs_d2_echo,
            quotes=[{"quote": "今晚继续去刷云端迷宫", "user_id": "u2", "msg_id": 5}],
            now=d2 + 30,
        )
        assert res_echo.status == "rejected" and res_echo.reason == "quote_is_echo"

        # Day 2: u2 provides fresh, non-echo, non-question usage -> verified!
        msgs_d2_ok = [
            KBSourceMessage(6, "u2", "user", "云端迷宫掉率太感人了", d2 + 40),
        ]
        res_ok = await kb.ingest_group_candidate(
            group_id="g1",
            term="云端迷宫",
            meaning="某虚构高难副本",
            track="usage",
            source_messages=msgs_d2_ok,
            quotes=[{"quote": "云端迷宫掉率太感人了", "user_id": "u2"}],
            now=d2 + 50,
        )
        assert res_ok.status == "merged" and res_ok.entity_id == res1.entity_id
        ent = await kb.get_entity(res1.entity_id)
        assert ent is not None and ent.is_verified and ent.basis == "usage"


def test_validate_usage_quotes_rejects_long_and_non_verbatim() -> None:
    msg = KBSourceMessage(1, "u1", "user", "今天天气不错适合摸鱼", 100)
    ok, reason, _ = validate_usage_quotes(
        [{"quote": "一" * 31, "user_id": "u1"}], [msg], term="摸鱼"
    )
    assert not ok and reason == "quote_length_invalid"
    ok, reason, _ = validate_usage_quotes(
        [{"quote": "不在原文里的片段", "user_id": "u1"}], [msg], term="摸鱼"
    )
    assert not ok and reason == "quote_not_verbatim"


async def test_channel_a_public_ref_routing_and_fallback() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        d1 = _ts(2026, 12, 10, 12)
        d2 = _ts(2026, 12, 11, 12)

        res = await kb.ingest_group_candidate(
            group_id="g1",
            term="量子土豆",
            meaning="虚构外部概念",
            kind="public_ref",
            source_messages=[KBSourceMessage(1, "u1", "user", "量子土豆真好玩", d1)],
            now=d1,
        )
        assert res.status == "evidence_only" and res.evidence_written == 1
        entities, total = await kb.list_entities(scope="g1")
        assert total == 0 and entities == []

        # Fallback to group/usage when web misses.
        fb1 = await kb.fallback_public_ref_to_usage(
            group_id="g1",
            term="量子土豆",
            meaning="群里自造的搞笑梗",
            source_messages=[KBSourceMessage(1, "u1", "user", "量子土豆真好玩", d1)],
            quotes=[{"quote": "量子土豆真好玩", "user_id": "u1"}],
            now=d1,
        )
        assert fb1.status == "candidate"
        fb2 = await kb.fallback_public_ref_to_usage(
            group_id="g1",
            term="量子土豆",
            meaning="群里自造的搞笑梗",
            source_messages=[
                KBSourceMessage(2, "u2", "user", "又开始聊量子土豆了", d2)
            ],
            quotes=[{"quote": "又开始聊量子土豆了", "user_id": "u2"}],
            now=d2,
        )
        assert fb2.status == "merged" and fb2.entity_id is not None


# ---------------------------------------------------------------------------
# 3. Channel B: Web Search Subject, Eligibility & 3 Quality Gates
# ---------------------------------------------------------------------------


def test_resolve_search_subject_and_fallback_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert resolve_search_subject("星辰剑", "星辰剑 攻略") == "星辰剑"
    with caplog.at_level(logging.WARNING):
        assert resolve_search_subject("a", "fallback query") == "fallback query"
        assert (
            resolve_search_subject("这是一个超过十二个字的超长词条", "fallback query 2")
            == "fallback query 2"
        )
        assert resolve_search_subject(None, "fallback query 3") == "fallback query 3"
    assert len(caplog.records) >= 3


async def test_web_search_tool_requires_subject_and_records_evidence() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "results": [
                            {"title": "T", "url": "https://example.com", "snippet": "S"}
                        ]
                    },
                },
            )

        cfg = WebSearchConfig(enabled=True, provider="anysearch", anysearch_keys=["k"])
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            tk = WebSearchToolkit(
                cfg,
                http_client=http,
                db=db,
                on_search_evidence=kb.record_search_evidence,
            )
            await tk.init()
            tools = tk.build_tools()
            assert "subject" in tools[0].parameters["properties"]
            assert "subject" in tools[0].parameters["required"]

            tok = web_search_context.set(
                WebSearchContext(group_id="g1", user_id="u1", msg_id=42)
            )
            try:
                await tools[0].handler(query="星辰剑 怎么获得", subject="星辰剑")
            finally:
                web_search_context.reset(tok)

        row = await db.fetchone(
            "SELECT group_id, term_norm, kind, user_id, msg_id FROM kb_evidence"
        )
        assert row is not None
        assert row["group_id"] == "g1"
        assert row["term_norm"] == norm("星辰剑")
        assert row["kind"] == "search"
        assert row["user_id"] == "u1"
        assert int(row["msg_id"]) == 42


def test_domain_jaccard_and_alias_filters() -> None:
    assert (
        extract_registered_domain("https://mzh.moegirl.org.cn/Test") == "moegirl.org.cn"
    )
    assert (
        extract_registered_domain("https://store.steampowered.com/app/1")
        == "steampowered.com"
    )
    assert char_3gram_jaccard("虚构世界冒险游戏简介", "虚构世界冒险游戏简介") == 1.0
    assert char_3gram_jaccard("虚构世界冒险游戏", "完全不同的烹饪食谱") < 0.2

    wl = KBConfig().web_whitelist_domains
    bl = KBConfig().web_blacklist_domains

    # Whitelist 1 source passes.
    ok, auth, _, _ = check_web_sources_gate(
        [WebSource("https://mzh.moegirl.org.cn/X", "X", "说明")],
        whitelist=wl,
        blacklist=bl,
    )
    assert ok and auth

    # Blacklist excluded.
    ok, _, _, _ = check_web_sources_gate(
        [
            WebSource("https://baijiahao.baidu.com/s?id=1", "A", "独立内容甲"),
            WebSource("https://www.sohu.com/a/2", "B", "独立内容乙"),
        ],
        whitelist=wl,
        blacklist=bl,
    )
    assert not ok

    # Non-whitelist copycat (Jaccard >= 0.6) rejected.
    ok, _, reason, _ = check_web_sources_gate(
        [
            WebSource(
                "https://site-a.example.com/1",
                "A",
                "这是一段一模一样的营销号互抄摘要内容",
            ),
            WebSource(
                "https://site-b.example.org/2",
                "B",
                "这是一段一模一样的营销号互抄摘要内容！",
            ),
        ],
        whitelist=wl,
        blacklist=bl,
    )
    assert not ok and reason == "snippets_too_similar"

    # Non-whitelist: 2 distinct domains with independent snippets passes.
    ok, auth, _, _ = check_web_sources_gate(
        [
            WebSource(
                "https://site-a.example.com/1", "A", "虚构策略卡牌游戏由独立团队开发"
            ),
            WebSource(
                "https://site-b.example.org/2", "B", "玩家评价其美术风格清新且节奏明快"
            ),
        ],
        whitelist=wl,
        blacklist=bl,
    )
    assert ok and not auth

    # Alias filtering.
    aliases = filter_web_aliases(
        ["X", "星辰剑", "游戏", "星剑", "孤立词", "XCJ"],
        query="星剑",
        canonical_name="星辰剑",
        source_texts=["第一篇提到 XCJ 的评测", "第二篇也提到 XCJ 和星辰剑"],
    )
    assert set(aliases) == {"星剑", "星辰剑", "XCJ"}


async def test_channel_b_eligibility_same_referent_scope_and_vector_merge() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        d1 = _ts(2026, 12, 10, 12)
        d2 = _ts(2026, 12, 11, 12)

        # 3 hits on same day / same user -> NOT eligible (no hits>=3 shortcut).
        for i in range(3):
            await kb.record_search_evidence(
                group_id="g1",
                subject="虚构神作",
                user_id="u1",
                provider=f"p{i}",
                now=d1,
            )
        elig, _, _ = await kb.check_web_promotion_eligible("g1", "虚构神作")
        assert not elig

        # Different user on day 2 -> eligible.
        await kb.record_search_evidence(
            group_id="g1", subject="虚构神作", user_id="u2", provider="p0", now=d2
        )
        elig, d_cnt, u_cnt = await kb.check_web_promotion_eligible("g1", "虚构神作")
        assert elig and d_cnt == 2 and u_cnt == 2

        # same_referent != yes rejected even for whitelist.
        wl_src = [
            WebSource("https://store.steampowered.com/app/99", "虚构神作", "Steam 页面")
        ]
        res_no = await kb.ingest_web_entity(
            trigger_group_id="g1",
            query="虚构神作",
            canonical_name="虚构神作",
            card="简介",
            sources=wl_src,
            same_referent="no",
            now=d2,
        )
        assert res_no.status == "rejected"

        # Non-whitelist single group -> stays in g1 scope.
        indep_srcs = [
            WebSource("https://alpha.example.com/1", "A", "虚构神作是策略冒险游戏"),
            WebSource("https://beta.example.org/2", "B", "包含丰富的地图探索元素"),
        ]
        res_g1 = await kb.ingest_web_entity(
            trigger_group_id="g1",
            query="虚构神作",
            canonical_name="虚构神作",
            card="策略冒险游戏。",
            sources=indep_srcs,
            same_referent="yes",
            check_eligibility=True,
            now=d2,
        )
        assert res_g1.status == "verified" and res_g1.entity_id is not None
        ent_g1 = await kb.get_entity(res_g1.entity_id)
        assert ent_g1 is not None and ent_g1.scope == "g1"

        # Refresh with bad sources -> keeps old card!
        ok_ref, _ = await kb.refresh_web_entity(
            res_g1.entity_id,
            new_card="低质营销号内容",
            sources=[WebSource("https://baijiahao.baidu.com/1", "X", "Y")],
            same_referent="yes",
            now=d2 + 31 * _DAY,
        )
        assert not ok_ref
        ent_after = await kb.get_entity(res_g1.entity_id)
        assert ent_after is not None and ent_after.card == "策略冒险游戏。"

        # Whitelist -> promotes to global.
        res_glob = await kb.ingest_web_entity(
            trigger_group_id="g1",
            query="白名单词条",
            canonical_name="白名单词条",
            card="权威百科说明。",
            sources=wl_src,
            same_referent="yes",
            embedding=[1.0, 0.0, 0.0, 0.0],
            now=d2,
        )
        assert res_glob.status == "verified" and res_glob.entity_id is not None
        ent_glob = await kb.get_entity(res_glob.entity_id)
        assert ent_glob is not None and ent_glob.scope == "global"

        # Vector + same_referent pre-write merge into existing entity.
        async def _confirm_same(_ent: Any) -> bool:
            return True

        res_merge = await kb.ingest_web_entity(
            trigger_group_id="g2",
            query="白名单别称",
            canonical_name="白名单别称",
            card="更新后的权威百科说明。",
            sources=wl_src,
            same_referent="yes",
            embedding=[0.99, 0.1, 0.0, 0.0],
            same_referent_merge_fn=_confirm_same,
            now=d2 + 10,
        )
        assert (
            res_merge.status == "merged" and res_merge.entity_id == res_glob.entity_id
        )
        merged_ent = await kb.get_entity(res_glob.entity_id)
        assert merged_ent is not None and norm("白名单别称") in merged_ent.aliases


# ---------------------------------------------------------------------------
# 4. Shadowing, Global Veto, Scoped Evidence Union & GC
# ---------------------------------------------------------------------------


async def test_shadowing_global_veto_scoped_evidence_and_gc() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        t0 = _ts(2026, 10, 1, 12)

        gid_ent, _ = await kb.upsert_entity(
            scope="global", name="苹果", card="一种常见水果。", basis="web", now=t0
        )

        # Unverified local candidate must NEVER mute global card.
        cand_id, _ = await kb.upsert_entity(
            scope="g1",
            name="苹果",
            card="未核实猜测",
            basis="usage",
            verified=False,
            now=t0,
        )
        rec = await kb.recall("g1", "吃个苹果")
        assert [e.id for e in rec.entities] == [gid_ent]

        # Once verified, local card mutes global in g1 (not g2).
        await kb.verify_entity(cand_id, now=t0 + 1)
        rec_g1 = await kb.recall("g1", "吃个苹果")
        assert [e.id for e in rec_g1.entities] == [cand_id]
        rec_g2 = await kb.recall("g2", "吃个苹果")
        assert [e.id for e in rec_g2.entities] == [gid_ent]

        # Shadow mutes global in g2 only.
        await kb.add_shadow("g2", "苹果", gid_ent, now=t0 + 2)
        rec_g2_shadow = await kb.recall("g2", "吃个苹果")
        assert rec_g2_shadow.entities == ()

        # Scoped evidence union for global excludes shadowed g2 and vetoed g3.
        await kb.record_evidence("g1", "苹果", "use", user_id="u1", now=t0 + 10)
        await kb.record_evidence("g2", "苹果", "use", user_id="u2", now=t0 + 20)
        await kb.add_veto("g3", "苹果", now=t0 + 3)
        await kb.record_evidence("g3", "苹果", "use", user_id="u3", now=t0 + 30)
        stats = await kb.get_entity_evidence_stats(gid_ent)
        assert (
            stats is not None and stats.distinct_groups == 1 and stats.total_rows == 1
        )

        # Global veto ('*') mutes in ALL groups.
        await kb.add_veto("*", "苹果", now=t0 + 40)
        assert (await kb.recall("g1", "吃个苹果")).entities == ()
        assert (await kb.recall("g4", "吃个苹果")).entities == ()

        # GC: manual survives, old cand/norm deleted, veto/shadow survive.
        man_id, _ = await kb.upsert_entity(
            scope="g1", name="永恒词", card="手工卡", basis="manual", now=t0
        )
        old_cand, _ = await kb.upsert_entity(
            scope="g1",
            name="过期候选",
            card="候选",
            basis="usage",
            verified=False,
            now=t0,
        )
        old_norm, _ = await kb.upsert_entity(
            scope="g1", name="过期普通", card="普通", basis="anchor", now=t0
        )
        fresh_web, _ = await kb.upsert_entity(
            scope="global", name="活跃百科", card="百科", basis="web", now=t0
        )
        now_gc = t0 + 46 * _DAY
        # Give fresh_web activity in last 14d so it is due for refresh, not deleted.
        await kb.record_evidence(
            "g1", "活跃百科", "use", user_id="u9", now=now_gc - 2 * _DAY
        )

        report = await kb.run_gc(now=now_gc)
        assert report.candidates_deleted == 1
        assert report.entities_deleted >= 1
        assert report.web_refresh_due == 1
        assert report.evidence_deleted >= 3
        assert await kb.get_entity(man_id) is not None
        assert await kb.get_entity(old_cand) is None
        assert await kb.get_entity(old_norm) is None
        assert await kb.get_entity(fresh_web) is not None

        # veto & shadow are NEVER deleted by GC.
        vs_cnt = await db.fetchone(
            "SELECT COUNT(*) AS c FROM kb_evidence WHERE kind IN ('veto','shadow')"
        )
        assert vs_cnt is not None and int(vs_cnt["c"]) == 3


# ---------------------------------------------------------------------------
# 5. Online 3-Layer Recall + Shadow Trace + Dual Injection
# ---------------------------------------------------------------------------


async def test_three_layer_recall_sticky_shadow_trace_and_formatters() -> None:
    async with Database(":memory:") as db:
        cfg = KBConfig(kb_vector_shadow_only=True, vector_min_score=0.80)
        kb = KnowledgeBase(db, cfg)
        await kb.init()
        t0 = _ts(2026, 12, 17, 12)

        from spectra.embedding import pack_normalized_vector

        v1, _ = pack_normalized_vector([1.0, 0.0, 0.0, 0.0])
        v2, _ = pack_normalized_vector([0.0, 1.0, 0.0, 0.0])
        e1, _ = await kb.upsert_entity(
            scope="g1",
            name="go",
            card="开黑打游戏。",
            basis="usage",
            embedding=v1,
            now=t0,
        )
        e2, _ = await kb.upsert_entity(
            scope="g1",
            name="语义卡",
            card="只能靠向量召回。",
            basis="web",
            embedding=v2,
            now=t0,
        )

        # Layer 1 ASCII boundary check: "good" does not match, "今晚go吗" matches.
        r_no = await kb.recall("g1", "good morning", topic_key="g1:t1")
        assert r_no.entities == ()

        r_l1 = await kb.recall("g1", "今晚go吗", topic_key="g1:t1")
        assert r_l1.layer_hits["l1"] == [e1]
        assert USAGE_INFERRED_SUFFIX in r_l1.speaker_text

        # Layer 2 sticky: next message without "go" still recalls e1 on same topic_key.
        r_l2 = await kb.recall("g1", "几点上线", topic_key="g1:t1")
        assert r_l2.layer_hits["l2"] == [e1]

        # Layer 3 shadow-only (default): trace would_inject=True, do NOT inject.
        r_shadow = await kb.recall(
            "g1", "无关文本", topic_key="g1:t2", query_embedding=[0.0, 1.0, 0.0, 0.0]
        )
        assert r_shadow.entities == ()
        assert len(r_shadow.vector_shadow_trace) == 1
        assert r_shadow.vector_shadow_trace[0]["entity_id"] == e2
        assert r_shadow.vector_shadow_trace[0]["would_inject"] is True
        assert r_shadow.vector_shadow_trace[0]["shadow_only"] is True

        # Disable shadow-only -> Layer 3 injects e2.
        kb.config.kb_vector_shadow_only = False
        r_live = await kb.recall(
            "g1", "无关文本", topic_key="g1:t3", query_embedding=[0.0, 1.0, 0.0, 0.0]
        )
        assert [e.id for e in r_live.entities] == [e2]
        assert r_live.layer_hits["l3"] == [e2]

    # Dual-end formatter hard caps.
    async with Database(":memory:") as db2:
        kb2 = KnowledgeBase(db2)
        await kb2.init()
        ents = []
        for i in range(5):
            eid, _ = await kb2.upsert_entity(
                scope="g1",
                name=f"词条{i}",
                card=f"第一句很长很长很长很长很长很长很长很长很长很长。{'正文' * 90}",
                basis="usage",
                now=100,
            )
            e = await kb2.get_entity(eid)
            assert e is not None
            ents.append(e)

        dir_items = format_kb_for_director(ents)
        assert len(dir_items) == HARD_MAX_INJECT_CARDS
        for item in dir_items:
            assert len(item["term"]) + len(item["meaning"]) + 1 <= 40

        spk_text = format_kb_for_speaker(ents, wrap_tag=False)
        assert len(spk_text) <= HARD_MAX_INJECT_CHARS
        assert spk_text.count("\n- ") <= HARD_MAX_INJECT_CARDS


# ---------------------------------------------------------------------------
# 6. WebUI Minimal KB Management API
# ---------------------------------------------------------------------------


async def test_webui_kb_crud_auto_manual_and_veto(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    save_config(AppConfig(), cfg_path)
    async with Database(tmp_path / "bot.db") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        app = create_webui_app(
            WebUIConfig(host="127.0.0.1", port=8765),
            config_path=cfg_path,
            kb_store=kb,
        )
        headers = {"Origin": "http://127.0.0.1:8765", "Host": "127.0.0.1:8765"}
        async with app.test_client() as client:
            # Create global web entity (unverified).
            r_create = await client.post(
                "/api/kb/entities",
                json={
                    "scope": "global",
                    "name": "测试百科",
                    "card": "初始描述",
                    "aliases": ["测试别名"],
                    "basis": "web",
                    "verified": False,
                },
                headers=headers,
            )
            assert r_create.status_code == 201
            eid = (await r_create.get_json())["entity"]["id"]

            # List & filter unverified.
            r_list = await client.get("/api/kb/entities?scope=global&verified=false")
            assert r_list.status_code == 200
            data = await r_list.get_json()
            assert data["total"] == 1 and data["entities"][0]["id"] == eid

            # Verify.
            r_ver = await client.post(f"/api/kb/entities/{eid}/verify", headers=headers)
            assert r_ver.status_code == 200
            assert (await r_ver.get_json())["entity"]["verified"] is True

            # Edit card -> basis automatically promoted to manual.
            r_upd = await client.put(
                f"/api/kb/entities/{eid}",
                json={"card": "人工修订后的描述"},
                headers=headers,
            )
            assert r_upd.status_code == 200
            assert (await r_upd.get_json())["entity"]["basis"] == "manual"

            # Delete global entity -> writes global veto (group_id='*').
            r_del = await client.delete(f"/api/kb/entities/{eid}", headers=headers)
            assert r_del.status_code == 200

            r_vetoes = await client.get("/api/kb/vetoes")
            assert r_vetoes.status_code == 200
            vetoes = (await r_vetoes.get_json())["vetoes"]
            assert any(
                v["group_id"] == "*" and v["term_norm"] == norm("测试百科")
                for v in vetoes
            )

            # One-click cancel veto.
            vid = vetoes[0]["id"]
            r_unveto = await client.delete(f"/api/kb/vetoes/{vid}", headers=headers)
            assert r_unveto.status_code == 200

            # P1-4: update_entity same-scope alias conflict returns 400.
            ra = await client.post(
                "/api/kb/entities",
                json={"scope": "g1", "name": "甲词", "card": "释义甲"},
                headers=headers,
            )
            rb = await client.post(
                "/api/kb/entities",
                json={"scope": "g1", "name": "乙词", "card": "释义乙"},
                headers=headers,
            )
            assert ra.status_code == 201 and rb.status_code == 201
            id_b = (await rb.get_json())["entity"]["id"]
            r_conf = await client.put(
                f"/api/kb/entities/{id_b}",
                json={"aliases": ["甲词"]},
                headers=headers,
            )
            assert r_conf.status_code == 400


# ---------------------------------------------------------------------------
# 7. PR #77 Review Regressions (P0-1, P0-2, P1-1..P1-5)
# ---------------------------------------------------------------------------


async def test_p0_1_real_embedding_client_model_filter_and_layer3_margin() -> None:
    import json as _json

    from spectra.config import EmbeddingConfig
    from spectra.embedding import EmbeddingClient, pack_normalized_vector
    from spectra.kb import parse_msg_id

    assert parse_msg_id(42) == 42
    assert parse_msg_id("#42") == 42
    assert parse_msg_id("not-an-id") is None

    embed_calls: list[dict[str, Any]] = []

    def _emb_handler(request: httpx.Request) -> httpx.Response:
        body = _json.loads(request.content)
        embed_calls.append(body)
        inputs = body["input"]
        if isinstance(inputs, str):
            inputs = [inputs]
        data = []
        for i, txt in enumerate(inputs):
            if "更新后" in txt or "语义甲" in txt:
                vec = [1.0, 0.0, 0.0, 0.0]
            else:
                vec = [0.0, 1.0, 0.0, 0.0]
            data.append({"index": i, "embedding": vec})
        return httpx.Response(200, json={"data": data})

    emb_cfg = EmbeddingConfig(
        base_url="https://embed.example.test/v1",
        api_key="sk-test",
        model="text-embedding-v4",
        dimensions=4,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_emb_handler)) as http:
        client = EmbeddingClient(emb_cfg, http_client=http)
        async with Database(":memory:") as db:
            kb = KnowledgeBase(
                db,
                KBConfig(
                    kb_vector_shadow_only=True,
                    vector_min_score=0.5,
                    vector_min_margin=0.05,
                    max_inject_cards=1,
                ),
                embedding_client=client,
            )
            await kb.init()

            # Insert stale old-dimension/old-model vector directly (must be filtered).
            old_blob, _ = pack_normalized_vector([1.0, 0.0, 0.0])
            await kb.upsert_entity(
                scope="g1",
                name="旧维度卡",
                card="旧模型",
                basis="web",
                embedding=old_blob,
                embedding_model="legacy:3",
                now=100,
            )

            # Create verified entity with compute_embedding=True -> calls embed_one.
            eid, _ = await kb.upsert_entity(
                scope="g1",
                name="语义甲",
                card="初始",
                basis="anchor",
                verified=True,
                compute_embedding=True,
                now=200,
            )
            ent = await kb.get_entity(eid)
            assert ent is not None and ent.embedding is not None
            assert ent.embedding_model == "text-embedding-v4:4:asym"

            # Query with real EmbeddingClient.embed_one -> .blob works end-to-end.
            q_res = await client.embed_one("语义甲查询", text_type="query")
            assert q_res is not None
            rec = await kb.recall("g1", "无关文本", query_embedding=q_res.blob)
            assert rec.entities == ()
            assert len(rec.vector_shadow_trace) == 1
            assert rec.vector_shadow_trace[0]["entity_id"] == eid
            assert rec.vector_shadow_trace[0]["would_inject"] is True

            # Ambiguous tie: rank 1 (0.707) vs rank 2 (0.707) -> neither injected!
            v_a, _ = pack_normalized_vector([1.0, 0.0, 0.0, 0.0])
            v_b, _ = pack_normalized_vector([0.0, 1.0, 0.0, 0.0])
            await kb.upsert_entity(
                scope="g2",
                name="并列甲",
                card="甲",
                basis="web",
                embedding=v_a,
                embedding_model="text-embedding-v4:4:asym",
                now=300,
            )
            await kb.upsert_entity(
                scope="g2",
                name="并列乙",
                card="乙",
                basis="web",
                embedding=v_b,
                embedding_model="text-embedding-v4:4:asym",
                now=300,
            )
            rec_tie = await kb.recall(
                "g2", "无关", query_embedding=[0.7071, 0.7071, 0.0, 0.0]
            )
            assert len(rec_tie.vector_shadow_trace) == 2
            assert all(not t["would_inject"] for t in rec_tie.vector_shadow_trace)

            # Edit card clears & recomputes embedding outside tx.
            upd = await kb.update_entity(eid, card="更新后正文", now=400)
            assert upd is not None and upd.embedding is not None
            assert upd.basis == "manual"


async def test_p0_2_consolidator_to_kb_anchor_usage_public_ref() -> None:
    import json as _json

    from spectra.config import LLMConfig
    from spectra.consolidation import MemoryConsolidator
    from spectra.llm import LLMClient
    from spectra.messages import MessageStore
    from spectra.sessions import ClosedEpisode, SessionStore

    # validate_usage_quotes must not match msg with msg_id=None when req_mid is set.
    ok, _, _ = validate_usage_quotes(
        [{"quote": "测试片段", "msg_id": 10}],
        [KBSourceMessage(None, "u1", "user", "测试片段原文", 100)],
        term="测试",
    )
    assert not ok

    cfg = AppConfig(
        llm=LLMConfig(
            base_url="https://llm.example.test/v1",
            api_key="sk-test",
            model="gpt-4o",
        )
    )
    t0 = _ts(2026, 12, 10, 12)
    t1 = _ts(2026, 12, 11, 12)
    seen_prompts: list[str] = []
    call_idx = 0

    def _llm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        body = _json.loads(request.content)
        seen_prompts.append(body["messages"][0]["content"])
        call_idx += 1
        if call_idx == 1:
            content = _json.dumps(
                {
                    "memory_ops": [],
                    "jargon_ops": [
                        {
                            "term": "锚点词",
                            "meaning": "群内显式定义的词",
                            "kind": "group_term",
                            "track": "anchor",
                            "anchor_msg_id": "#1",
                        },
                        {
                            "term": "外部词",
                            "meaning": "",
                            "kind": "public_ref",
                        },
                        {
                            "term": "用法词",
                            "meaning": "群内习惯用语",
                            "kind": "group_term",
                            "track": "usage",
                            "quotes": [
                                {
                                    "quote": "今天又用用法词了",
                                    "user_id": "u1",
                                    "msg_id": 1,
                                },
                                {
                                    "quote": "用法词确实顺口",
                                    "user_id": "u2",
                                    "msg_id": "#2",
                                },
                            ],
                        },
                    ],
                },
                ensure_ascii=False,
            )
        else:
            content = '{"observations":[]}'
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": t0,
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
        )

    async with Database(":memory:") as db:
        ms = MessageStore(db)
        await ms.init()
        ss = SessionStore(db, ms, cfg.session)
        await ss.init()
        mem = MemoryStore(db, cfg.memory)
        await mem.init()
        kb = KnowledgeBase(db, cfg.kb)
        await kb.init()

        m1 = await ms.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="甲",
            role="user",
            content="锚点词就是群内显式定义的词，今天又用用法词了",
            created_at=t0,
        )
        m2 = await ms.append_message(
            group_id="g1",
            user_id="u2",
            sender_name="乙",
            role="user",
            content="外部词挺火的，用法词确实顺口",
            created_at=t1,
        )
        from openai import AsyncOpenAI

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_llm_handler)
        ) as http:
            sdk_client = AsyncOpenAI(
                api_key=cfg.llm.api_key,
                base_url=cfg.llm.base_url,
                http_client=http,
                max_retries=0,
            )
            llm = LLMClient(cfg.llm, openai_client=sdk_client)
            cons = MemoryConsolidator(
                config=cfg,
                message_store=ms,
                session_store=ss,
                memory_store=mem,
                llm_client=llm,
                kb=kb,
            )
            ep = ClosedEpisode(
                session_key="group:g1",
                group_id="g1",
                user_id="u1",
                episode_id=1,
                start_msg_id=m1,
                end_msg_id=m2,
                closed_at=t1 + 60,
            )
            res = await cons.consolidate_episode(ep)
        assert f"#{m1}" in seen_prompts[0]
        assert f"#{m2}" in seen_prompts[0]
        assert res.jargon_upserted == 2
        ents, total = await kb.list_entities(scope="g1", verified=True)
        assert total == 2
        assert {e.name for e in ents} == {"锚点词", "用法词"}
        ev_pub = await db.fetchone(
            "SELECT kind, ref FROM kb_evidence WHERE term_norm = ?",
            (norm("外部词"),),
        )
        assert ev_pub is not None and ev_pub["kind"] == "search"


async def test_p1_1_to_p1_3_guardrails() -> None:
    async with Database(":memory:") as db:
        kb = KnowledgeBase(db)
        await kb.init()
        t0 = _ts(2026, 12, 10, 12)

        # P1-1: unverified candidate cannot overwrite verified web card.
        wid, _ = await kb.upsert_entity(
            scope="g1", name="权威词", card="百科原义", basis="web", now=t0
        )
        await kb.upsert_entity(
            scope="g1",
            name="权威词",
            card="单人瞎猜",
            basis="usage",
            verified=False,
            now=t0 + 1,
        )
        ent = await kb.get_entity(wid)
        assert ent is not None and ent.card == "百科原义" and ent.basis == "web"

        # Verified usage also cannot downgrade verified web card.
        await kb.upsert_entity(
            scope="g1",
            name="权威词",
            card="用法降级尝试",
            basis="usage",
            verified=True,
            now=t0 + 2,
        )
        ent = await kb.get_entity(wid)
        assert ent is not None and ent.basis == "web"

        # P1-2: anchor rejects hedged & learner original human message.
        r_hedge = await kb.ingest_group_candidate(
            group_id="g1",
            term="猜测词",
            meaning="去掉猜测词后的断言",
            track="anchor",
            anchor_msg=KBSourceMessage(1, "u1", "user", "大概是某个梗吧我不确定", t0),
            now=t0,
        )
        assert r_hedge.status == "rejected" and r_hedge.reason == "anchor_source_hedged"

        r_learn = await kb.ingest_group_candidate(
            group_id="g1",
            term="生词",
            meaning="断言",
            track="anchor",
            anchor_msg=KBSourceMessage(2, "u1", "user", "我不懂生词的意思", t0),
            now=t0,
        )
        assert r_learn.status == "rejected" and r_learn.reason == "anchor_from_learner"

        # P1-3: empty snippets do NOT pass check_web_sources_gate.
        ok, _, _, _ = check_web_sources_gate(
            [
                WebSource("https://a.example.com/1", "", ""),
                WebSource("https://b.example.org/2", "", ""),
            ],
            whitelist=[],
            blacklist=[],
        )
        assert not ok

        # P1-3: empty filter_web_aliases rejected (no_valid_aliases).
        wl_src = [WebSource("https://store.steampowered.com/app/1", "游戏", "简介")]
        r_alias = await kb.ingest_web_entity(
            trigger_group_id="g1",
            query="游戏",
            canonical_name="A",
            card="通用词",
            sources=wl_src,
            same_referent="yes",
            now=t0,
        )
        assert r_alias.status == "rejected" and r_alias.reason == "no_valid_aliases"

        # P1-3: veto checked on canonical_name (not just query).
        await kb.add_veto("*", "被禁规范名", now=t0)
        r_veto = await kb.ingest_web_entity(
            trigger_group_id="g1",
            query="新查询词",
            canonical_name="被禁规范名",
            card="说明",
            sources=wl_src,
            same_referent="yes",
            now=t0 + 1,
        )
        assert r_veto.status == "rejected" and r_veto.reason == "vetoed"

        # P1-3: non-authoritative single-group web does NOT overwrite global.
        gid_ent, _ = await kb.upsert_entity(
            scope="global", name="共享词", card="全局权威释义", basis="web", now=t0
        )
        indep = [
            WebSource("https://alpha.example.com/1", "A", "独立摘要甲内容完全不同"),
            WebSource("https://beta.example.org/2", "B", "另一篇评测乙讲述全新角度"),
        ]
        r_local = await kb.ingest_web_entity(
            trigger_group_id="g1",
            query="共享词",
            canonical_name="共享词",
            card="单群非权威覆写",
            sources=indep,
            same_referent="yes",
            now=t0 + 2,
        )
        assert r_local.entity_id != gid_ent
        glob_after = await kb.get_entity(gid_ent)
        assert glob_after is not None and glob_after.card == "全局权威释义"

        # P1-3: vector merge must NOT cross into another group g2.
        from spectra.embedding import pack_normalized_vector

        v_same, _ = pack_normalized_vector([1.0, 0.0, 0.0, 0.0])
        g2_id, _ = await kb.upsert_entity(
            scope="g2",
            name="他群私有",
            card="私有",
            basis="web",
            embedding=v_same,
            now=t0,
        )

        async def _always_same(_ent: Any) -> bool:
            return True

        r_cross = await kb.ingest_web_entity(
            trigger_group_id="g1",
            query="本群新词",
            canonical_name="本群新词",
            card="本群说明",
            sources=indep,
            same_referent="yes",
            embedding=[1.0, 0.0, 0.0, 0.0],
            same_referent_merge_fn=_always_same,
            now=t0 + 3,
        )
        assert r_cross.entity_id != g2_id
