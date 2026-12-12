"""Unit tests for spectra.character_kb (CRUD, Step-2 recall, Step-3 adjudication)."""

from __future__ import annotations

import pytest

from spectra.character_kb import (
    CandidateMatch,
    CharacterKB,
    CharacterRecord,
    adjudicate_checklist,
    make_character_slug,
    parse_bool,
)
from spectra.db import Database


async def _make_kb() -> tuple[Database, CharacterKB]:
    db = Database(":memory:")
    await db.connect()
    kb = CharacterKB(db)
    await kb.init()
    return db, kb


@pytest.mark.asyncio
async def test_character_kb_crud_and_revision() -> None:
    db, kb = await _make_kb()
    try:
        rev0 = kb.revision()
        rec = await kb.upsert_character(
            char_id="sakuraba_ema",
            name="樱羽艾玛",
            aliases=["艾玛", "Ema"],
            work="魔法少女的魔女审判",
            wd_tag="",
            core_wd_tags=[
                "white_hair",
                "pink_eyes",
                "beret",
                "hair_flower",
                "hairclip",
            ],
            traits={
                "hair": "白色长发",
                "eyes": "粉色眼睛",
                "headwear": "贝雷帽与发花",
                "must_match": ["白发", "粉瞳", "贝雷帽"],
                "anti_confusion": ["非红瞳白发角色"],
            },
            lore_and_memes="魔女审判主角之一",
            source="manual",
            status="active",
        )
        assert rec.id == "sakuraba_ema"
        assert rec.name == "樱羽艾玛"
        assert rec.aliases == ("艾玛", "Ema")
        assert rec.must_match == ("白发", "粉瞳", "贝雷帽")
        rev1 = kb.revision()
        assert rev1 != rev0

        fetched = await kb.get_character("sakuraba_ema")
        assert fetched is not None
        assert fetched.work == "魔法少女的魔女审判"

        by_alias = await kb.find_by_name_or_alias("ema")
        assert by_alias is not None and by_alias.id == "sakuraba_ema"

        assert await kb.record_hit("sakuraba_ema") is True
        after_hit = await kb.get_character("sakuraba_ema")
        assert after_hit is not None and after_hit.hit_count == 1

        # Add a WD-bound character
        eiki = await kb.upsert_character(
            char_id="shiki_eiki",
            name="四季映姬",
            work="东方Project",
            wd_tag="shiki_eiki",
            core_wd_tags=["green_hair", "green_eyes", "hat", "rod"],
            source="seed",
            status="active",
        )
        assert (await kb.find_by_wd_tag("SHIKI_EIKI")) == eiki

        # Status toggle & list filtering
        assert await kb.set_status("sakuraba_ema", "pending_review") is True
        rev2 = kb.revision()
        assert rev2 != rev1
        assert await kb.find_by_name_or_alias("艾玛", active_only=True) is None
        assert await kb.find_by_name_or_alias("艾玛", active_only=False) is not None

        pending = await kb.list_characters(status="pending_review")
        assert [c.id for c in pending] == ["sakuraba_ema"]

        st = await kb.stats()
        assert st["total"] == 2
        assert st["by_status"]["active"] == 1
        assert st["by_status"]["pending_review"] == 1
        assert st["total_hits"] == 1

        assert await kb.delete_character("sakuraba_ema") is True
        assert await kb.get_character("sakuraba_ema") is None
        # Deleting a pending_review row must not invalidate active revision.
        assert kb.revision() == rev2

        assert await kb.delete_character("shiki_eiki") is True
        assert kb.revision() != rev2
        assert kb.revision() == "empty"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_recall_candidates_filters_generic_and_strict_gate() -> None:
    db, kb = await _make_kb()
    try:
        await kb.upsert_character(
            char_id="ema",
            name="樱羽艾玛",
            work="魔法少女的魔女审判",
            core_wd_tags=[
                "1girl",
                "solo",
                "white_hair",
                "pink_eyes",
                "beret",
                "hair_flower",
            ],
            status="active",
        )
        await kb.upsert_character(
            char_id="fox_girl",
            name="狐娘测试",
            work="测试作品",
            core_wd_tags=["white_hair", "yellow_eyes", "fox_ears", "miko"],
            status="active",
        )
        await kb.upsert_character(
            char_id="disabled_char",
            name="禁用角色",
            work="测试作品",
            core_wd_tags=["white_hair", "pink_eyes", "beret"],
            status="disabled",
        )

        # Generic-only tags never recall anything.
        assert (
            await kb.recall_candidates({"1girl": 0.99, "solo": 0.98, "smile": 0.9})
            == []
        )

        # Single tag without context fails min_matched_tags=2.
        assert await kb.recall_candidates({"white_hair": 0.95}) == []

        # Single tag WITH matching work in recent_works passes (1 tag + context bonus).
        with_ctx = await kb.recall_candidates(
            {"white_hair": 0.95},
            recent_works=("最近在聊魔法少女的魔女审判",),
        )
        assert len(with_ctx) == 1
        assert with_ctx[0].character.id == "ema"
        assert with_ctx[0].context_matched is True
        assert with_ctx[0].context_bonus == pytest.approx(0.18)

        # Distinctive tags (beret, hair_flower) boost ema; disabled ignored.
        recalled = await kb.recall_candidates(
            {
                "1girl": 0.99,
                "white_hair": 0.92,
                "pink_eyes": 0.88,
                "beret": 0.90,
                "hair_flower": 0.70,
            }
        )
        assert [c.character.id for c in recalled] == ["ema"]
        assert recalled[0].matched_count == 4
        assert recalled[0].score > 0.8
    finally:
        await db.close()


def _cand(
    cid: str,
    name: str,
    score: float,
    matched_count: int = 3,
    must_match: list[str] | None = None,
) -> CandidateMatch:
    traits = {"must_match": must_match} if must_match is not None else {}
    rec = CharacterRecord(id=cid, name=name, traits=traits)
    return CandidateMatch(
        character=rec,
        score=score,
        matched_tags=("white_hair", "beret")[:matched_count],
        matched_count=matched_count,
    )


def test_adjudicate_checklist_hard_rules() -> None:
    c1 = _cand("ema", "樱羽艾玛", 0.80, matched_count=3)
    c2 = _cand("other", "撞脸角色", 0.72, matched_count=3)

    # 1. Unknown candidate id ignored
    res_unknown = adjudicate_checklist(
        [c1],
        [
            {
                "candidate_id": "hallucinated_id",
                "checks": [{"trait": "a", "verdict": "match"}],
            }
        ],
    )
    assert res_unknown.status == "no_valid_checklist"
    assert res_unknown.matched_character is None

    # 2. anti_confusion_triggered -> immediate veto
    res_anti = adjudicate_checklist(
        [c1],
        [
            {
                "candidate_id": "ema",
                "checks": [
                    {"trait": "白发", "verdict": "match", "evidence": "白发"},
                    {"trait": "粉瞳", "verdict": "match", "evidence": "粉瞳"},
                ],
                "anti_confusion_triggered": True,
                "anti_confusion_reason": "实际是红瞳",
            }
        ],
    )
    assert res_anti.status == "rejected"
    assert res_anti.matched_character is None

    # 3. Single mismatch -> immediate veto (0 hard-contradiction rule)
    res_mismatch = adjudicate_checklist(
        [c1],
        [
            {
                "candidate_id": "ema",
                "checks": [
                    {"trait": "白发", "verdict": "match", "evidence": "白发"},
                    {"trait": "粉瞳", "verdict": "match", "evidence": "粉瞳"},
                    {
                        "trait": "贝雷帽",
                        "verdict": "mismatch",
                        "evidence": "戴的是巫师帽",
                    },
                ],
            }
        ],
    )
    assert res_mismatch.status == "rejected"
    assert res_mismatch.matched_character is None

    # 4. All not_visible or <50% ratio -> rejected
    res_nv = adjudicate_checklist(
        [c1],
        [
            {
                "candidate_id": "ema",
                "checks": [
                    {"trait": "白发", "verdict": "match", "evidence": "白发"},
                    {"trait": "粉瞳", "verdict": "not_visible", "evidence": "背影"},
                    {"trait": "贝雷帽", "verdict": "not_visible", "evidence": "背影"},
                ],
            }
        ],
    )
    assert res_nv.status == "rejected"

    # 5. Clean match passes
    res_ok = adjudicate_checklist(
        [c1],
        [
            {
                "candidate_id": "ema",
                "checks": [
                    {"trait": "白发", "verdict": "match", "evidence": "白色长发"},
                    {"trait": "粉瞳", "verdict": "match", "evidence": "粉色眼睛"},
                    {"trait": "发花", "verdict": "not_visible", "evidence": "被遮挡"},
                ],
            }
        ],
    )
    assert res_ok.status == "matched"
    assert res_ok.matched_character is not None
    assert res_ok.matched_character.id == "ema"
    assert res_ok.matched_count == 2

    # 6. Single must_match rule allows 1 match when recall matched_count >= 2
    c_single = _cand(
        "solo_trait", "单特征角色", 0.65, matched_count=2, must_match=["独特红帽"]
    )
    res_single = adjudicate_checklist(
        [c_single],
        [
            {
                "candidate_id": "solo_trait",
                "checks": [
                    {"trait": "独特红帽", "verdict": "match", "evidence": "红帽"}
                ],
            }
        ],
    )
    assert res_single.status == "matched"
    assert res_single.matched_character is not None

    # 7. Ambiguous tie (equal matches, recall gap < 0.15) -> ambiguous_rejected
    res_tie = adjudicate_checklist(
        [c1, c2],
        [
            {
                "candidate_id": "ema",
                "checks": [
                    {"trait": "白发", "verdict": "match"},
                    {"trait": "贝雷帽", "verdict": "match"},
                ],
            },
            {
                "candidate_id": "other",
                "checks": [
                    {"trait": "白发", "verdict": "match"},
                    {"trait": "贝雷帽", "verdict": "match"},
                ],
            },
        ],
    )
    assert res_tie.status == "ambiguous_rejected"
    assert res_tie.matched_character is None

    # 8. Clear lead in match_count wins
    res_lead = adjudicate_checklist(
        [c1, c2],
        [
            {
                "candidate_id": "ema",
                "checks": [
                    {"trait": "白发", "verdict": "match"},
                    {"trait": "粉瞳", "verdict": "match"},
                    {"trait": "贝雷帽", "verdict": "match"},
                ],
            },
            {
                "candidate_id": "other",
                "checks": [
                    {"trait": "白发", "verdict": "match"},
                    {"trait": "贝雷帽", "verdict": "match"},
                ],
            },
        ],
    )
    assert res_lead.status == "matched"
    assert res_lead.matched_character is not None
    assert res_lead.matched_character.id == "ema"


def test_make_character_slug_non_ascii_fallback() -> None:
    slug = make_character_slug("樱羽艾玛", work="魔法少女的魔女审判")
    assert slug.startswith("char_")
    assert len(slug) == 17
    assert make_character_slug("樱羽艾玛", wd_tag="sakuraba_ema") == "sakuraba_ema"


@pytest.mark.asyncio
async def test_revision_deterministic_across_restart_and_ignores_inactive() -> None:
    db, kb = await _make_kb()
    try:
        await kb.upsert_character(
            char_id="ema",
            name="樱羽艾玛",
            work="魔法少女的魔女审判",
            core_wd_tags=["white_hair", "pink_eyes", "beret"],
            traits={"hair": "白发"},
            status="active",
        )
        rev_active = kb.revision()

        # Adding/modifying pending_review or disabled rows must NOT change revision.
        await kb.upsert_character(
            char_id="pending_one",
            name="待审角色",
            core_wd_tags=["blue_hair", "glasses"],
            status="pending_review",
        )
        assert kb.revision() == rev_active
        await kb.set_status("pending_one", "disabled")
        assert kb.revision() == rev_active
        await kb.delete_character("pending_one")
        assert kb.revision() == rev_active

        # Simulated restart: fresh CharacterKB on same DB yields identical revision.
        kb_restarted = CharacterKB(db)
        await kb_restarted.init()
        assert kb_restarted.revision() == rev_active

        # Editing traits/lore of an active character MUST change revision immediately.
        await kb.upsert_character(
            char_id="ema",
            name="樱羽艾玛",
            work="魔法少女的魔女审判",
            core_wd_tags=["white_hair", "pink_eyes", "beret"],
            traits={"hair": "银白色长发"},
            status="active",
        )
        assert kb.revision() != rev_active
    finally:
        await db.close()


def test_parse_bool_and_checklist_string_false_and_float_gap() -> None:
    assert parse_bool(True) is True
    assert parse_bool(False) is False
    assert parse_bool("false") is False
    assert parse_bool("FALSE") is False
    assert parse_bool("0") is False
    assert parse_bool("no") is False
    assert parse_bool("true") is True
    assert parse_bool("1") is True

    # String "false" for anti_confusion_triggered must NOT veto a valid match.
    c1 = _cand("ema", "樱羽艾玛", 0.70, matched_count=3)
    c2 = _cand("other", "撞脸角色", 0.55, matched_count=3)
    res = adjudicate_checklist(
        [c1, c2],
        [
            {
                "candidate_id": "ema",
                "checks": [
                    {"trait": "白发", "verdict": "match"},
                    {"trait": "粉瞳", "verdict": "match"},
                ],
                "anti_confusion_triggered": "false",
            },
            {
                "candidate_id": "other",
                "checks": [
                    {"trait": "白发", "verdict": "match"},
                    {"trait": "粉瞳", "verdict": "match"},
                ],
                "anti_confusion_triggered": "false",
            },
        ],
    )
    # 0.70 - 0.55 == 0.1499999999999999 in IEEE-754 -> must still pass >= 0.15 - 1e-9.
    assert res.status == "matched"
    assert res.matched_character is not None
    assert res.matched_character.id == "ema"
