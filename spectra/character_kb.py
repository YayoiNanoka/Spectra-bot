"""Symbolic anime character feature KB, recall, and hard checklist adjudication.

Owns the ``anime_characters`` SQLite table via :meth:`spectra.db.Database.migrate`.
Provides deterministic Step-2 tag recall and Step-3 hard-rule checklist adjudication
without any vector database or PyTorch dependency.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from spectra.db import Database

logger = logging.getLogger(__name__)

CharacterSource = Literal["manual", "detective_auto", "seed"]
CharacterStatus = Literal["active", "pending_review", "disabled"]

_VALID_SOURCES: frozenset[str] = frozenset({"manual", "detective_auto", "seed"})
_VALID_STATUSES: frozenset[str] = frozenset({"active", "pending_review", "disabled"})
_VALID_VERDICTS: frozenset[str] = frozenset({"match", "mismatch", "not_visible"})

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE anime_characters (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        aliases_json TEXT NOT NULL DEFAULT '[]',
        work TEXT NOT NULL DEFAULT '',
        wd_tag TEXT NOT NULL DEFAULT '',
        core_wd_tags_json TEXT NOT NULL DEFAULT '[]',
        traits_json TEXT NOT NULL DEFAULT '{}',
        lore_and_memes TEXT NOT NULL DEFAULT '',
        source TEXT NOT NULL DEFAULT 'manual',
        sample_sha256 TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'active',
        hit_count INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
    );
    CREATE INDEX idx_anime_chars_wd_tag ON anime_characters(wd_tag);
    CREATE INDEX idx_anime_chars_status ON anime_characters(status, updated_at DESC);
    """,
)

# High-frequency non-identity Danbooru tags excluded from Step-2 symbolic recall.
_GENERIC_NON_IDENTITY_TAGS: frozenset[str] = frozenset(
    {
        "1girl",
        "1boy",
        "2girls",
        "2boys",
        "3girls",
        "3boys",
        "4girls",
        "4boys",
        "5girls",
        "5boys",
        "6+girls",
        "6+boys",
        "multiple_girls",
        "multiple_boys",
        "solo",
        "chibi",
        "simple_background",
        "white_background",
        "transparent_background",
        "looking_at_viewer",
        "looking_back",
        "looking_to_the_side",
        "smile",
        "open_mouth",
        "closed_mouth",
        "closed_eyes",
        "blush",
        "upper_body",
        "full_body",
        "cowboy_shot",
        "portrait",
        "virtual_youtuber",
        "comic",
        "monochrome",
        "greyscale",
        "text_focus",
        "speech_bubble",
        "english_text",
        "chinese_text",
        "japanese_text",
        "standing",
        "sitting",
        "no_humans",
        "fake_screenshot",
    }
)

# High-distinctiveness visual identity features receive 1.5x weight in Step-2 recall.
_HIGH_DISTINCTIVE_TAGS: frozenset[str] = frozenset(
    {
        "horns",
        "demon_horns",
        "dragon_horns",
        "fox_ears",
        "cat_ears",
        "rabbit_ears",
        "wolf_ears",
        "dog_ears",
        "horse_ears",
        "animal_ears",
        "pointy_ears",
        "halo",
        "beret",
        "ushanka",
        "witch_hat",
        "crown",
        "tiara",
        "mole_under_eye",
        "mole_under_mouth",
        "hair_flower",
        "hairband",
        "twintails",
        "drill_hair",
        "ahoge",
        "miko",
        "nun",
        "maid",
        "tail",
        "fox_tail",
        "cat_tail",
        "dragon_tail",
        "demon_tail",
        "wings",
        "angel_wings",
        "demon_wings",
        "eyepatch",
        "heterochromia",
        "glasses",
        "hair_ornament",
        "ribbon",
        "hair_ribbon",
        "cat_hair_ornament",
        "bell",
        "choker",
        "scar",
    }
)

_CONTEXT_BONUS = 0.18
_AMBIGUOUS_SCORE_GAP = 0.15
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_wd_tag(tag: str) -> str:
    """Normalize a Danbooru/WD tag string to lowercase underscore form."""
    return "_".join(str(tag or "").strip().lower().replace("-", "_").split())


def make_character_slug(name: str, *, work: str = "", wd_tag: str = "") -> str:
    """Derive a stable ASCII slug identifier for a character."""
    for candidate in (wd_tag, name):
        ascii_slug = _SLUG_NON_ALNUM_RE.sub("_", str(candidate or "").strip().lower())
        ascii_slug = ascii_slug.strip("_")
        if ascii_slug:
            return ascii_slug[:64]
    digest = hashlib.sha1(f"{name.strip()}\x00{work.strip()}".encode()).hexdigest()[:12]
    return f"char_{digest}"


def _clean_str_list(
    values: Sequence[str] | None, *, normalize_tag: bool = False
) -> tuple[str, ...]:
    if not values:
        return ()
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        if not isinstance(raw, str):
            continue
        item = normalize_wd_tag(raw) if normalize_tag else raw.strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _normalize_traits(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key in (
        "hair",
        "eyes",
        "ears_or_horns",
        "headwear",
        "outfit",
        "distinguishing",
    ):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = val.strip()
    for list_key in ("must_match", "anti_confusion"):
        val = raw.get(list_key)
        if isinstance(val, Sequence) and not isinstance(val, str | bytes):
            cleaned = [str(x).strip() for x in val if isinstance(x, str) and x.strip()]
            if cleaned:
                out[list_key] = cleaned
    for key, val in raw.items():
        if key not in out and key not in (
            "hair",
            "eyes",
            "ears_or_horns",
            "headwear",
            "outfit",
            "distinguishing",
            "must_match",
            "anti_confusion",
        ):
            out[str(key)] = val
    return out


def _safe_json_loads(raw: str, default: Any) -> Any:
    if not raw:
        return default
    try:
        parsed = json.loads(raw)
        if type(parsed) is type(default):
            return parsed
    except Exception:
        pass
    return default


@dataclass(slots=True, frozen=True)
class CharacterRecord:
    """Persisted anime character feature card."""

    id: str
    name: str
    aliases: tuple[str, ...] = ()
    work: str = ""
    wd_tag: str = ""
    core_wd_tags: tuple[str, ...] = ()
    traits: dict[str, Any] = field(default_factory=dict)
    lore_and_memes: str = ""
    source: str = "manual"
    sample_sha256: str = ""
    status: str = "active"
    hit_count: int = 0
    created_at: int = 0
    updated_at: int = 0

    @property
    def must_match(self) -> tuple[str, ...]:
        raw = self.traits.get("must_match")
        if isinstance(raw, list | tuple):
            return tuple(str(x).strip() for x in raw if str(x).strip())
        return ()

    @property
    def anti_confusion(self) -> tuple[str, ...]:
        raw = self.traits.get("anti_confusion")
        if isinstance(raw, list | tuple):
            return tuple(str(x).strip() for x in raw if str(x).strip())
        return ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dict (for WebUI and debugging)."""
        return {
            "id": self.id,
            "name": self.name,
            "aliases": list(self.aliases),
            "work": self.work,
            "wd_tag": self.wd_tag,
            "core_wd_tags": list(self.core_wd_tags),
            "traits": dict(self.traits),
            "lore_and_memes": self.lore_and_memes,
            "source": self.source,
            "sample_sha256": self.sample_sha256,
            "status": self.status,
            "hit_count": self.hit_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(slots=True, frozen=True)
class CandidateMatch:
    """A single candidate character returned by Step-2 symbolic recall."""

    character: CharacterRecord
    score: float
    matched_tags: tuple[str, ...]
    matched_count: int
    context_bonus: float = 0.0
    context_matched: bool = False


@dataclass(slots=True, frozen=True)
class ChecklistAdjudication:
    """Deterministic Step-3 adjudication output from VLM checklist items."""

    matched_character: CharacterRecord | None
    matched_count: int
    total_checks: int
    status: str
    reason: str
    details: tuple[dict[str, Any], ...] = ()


def _row_to_record(row: Any) -> CharacterRecord:
    aliases_raw = _safe_json_loads(str(row["aliases_json"] or "[]"), [])
    core_tags_raw = _safe_json_loads(str(row["core_wd_tags_json"] or "[]"), [])
    traits_raw = _safe_json_loads(str(row["traits_json"] or "{}"), {})
    return CharacterRecord(
        id=str(row["id"]),
        name=str(row["name"]),
        aliases=_clean_str_list(aliases_raw),
        work=str(row["work"] or ""),
        wd_tag=normalize_wd_tag(str(row["wd_tag"] or "")),
        core_wd_tags=_clean_str_list(core_tags_raw, normalize_tag=True),
        traits=_normalize_traits(traits_raw),
        lore_and_memes=str(row["lore_and_memes"] or ""),
        source=str(row["source"] or "manual"),
        sample_sha256=str(row["sample_sha256"] or ""),
        status=str(row["status"] or "active"),
        hit_count=int(row["hit_count"] or 0),
        created_at=int(row["created_at"] or 0),
        updated_at=int(row["updated_at"] or 0),
    )


def _context_matches_character(
    character: CharacterRecord,
    *,
    ocr_text: str,
    recent_works: Sequence[str],
) -> bool:
    haystacks: list[str] = []
    if ocr_text and ocr_text.strip():
        haystacks.append(ocr_text.strip().lower())
    for item in recent_works:
        if isinstance(item, str) and item.strip():
            haystacks.append(item.strip().lower())
    if not haystacks:
        return False

    needles: list[str] = []
    for raw in (character.work, character.name, *character.aliases):
        cleaned = raw.strip().lower()
        if len(cleaned) >= 2:
            needles.append(cleaned)
    if not needles:
        return False

    for hay in haystacks:
        for needle in needles:
            if needle in hay:
                return True
    return False


def parse_bool(raw: Any, *, default: bool = False) -> bool:
    """Strictly parse a boolean from JSON/LLM output without ``bool('false')`` traps."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int | float):
        return raw != 0
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"true", "1", "yes", "y", "on"}:
            return True
        if low in {"false", "0", "no", "n", "off", ""}:
            return False
    return default


def _normalize_verdict(raw: Any) -> str:
    text = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in _VALID_VERDICTS:
        return text
    if text in {"yes", "true", "matched", "consistent", "吻合", "一致", "符合"}:
        return "match"
    if text in {"no", "false", "contradict", "conflict", "矛盾", "不符", "不一致"}:
        return "mismatch"
    return "not_visible"


def adjudicate_checklist(
    candidates: Sequence[CandidateMatch],
    checklist_items: Sequence[Mapping[str, Any]],
) -> ChecklistAdjudication:
    """Apply deterministic hard-rule checklist adjudication to VLM output.

    Never trusts any VLM-reported confidence score. Enforces:
    1. ``candidate_id`` must belong to ``candidates``.
    2. ``anti_confusion_triggered == True`` is an immediate veto.
    3. Any ``verdict == "mismatch"`` is an immediate veto (zero hard-contradiction).
    4. At least 2 ``"match"`` verdicts AND ``match_count / total_checks >= 0.5``
       (or if the character explicitly defines exactly 1 ``must_match`` trait,
       ``match_count == 1`` with recall ``matched_count >= 2``).
    5. When multiple candidates pass, the top candidate is accepted only if it
       strictly leads in ``match_count`` or ties in ``match_count`` while
       leading in ``recall_score`` by at least ``0.15``; otherwise rejected as
       ``ambiguous_rejected``.
    """
    if not candidates:
        return ChecklistAdjudication(
            matched_character=None,
            matched_count=0,
            total_checks=0,
            status="no_candidates",
            reason="no candidates supplied",
            details=(),
        )

    cand_by_id: dict[str, CandidateMatch] = {c.character.id: c for c in candidates}
    seen_ids: set[str] = set()
    details: list[dict[str, Any]] = []
    passed: list[tuple[CandidateMatch, int, int]] = []
    valid_items = 0

    for item in checklist_items:
        if not isinstance(item, Mapping):
            continue
        cid = str(item.get("candidate_id") or "").strip()
        cand = cand_by_id.get(cid)
        if cand is None:
            details.append(
                {
                    "candidate_id": cid,
                    "accepted": False,
                    "reason": "unknown_candidate_id",
                }
            )
            continue
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        valid_items += 1

        anti_triggered = parse_bool(item.get("anti_confusion_triggered"), default=False)
        anti_reason = str(item.get("anti_confusion_reason") or "").strip()
        raw_checks = item.get("checks")
        checks_list: list[dict[str, str]] = []
        match_count = 0
        mismatch_count = 0
        not_visible_count = 0

        if isinstance(raw_checks, Sequence) and not isinstance(raw_checks, str | bytes):
            for chk in raw_checks:
                if not isinstance(chk, Mapping):
                    continue
                trait = str(chk.get("trait") or "").strip()
                verdict = _normalize_verdict(chk.get("verdict"))
                evidence = str(chk.get("evidence") or "").strip()
                checks_list.append(
                    {"trait": trait, "verdict": verdict, "evidence": evidence}
                )
                if verdict == "match":
                    match_count += 1
                elif verdict == "mismatch":
                    mismatch_count += 1
                else:
                    not_visible_count += 1

        total_checks = len(checks_list)
        single_must_match = len(cand.character.must_match) == 1
        ratio = match_count / max(1, total_checks)

        veto_reason = ""
        if anti_triggered:
            veto_reason = (
                f"anti_confusion_triggered:{anti_reason}"
                if anti_reason
                else "anti_confusion_triggered"
            )
        elif mismatch_count > 0:
            veto_reason = f"hard_mismatch:{mismatch_count}"
        elif total_checks == 0:
            veto_reason = "empty_checks"
        elif single_must_match:
            if not (match_count >= 1 and cand.matched_count >= 2 and ratio >= 0.5):
                veto_reason = (
                    f"insufficient_matches(match={match_count},total={total_checks},"
                    f"recall_tags={cand.matched_count})"
                )
        else:
            if not (match_count >= 2 and ratio >= 0.5):
                veto_reason = (
                    f"insufficient_matches(match={match_count},total={total_checks})"
                )

        accepted = not veto_reason
        details.append(
            {
                "candidate_id": cid,
                "character_name": cand.character.name,
                "recall_score": round(cand.score, 4),
                "recall_matched_tags": list(cand.matched_tags),
                "match_count": match_count,
                "mismatch_count": mismatch_count,
                "not_visible_count": not_visible_count,
                "total_checks": total_checks,
                "anti_confusion_triggered": anti_triggered,
                "anti_confusion_reason": anti_reason,
                "accepted": accepted,
                "reason": "passed" if accepted else veto_reason,
                "checks": checks_list,
            }
        )
        if accepted:
            passed.append((cand, match_count, total_checks))

    if not passed:
        if valid_items == 0:
            return ChecklistAdjudication(
                matched_character=None,
                matched_count=0,
                total_checks=0,
                status="no_valid_checklist",
                reason="no checklist items matched supplied candidates",
                details=tuple(details),
            )
        return ChecklistAdjudication(
            matched_character=None,
            matched_count=0,
            total_checks=0,
            status="rejected",
            reason="all candidates failed hard checklist rules",
            details=tuple(details),
        )

    if len(passed) == 1:
        winner, m_cnt, t_cnt = passed[0]
        return ChecklistAdjudication(
            matched_character=winner.character,
            matched_count=m_cnt,
            total_checks=t_cnt,
            status="matched",
            reason=f"matched {winner.character.id} ({m_cnt}/{t_cnt})",
            details=tuple(details),
        )

    passed.sort(
        key=lambda item: (item[1], item[0].score, item[0].matched_count),
        reverse=True,
    )
    first_cand, first_match, first_total = passed[0]
    second_cand, second_match, _ = passed[1]
    score_gap = first_cand.score - second_cand.score
    if first_match > second_match or (
        first_match == second_match and score_gap >= _AMBIGUOUS_SCORE_GAP - 1e-9
    ):
        return ChecklistAdjudication(
            matched_character=first_cand.character,
            matched_count=first_match,
            total_checks=first_total,
            status="matched",
            reason=(
                f"matched {first_cand.character.id} over {second_cand.character.id} "
                f"(matches={first_match} vs {second_match}, gap={score_gap:.3f})"
            ),
            details=tuple(details),
        )

    return ChecklistAdjudication(
        matched_character=None,
        matched_count=first_match,
        total_checks=first_total,
        status="ambiguous_rejected",
        reason=(
            f"ambiguous tie between {first_cand.character.id} and "
            f"{second_cand.character.id} (matches={first_match}, gap={score_gap:.3f})"
        ),
        details=tuple(details),
    )


class CharacterKB:
    """SQLite-backed symbolic anime character feature knowledge base."""

    def __init__(self, db: Database) -> None:
        self._db = db
        self._revision_hash: str = "empty"
        self._active_cache: list[CharacterRecord] | None = None

    async def init(self) -> None:
        """Apply SQLite schema migrations and prime revision fingerprint."""
        await self._db.migrate("character_kb", _MIGRATIONS)
        await self._refresh_active_cache()

    async def _refresh_active_cache(self) -> list[CharacterRecord]:
        rows = await self._db.fetchall(
            """
            SELECT *
            FROM anime_characters
            WHERE status = 'active'
            ORDER BY id ASC
            """
        )
        records = [_row_to_record(row) for row in rows]
        self._active_cache = records
        if not records:
            self._revision_hash = "empty"
            return records
        digest = hashlib.sha256()
        for rec in records:
            canonical = json.dumps(
                {
                    "id": rec.id,
                    "name": rec.name,
                    "aliases": list(rec.aliases),
                    "work": rec.work,
                    "wd_tag": rec.wd_tag,
                    "core_wd_tags": list(rec.core_wd_tags),
                    "traits": rec.traits,
                    "lore_and_memes": rec.lore_and_memes,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            digest.update(canonical.encode("utf-8"))
            digest.update(b"\x00")
        self._revision_hash = digest.hexdigest()[:16]
        return records

    def revision(self) -> str:
        """Return a deterministic content hash of all ``active`` character cards."""
        return self._revision_hash

    async def upsert_character(
        self,
        *,
        name: str,
        char_id: str | None = None,
        aliases: Sequence[str] = (),
        work: str = "",
        wd_tag: str = "",
        core_wd_tags: Sequence[str] = (),
        traits: Mapping[str, Any] | None = None,
        lore_and_memes: str = "",
        source: str = "manual",
        sample_sha256: str = "",
        clear_sample_sha256: bool = False,
        status: str = "active",
    ) -> CharacterRecord:
        """Insert or update a character feature card."""
        cleaned_name = str(name or "").strip()
        if not cleaned_name:
            raise ValueError("Character name must be non-empty.")

        norm_wd_tag = normalize_wd_tag(wd_tag)
        cleaned_work = str(work or "").strip()
        if char_id is not None and str(char_id).strip():
            slug = _SLUG_NON_ALNUM_RE.sub("_", str(char_id).strip().lower()).strip("_")
            if not slug:
                slug = make_character_slug(
                    cleaned_name, work=cleaned_work, wd_tag=norm_wd_tag
                )
        else:
            slug = make_character_slug(
                cleaned_name, work=cleaned_work, wd_tag=norm_wd_tag
            )

        norm_source = str(source or "manual").strip().lower()
        if norm_source not in _VALID_SOURCES:
            raise ValueError(f"Invalid character source: {source!r}")
        norm_status = str(status or "active").strip().lower()
        if norm_status not in _VALID_STATUSES:
            raise ValueError(f"Invalid character status: {status!r}")

        norm_aliases = _clean_str_list(aliases)
        norm_core_tags = _clean_str_list(core_wd_tags, normalize_tag=True)
        norm_traits = _normalize_traits(traits)
        cleaned_lore = str(lore_and_memes or "").strip()
        cleaned_sha = str(sample_sha256 or "").strip().lower()
        now = int(time.time())

        existing = await self.get_character(slug)
        created_at = existing.created_at if existing is not None else now
        hit_count = existing.hit_count if existing is not None else 0

        sample_update_sql = (
            "excluded.sample_sha256"
            if clear_sample_sha256
            else (
                "CASE WHEN excluded.sample_sha256 != '' THEN excluded.sample_sha256 "
                "ELSE anime_characters.sample_sha256 END"
            )
        )
        await self._db.execute(
            f"""
            INSERT INTO anime_characters (
                id, name, aliases_json, work, wd_tag, core_wd_tags_json,
                traits_json, lore_and_memes, source, sample_sha256,
                status, hit_count, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                aliases_json = excluded.aliases_json,
                work = excluded.work,
                wd_tag = excluded.wd_tag,
                core_wd_tags_json = excluded.core_wd_tags_json,
                traits_json = excluded.traits_json,
                lore_and_memes = excluded.lore_and_memes,
                source = excluded.source,
                sample_sha256 = {sample_update_sql},
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (
                slug,
                cleaned_name,
                json.dumps(list(norm_aliases), ensure_ascii=False),
                cleaned_work,
                norm_wd_tag,
                json.dumps(list(norm_core_tags), ensure_ascii=False),
                json.dumps(norm_traits, ensure_ascii=False),
                cleaned_lore,
                norm_source,
                cleaned_sha,
                norm_status,
                hit_count,
                created_at,
                now,
            ),
        )
        await self._refresh_active_cache()
        rec = await self.get_character(slug)
        assert rec is not None
        return rec

    async def get_character(self, char_id: str) -> CharacterRecord | None:
        """Fetch a character by primary ID."""
        cid = str(char_id or "").strip()
        if not cid:
            return None
        row = await self._db.fetchone(
            "SELECT * FROM anime_characters WHERE id = ?",
            (cid,),
        )
        return _row_to_record(row) if row is not None else None

    async def find_by_wd_tag(
        self,
        wd_tag: str,
        *,
        active_only: bool = True,
    ) -> CharacterRecord | None:
        """Find a character bound to an exact WD-Tagger character tag."""
        norm = normalize_wd_tag(wd_tag)
        if not norm:
            return None
        if active_only:
            row = await self._db.fetchone(
                """
                SELECT * FROM anime_characters
                WHERE wd_tag = ? AND status = 'active'
                ORDER BY hit_count DESC, updated_at DESC
                LIMIT 1
                """,
                (norm,),
            )
        else:
            row = await self._db.fetchone(
                """
                SELECT * FROM anime_characters
                WHERE wd_tag = ?
                ORDER BY hit_count DESC, updated_at DESC
                LIMIT 1
                """,
                (norm,),
            )
        return _row_to_record(row) if row is not None else None

    async def find_by_name_or_alias(
        self,
        name: str,
        *,
        active_only: bool = True,
    ) -> CharacterRecord | None:
        """Find a character by case-insensitive exact name or alias match."""
        target = str(name or "").strip().lower()
        if not target:
            return None
        if active_only:
            records = (
                self._active_cache
                if self._active_cache is not None
                else await self._refresh_active_cache()
            )
        else:
            rows = await self._db.fetchall(
                "SELECT * FROM anime_characters ORDER BY updated_at DESC"
            )
            records = [_row_to_record(r) for r in rows]

        for rec in records:
            if rec.name.strip().lower() == target:
                return rec
            if any(alias.strip().lower() == target for alias in rec.aliases):
                return rec
        return None

    @staticmethod
    def _build_filter_where(
        *,
        status: str | None = None,
        source: str | None = None,
        query: str = "",
    ) -> tuple[str, tuple[Any, ...]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None and status.strip():
            clauses.append("status = ?")
            params.append(status.strip().lower())
        if source is not None and source.strip():
            clauses.append("source = ?")
            params.append(source.strip().lower())
        q = query.strip()
        if q:
            like = f"%{q}%"
            clauses.append(
                "(id LIKE ? OR name LIKE ? OR aliases_json LIKE ? "
                "OR work LIKE ? OR wd_tag LIKE ? OR core_wd_tags_json LIKE ?)"
            )
            params.extend([like, like, like, like, like, like])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, tuple(params)

    async def count_characters(
        self,
        *,
        status: str | None = None,
        source: str | None = None,
        query: str = "",
    ) -> int:
        """Count character cards matching optional status, source, and text filters."""
        where_sql, params = self._build_filter_where(
            status=status,
            source=source,
            query=query,
        )
        row = await self._db.fetchone(
            f"SELECT COUNT(*) AS cnt FROM anime_characters {where_sql}",
            params,
        )
        return int(row["cnt"]) if row is not None else 0

    async def list_characters(
        self,
        *,
        status: str | None = None,
        source: str | None = None,
        query: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> list[CharacterRecord]:
        """List character cards with optional status, source, and text filters."""
        where_sql, params = self._build_filter_where(
            status=status,
            source=source,
            query=query,
        )
        lim = max(1, min(1000, int(limit)))
        off = max(0, int(offset))
        rows = await self._db.fetchall(
            f"""
            SELECT * FROM anime_characters
            {where_sql}
            ORDER BY updated_at DESC, id ASC
            LIMIT ? OFFSET ?
            """,
            (*params, lim, off),
        )
        return [_row_to_record(r) for r in rows]

    async def set_status(self, char_id: str, status: str) -> bool:
        """Update a character status (``active``, ``pending_review``, ``disabled``)."""
        cid = str(char_id or "").strip()
        norm_status = str(status or "").strip().lower()
        if norm_status not in _VALID_STATUSES:
            raise ValueError(f"Invalid character status: {status!r}")
        if not cid:
            return False
        res = await self._db.execute(
            """
            UPDATE anime_characters
            SET status = ?, updated_at = ?
            WHERE id = ?
            """,
            (norm_status, int(time.time()), cid),
        )
        if res.rowcount > 0:
            await self._refresh_active_cache()
            return True
        return False

    async def delete_character(self, char_id: str) -> bool:
        """Delete a character card by ID."""
        cid = str(char_id or "").strip()
        if not cid:
            return False
        res = await self._db.execute(
            "DELETE FROM anime_characters WHERE id = ?",
            (cid,),
        )
        if res.rowcount > 0:
            await self._refresh_active_cache()
            return True
        return False

    async def fill_sample_sha256_if_empty(
        self, char_id: str, sample_sha256: str
    ) -> bool:
        """Backfill ``sample_sha256`` only when empty (no status/trait change)."""
        cid = str(char_id or "").strip()
        sha = str(sample_sha256 or "").strip().lower()
        if not cid or not sha:
            return False
        res = await self._db.execute(
            """
            UPDATE anime_characters
            SET sample_sha256 = ?
            WHERE id = ? AND sample_sha256 = ''
            """,
            (sha, cid),
        )
        return res.rowcount > 0

    async def record_hit(self, char_id: str) -> bool:
        """Increment hit_count for a matched character without bumping revision."""
        cid = str(char_id or "").strip()
        if not cid:
            return False
        res = await self._db.execute(
            "UPDATE anime_characters SET hit_count = hit_count + 1 WHERE id = ?",
            (cid,),
        )
        return res.rowcount > 0

    async def stats(self) -> dict[str, Any]:
        """Return aggregate counts grouped by status and source."""
        rows = await self._db.fetchall(
            """
            SELECT status, source, COUNT(*) AS cnt, COALESCE(SUM(hit_count), 0) AS hits
            FROM anime_characters
            GROUP BY status, source
            """
        )
        by_status: dict[str, int] = {
            "active": 0,
            "pending_review": 0,
            "disabled": 0,
        }
        by_source: dict[str, int] = {
            "manual": 0,
            "detective_auto": 0,
            "seed": 0,
        }
        total = 0
        total_hits = 0
        for row in rows:
            st = str(row["status"])
            src = str(row["source"])
            cnt = int(row["cnt"])
            hits = int(row["hits"])
            by_status[st] = by_status.get(st, 0) + cnt
            by_source[src] = by_source.get(src, 0) + cnt
            total += cnt
            total_hits += hits
        return {
            "total": total,
            "total_hits": total_hits,
            "by_status": by_status,
            "by_source": by_source,
            "revision": self.revision(),
        }

    async def recall_candidates(
        self,
        wd_general_tags: Mapping[str, float],
        *,
        ocr_text: str = "",
        recent_works: Sequence[str] = (),
        top_k: int = 3,
        min_matched_tags: int = 2,
        min_score: float = 0.28,
    ) -> list[CandidateMatch]:
        """Step-2 millisecond symbolic recall over ``active`` characters."""
        if top_k <= 0 or not wd_general_tags:
            return []

        observed: dict[str, float] = {}
        for raw_tag, raw_prob in wd_general_tags.items():
            tag = normalize_wd_tag(raw_tag)
            if not tag or tag in _GENERIC_NON_IDENTITY_TAGS:
                continue
            try:
                prob = float(raw_prob)
            except (TypeError, ValueError):
                continue
            if prob > 0.0:
                observed[tag] = max(observed.get(tag, 0.0), min(1.0, prob))

        if not observed:
            return []

        records = (
            self._active_cache
            if self._active_cache is not None
            else await self._refresh_active_cache()
        )
        if not records:
            return []

        matches: list[CandidateMatch] = []
        for rec in records:
            core_tags = [
                t for t in rec.core_wd_tags if t and t not in _GENERIC_NON_IDENTITY_TAGS
            ]
            if not core_tags:
                continue

            denom = 0.0
            numer = 0.0
            matched: list[str] = []
            for tag in core_tags:
                weight = 1.5 if tag in _HIGH_DISTINCTIVE_TAGS else 1.0
                denom += weight
                prob = observed.get(tag)
                if prob is not None:
                    numer += prob * weight
                    matched.append(tag)

            if denom <= 0.0 or not matched:
                continue

            base_recall = numer / denom
            ctx_hit = _context_matches_character(
                rec,
                ocr_text=ocr_text,
                recent_works=recent_works,
            )
            ctx_bonus = _CONTEXT_BONUS if ctx_hit else 0.0
            score = base_recall + ctx_bonus

            matched_count = len(matched)
            tag_gate_ok = matched_count >= min_matched_tags or (
                matched_count >= 1 and ctx_hit
            )
            if not tag_gate_ok or score < min_score:
                continue

            matches.append(
                CandidateMatch(
                    character=rec,
                    score=score,
                    matched_tags=tuple(matched),
                    matched_count=matched_count,
                    context_bonus=ctx_bonus,
                    context_matched=ctx_hit,
                )
            )

        matches.sort(
            key=lambda m: (m.score, m.matched_count, m.character.hit_count),
            reverse=True,
        )
        return matches[:top_k]
