"""Knowledge Base (KB) core module for Spectra-bot (PR2).

Implements:
- Minimal 3-table SQLite schema (``kb_entity``, ``kb_alias``, ``kb_evidence``)
  plus idempotent legacy rename ``group_jargon -> group_jargon_legacy`` (no DROP).
- Shared UTC+8 04:00 day-cutoff helper :func:`kb_day` and reused :func:`norm`
  from :mod:`spectra.web_search`.
- Channel A (group jargon/memes) extraction and 3 anti-poisoning gates
  (``group_term`` vs ``public_ref``, numeric/date/version gate, and dual
  promotion tracks ``anchor`` + ``usage`` with learner & echo filtering).
- Channel B (public facts / ``web`` channel) promotion eligibility, 3 quality
  gates (``same_referent``, whitelist vs multi-domain + char 3-gram Jaccard,
  alias filtering), single-group-first promotion, and pre-write entity resolution.
- Shadowing, anti-resurrection ``veto`` (including global ``group_id='*'``),
  scoped evidence union, and lifecycle GC.
- Online 3-layer recall (Layer 1 exact verified matcher, Layer 2 in-memory topic
  sticky, Layer 3 :class:`VectorIndex` fallback with default shadow-only trace)
  and dual-end injection formatters (Director compact / Speaker full).
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import re
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import uuid4

import aiosqlite

from spectra.config import KBConfig
from spectra.db import Database
from spectra.embedding import EmbeddingClient, pack_normalized_vector
from spectra.model_transport import get_current_trace_id, model_call_scope
from spectra.vector_index import VectorIndex
from spectra.web_search import norm

logger = logging.getLogger(__name__)

_UTC8 = timezone(timedelta(hours=8))
_DAY_CUTOFF_HOURS = 4
_SECONDS_PER_DAY = 86400

KBBasis = Literal["anchor", "usage", "web", "manual"]
KBEvidenceKind = Literal["use", "anchor", "search", "asked", "veto", "shadow"]
KBGroupCandidateKind = Literal["group_term", "public_ref"]

VALID_BASES: frozenset[str] = frozenset({"anchor", "usage", "web", "manual"})
VALID_EVIDENCE_KINDS: frozenset[str] = frozenset(
    {"use", "anchor", "search", "asked", "veto", "shadow"}
)
USAGE_INFERRED_SUFFIX = "（据用法推断）"
HARD_MAX_INJECT_CARDS = 3
HARD_MAX_INJECT_CHARS = 600
MAX_USAGE_QUOTE_CHARS = 30
MIN_USAGE_QUOTE_CHARS = 2
MIN_ECHO_NORM_CHARS = 2
_MAX_STICKY_TOPICS = 512
_STICKY_TTL_SECONDS = 30 * 60
LEARNER_EVIDENCE_REF = "learner"
BOT_ASK_EVIDENCE_REF = "bot_ask"
HIT_EVIDENCE_REF = "hit"

_KB_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE kb_entity (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scope TEXT NOT NULL,
        name TEXT NOT NULL,
        card TEXT NOT NULL,
        basis TEXT NOT NULL CHECK(basis IN ('anchor','usage','web','manual')),
        sources_json TEXT,
        embedding BLOB,
        embedding_model TEXT,
        verified_at INTEGER,
        updated_at INTEGER NOT NULL
    );

    CREATE INDEX idx_kb_entity_scope_verified ON kb_entity(scope, verified_at);

    CREATE TABLE kb_alias (
        alias_norm TEXT NOT NULL,
        entity_id INTEGER NOT NULL REFERENCES kb_entity(id) ON DELETE CASCADE,
        PRIMARY KEY (alias_norm, entity_id)
    );

    CREATE TABLE kb_evidence (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        group_id TEXT NOT NULL,
        term_norm TEXT NOT NULL,
        kind TEXT NOT NULL
            CHECK(kind IN ('use','anchor','search','asked','veto','shadow')),
        user_id TEXT NOT NULL DEFAULT '',
        day INTEGER NOT NULL,
        msg_id INTEGER,
        ref TEXT NOT NULL DEFAULT '',
        created_at INTEGER NOT NULL,
        UNIQUE(group_id, term_norm, kind, user_id, day, ref)
    );

    CREATE INDEX idx_kb_evidence_group_term ON kb_evidence(group_id, term_norm);
    """,
)

# Numeric / date / version gate patterns (applied to meaning body only).
_DATE_OR_VERSION_RE = re.compile(
    r"\d+\s*月\s*\d+\s*[日号]"
    r"|\d{4}\s*年\s*\d+\s*月"
    r"|(?<![A-Za-z])v\d+(?:\.\d+)*"
    r"|更新后",
    re.IGNORECASE,
)
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_DECIMAL_VERSION_RE = re.compile(r"\d+\.\d+")

# Question / learner / hedge / rebuttal / definition patterns.
_QUESTION_RE = re.compile(
    r"[?？]"
    r"|[吗呢](?:$|[！!。…\s,，])"
    r"|还是说|是不是|难道|什么意思|啥意思|啥梗|什么梗|啥玩意|什么玩意|啥是"
    r"|是啥(?:$|[！!。…\s,，呀啊呢吧]|玩意|东西|意思)"
    r"|(?:(?<!就)是什么|是谁)(?:$|[！!。…\s,，呀啊呢吧]|来着|东西|玩意|意思|人(?:$|[！!。…\s,，]))",
)
_LEARNER_RE = re.compile(
    r"不懂|没见过|没听过|没听说|什么意思|啥意思|啥梗|什么梗|啥是|是啥"
    r"|不太懂|看不懂|没看懂|求科普|求解|啥玩意|什么玩意|没玩过|没接住|不认识",
)
_HEDGE_RE = re.compile(
    r"可能|疑似|大概|或许|好像|似乎|不确定|猜测|推测|疑为|未知|不明|暂不确定"
    r"|待考|未明|存疑|待确认|待核实|尚不清楚|有待考证"
)
_DEFINITION_RE = re.compile(
    r"就是|意思是|简称|俗称|外号|代指|谐音|叫做|叫作|[=＝]|是|指"
)
_REBUTTAL_RE = re.compile(
    r"不对|不是吧|不是的|错了吧|胡说|搞错了|不是这个意思|认错了|认混|不是指|并非|别瞎说|瞎编|不是那个"
)

# Common two-label public suffixes for stdlib registered-domain extraction.
_MULTI_PART_TLDS: frozenset[str] = frozenset(
    {
        "com.cn",
        "org.cn",
        "net.cn",
        "gov.cn",
        "edu.cn",
        "ac.cn",
        "co.uk",
        "org.uk",
        "ac.uk",
        "co.jp",
        "ne.jp",
        "or.jp",
        "ac.jp",
        "com.tw",
        "org.tw",
        "com.hk",
        "org.hk",
        "com.au",
        "org.au",
        "co.kr",
    }
)

# High-frequency common words rejected as web aliases.
_DEFAULT_COMMON_WORDS: frozenset[str] = frozenset(
    {
        "游戏",
        "角色",
        "视频",
        "问题",
        "什么",
        "怎么",
        "为什么",
        "一个",
        "这个",
        "那个",
        "他们",
        "我们",
        "你们",
        "今天",
        "明天",
        "昨天",
        "现在",
        "时候",
        "地方",
        "东西",
        "事情",
        "意思",
        "更新",
        "版本",
        "官方",
        "官网",
        "攻略",
        "介绍",
        "教程",
        "下载",
        "新闻",
        "活动",
        "技能",
        "装备",
        "卡牌",
        "系统",
        "玩家",
        "世界",
        "故事",
        "漫画",
        "动画",
        "番剧",
        "电影",
        "音乐",
        "人物",
        "皮肤",
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "game",
        "wiki",
        "news",
        "info",
        "home",
        "page",
    }
)

_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9_+#.-]")


# ---------------------------------------------------------------------------
# Shared Helpers & Data Models
# ---------------------------------------------------------------------------


def kb_day(ts: int | float) -> int:
    """Return ``YYYYMMDD`` integer day in UTC+8 with a 04:00 cutoff.

    All KB evidence writes, promotion gates, and GC windows call this function.
    For example, ``2026-12-17 03:59:59+08:00`` maps to ``20261216``, while
    ``2026-12-17 04:00:00+08:00`` maps to ``20261217``.
    """
    shifted = datetime.fromtimestamp(float(ts), tz=_UTC8) - timedelta(
        hours=_DAY_CUTOFF_HOURS
    )
    return shifted.year * 10000 + shifted.month * 100 + shifted.day


def _is_ascii_word_char(ch: str) -> bool:
    return bool(ch) and _ASCII_WORD_RE.fullmatch(ch) is not None


@functools.lru_cache(maxsize=2048)
def compile_kb_term_pattern(term: str) -> re.Pattern[str]:
    """Compile an ASCII-boundary-safe, case-insensitive pattern for ``term``."""
    cleaned = term.strip()
    escaped = re.escape(cleaned)
    prefix = r"(?<![A-Za-z0-9_+#])" if _is_ascii_word_char(cleaned[0]) else ""
    suffix = r"(?![A-Za-z0-9_+#])" if _is_ascii_word_char(cleaned[-1]) else ""
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


def _truncate_card(text: str, max_chars: int) -> str:
    cleaned = str(text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 1)].rstrip() + "…"


def _first_sentence(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    for sep in ("。", "；", "\n", "！", "？", "!", "?"):
        idx = cleaned.find(sep)
        if idx > 0:
            return cleaned[: idx + (0 if sep == "\n" else 1)].strip()
    return cleaned


@dataclass(slots=True, frozen=True)
class KBEntity:
    """Immutable row from ``kb_entity`` paired with its aliases."""

    id: int
    scope: str
    name: str
    card: str
    basis: KBBasis
    sources: tuple[str, ...]
    embedding: bytes | None
    embedding_model: str | None
    verified_at: int | None
    updated_at: int
    aliases: tuple[str, ...] = ()

    @property
    def is_verified(self) -> bool:
        return self.verified_at is not None

    def to_dict(self, *, include_embedding: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "scope": self.scope,
            "name": self.name,
            "card": self.card,
            "basis": self.basis,
            "sources": list(self.sources),
            "embedding_model": self.embedding_model,
            "verified_at": self.verified_at,
            "verified": self.is_verified,
            "updated_at": self.updated_at,
            "aliases": list(self.aliases),
        }
        if include_embedding:
            out["has_embedding"] = self.embedding is not None
        return out


@dataclass(slots=True, frozen=True)
class KBEvidence:
    """Immutable row from ``kb_evidence``."""

    id: int
    group_id: str
    term_norm: str
    kind: KBEvidenceKind
    user_id: str
    day: int
    msg_id: int | None
    ref: str
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "group_id": self.group_id,
            "term_norm": self.term_norm,
            "kind": self.kind,
            "user_id": self.user_id,
            "day": self.day,
            "msg_id": self.msg_id,
            "ref": self.ref,
            "created_at": self.created_at,
        }


@dataclass(slots=True, frozen=True)
class KBSourceMessage:
    """Minimal message record fed into Channel A gates."""

    msg_id: int | None
    user_id: str
    role: str
    content: str
    created_at: int


@dataclass(slots=True, frozen=True)
class WebSource:
    """Single search result record fed into Channel B gates."""

    url: str
    title: str = ""
    snippet: str = ""


@dataclass(slots=True, frozen=True)
class KBIngestResult:
    """Outcome of a Channel A or Channel B ingestion attempt."""

    status: Literal[
        "verified",
        "candidate",
        "evidence_only",
        "merged",
        "rejected",
    ]
    reason: str
    entity_id: int | None = None
    basis: str | None = None
    evidence_written: int = 0


@dataclass(slots=True, frozen=True)
class KBEvidenceStats:
    """Scoped evidence union statistics for an entity."""

    entity_id: int
    scope: str
    distinct_days: int
    distinct_users: int
    distinct_groups: int
    latest_created_at: int
    total_rows: int


@dataclass(slots=True, frozen=True)
class KBGCReport:
    """Summary returned by :meth:`KnowledgeBase.run_gc`."""

    candidates_deleted: int
    entities_deleted: int
    evidence_deleted: int
    web_refresh_due: int


@dataclass(slots=True, frozen=True)
class KBWebDistillReport:
    """Summary returned by :meth:`KBWebDistiller.run_web_distillation_once`."""

    attempted: int = 0
    created: int = 0
    merged: int = 0
    refreshed: int = 0
    fallback_usage: int = 0
    shadowed: int = 0
    skipped: int = 0
    failed: int = 0
    searches_used: int = 0


@dataclass(slots=True, frozen=True)
class KBRecallResult:
    """Result of online 3-layer KB recall."""

    entities: tuple[KBEntity, ...]
    layer_hits: dict[str, list[int]] = field(default_factory=dict)
    vector_shadow_trace: tuple[dict[str, Any], ...] = ()
    director_items: tuple[dict[str, str], ...] = ()
    speaker_text: str = ""


# ---------------------------------------------------------------------------
# Pure Gate Functions (Channel A & Channel B)
# ---------------------------------------------------------------------------


def check_numeric_gate(term: str, meaning: str) -> tuple[bool, str]:
    """Check numeric/date/version hard gate on ``meaning`` body only.

    Numbers embedded in ``term`` itself (e.g. ``648``, ``塔2``) are allowed.
    Dates, version numbers (``\\d+月\\d+日``, ``v\\d``, ``\\d+\\.\\d+``,
    ``更新后``), and numeric assertions outside ``term`` are rejected.
    """
    m = str(meaning or "").strip()
    t = str(term or "").strip()
    if not m:
        return False, "empty_meaning"
    if _DATE_OR_VERSION_RE.search(m) is not None:
        return False, "date_or_version_in_meaning"
    term_nums = set(_NUMBER_TOKEN_RE.findall(t))
    for dec in _DECIMAL_VERSION_RE.findall(m):
        if dec not in term_nums:
            return False, f"version_or_decimal_in_meaning:{dec}"
    meaning_nums = set(_NUMBER_TOKEN_RE.findall(m))
    extra = meaning_nums - term_nums
    if extra:
        return False, f"extra_numeric_assertion:{sorted(extra)[0]}"
    return True, "ok"


def is_question_text(text: str) -> bool:
    """Return ``True`` if ``text`` is a question or interrogative."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return False
    return _QUESTION_RE.search(cleaned) is not None


def is_learner_text(text: str, term: str) -> bool:
    """Return ``True`` if ``text`` asks about ``term`` or professes ignorance."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return False
    if _LEARNER_RE.search(cleaned) is not None:
        t_norm = norm(term)
        if not t_norm or t_norm in norm(cleaned):
            return True
    if is_question_text(cleaned):
        t_norm = norm(term)
        if t_norm and t_norm in norm(cleaned):
            return True
    return False


def is_hedge_or_uncertain(text: str) -> bool:
    """Return ``True`` if ``text`` contains hedging/uncertainty phrasing."""
    return _HEDGE_RE.search(str(text or "")) is not None


def is_rebuttal_text(text: str) -> bool:
    """Return ``True`` if ``text`` appears to rebut a prior definition."""
    return _REBUTTAL_RE.search(str(text or "")) is not None


def has_definition_pattern(text: str) -> bool:
    """Return ``True`` if ``text`` contains an explicit definition phrase."""
    return _DEFINITION_RE.search(str(text or "")) is not None


def is_valid_kb_term_norm(
    term_norm: str,
    *,
    common_words: Collection[str] = (),
) -> bool:
    """Return ``True`` if ``term_norm`` is not empty, single-char, or a stopword."""
    tn = str(term_norm or "").strip()
    if not tn or len(tn) <= 1:
        return False
    if tn in _DEFAULT_COMMON_WORDS:
        return False
    if common_words and tn in {norm(w) for w in common_words if norm(w)}:
        return False
    return True


def parse_msg_id(raw: Any) -> int | None:
    """Safely parse a message ID (int, ``'123'``, or ``'#123'``) without raising."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw >= 0 else None
    if isinstance(raw, str):
        cleaned = raw.strip().lstrip("#").strip()
        if cleaned.isdigit():
            return int(cleaned)
    return None


def validate_usage_quotes(
    quotes: Sequence[Mapping[str, Any]],
    source_messages: Sequence[KBSourceMessage],
    *,
    term: str,
    aliases: Sequence[str] = (),
    learner_user_ids: Collection[str] = (),
) -> tuple[bool, str, list[dict[str, Any]]]:
    """Validate LLM-supplied usage quotes against hard code rules.

    Rules:
    1. Exclude ``role == 'assistant'`` from both quotes and context.
    2. Each quote is 2–30 chars, not a question (nor is its source message),
       and substantive (``len(norm(q)) >= max(3, len(norm(term)) + 2)``).
    3. Author ``user_id`` must not be in ``learner_user_ids`` (learners who
       asked about ``term`` or said "不懂/没见过" within the learner window).
    4. Verbatim substring match against a human source message that contains
       ``norm(term)`` (or a valid alias), AND must not be an echo substring
       (length ``>= max(2, len(norm(term)))``) of an earlier message from a
       different user.
    """
    human_msgs = sorted(
        (m for m in source_messages if str(m.role).strip().lower() != "assistant"),
        key=lambda m: (int(m.created_at), int(m.msg_id or 0)),
    )
    if not human_msgs:
        return False, "no_human_messages", []

    t_norm = norm(term)
    term_norms = {t_norm} | {norm(a) for a in aliases if norm(a)}
    term_norms.discard("")
    min_clue_norm_len = max(3, len(t_norm) + 2) if t_norm else 3
    echo_min_norm_len = max(MIN_ECHO_NORM_CHARS, len(t_norm)) if t_norm else 2

    learners = {str(u).strip() for u in learner_user_ids if str(u).strip()}
    accepted: list[dict[str, Any]] = []
    last_reject = "no_quotes"

    for raw_q in quotes:
        if not isinstance(raw_q, Mapping):
            last_reject = "malformed_quote"
            continue
        q_text = str(raw_q.get("quote") or "").strip()
        if len(q_text) < MIN_USAGE_QUOTE_CHARS or len(q_text) > MAX_USAGE_QUOTE_CHARS:
            last_reject = "quote_length_invalid"
            continue
        if is_question_text(q_text):
            last_reject = "quote_is_question"
            continue

        q_norm = norm(q_text)
        if len(q_norm) < min_clue_norm_len:
            last_reject = "quote_too_short_for_clue"
            continue

        req_uid = str(raw_q.get("user_id") or "").strip()
        raw_mid = raw_q.get("msg_id")
        req_mid: int | None = None
        if raw_mid is not None:
            req_mid = parse_msg_id(raw_mid)
            if req_mid is None:
                last_reject = "quote_invalid_msg_id"
                continue

        matched_msg: KBSourceMessage | None = None
        for msg in human_msgs:
            if req_mid is not None:
                if msg.msg_id is None or int(msg.msg_id) != req_mid:
                    continue
            if req_uid and str(msg.user_id).strip() != req_uid:
                continue
            if q_text in msg.content:
                matched_msg = msg
                break

        if matched_msg is None:
            last_reject = "quote_not_verbatim"
            continue

        if term_norms:
            msg_norm = norm(matched_msg.content)
            if not any(an in msg_norm for an in term_norms):
                last_reject = "source_msg_missing_term"
                continue

        uid = str(matched_msg.user_id).strip()
        if not uid:
            last_reject = "quote_missing_user"
            continue
        if uid in learners:
            last_reject = "quote_from_learner"
            continue
        if is_question_text(matched_msg.content):
            last_reject = "source_msg_is_question"
            continue

        # Check echo substring of any earlier message from another user.
        is_echo = False
        if len(q_norm) >= echo_min_norm_len:
            for earlier in human_msgs:
                earlier_key = (int(earlier.created_at), int(earlier.msg_id or 0))
                curr_key = (
                    int(matched_msg.created_at),
                    int(matched_msg.msg_id or 0),
                )
                if earlier_key >= curr_key:
                    break
                if str(earlier.user_id).strip() == uid:
                    continue
                if q_norm in norm(earlier.content):
                    is_echo = True
                    break
        if is_echo:
            last_reject = "quote_is_echo"
            continue

        accepted.append(
            {
                "quote": q_text,
                "user_id": uid,
                "msg_id": matched_msg.msg_id,
                "created_at": int(matched_msg.created_at),
                "day": kb_day(matched_msg.created_at),
            }
        )

    if not accepted:
        return False, last_reject, []
    return True, "ok", accepted


def extract_registered_domain(url: str) -> str:
    """Extract the registered (eTLD+1) domain from ``url`` using stdlib."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = "https://" + raw
    try:
        host = (urlparse(raw).hostname or "").strip().lower().rstrip(".")
    except ValueError:
        return ""
    if not host or "." not in host:
        return host
    parts = host.split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in _MULTI_PART_TLDS:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _host_matches_domain(host: str, domain: str) -> bool:
    h = host.strip().lower().rstrip(".")
    d = domain.strip().lower().rstrip(".")
    if not h or not d:
        return False
    return h == d or h.endswith("." + d)


def _extract_host(url: str) -> str:
    raw = str(url or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = "https://" + raw
    try:
        return (urlparse(raw).hostname or "").strip().lower().rstrip(".")
    except ValueError:
        return ""


def is_whitelisted_domain(url: str, whitelist: Sequence[str]) -> bool:
    host = _extract_host(url)
    return any(_host_matches_domain(host, d) for d in whitelist)


def is_blacklisted_domain(url: str, blacklist: Sequence[str]) -> bool:
    host = _extract_host(url)
    return any(_host_matches_domain(host, d) for d in blacklist)


def char_3gram_jaccard(a: str, b: str) -> float:
    """Compute character 3-gram Jaccard similarity on normalized strings."""
    na = norm(a)
    nb = norm(b)
    if not na or not nb:
        return 0.0
    ga = {na[i : i + 3] for i in range(len(na) - 2)} if len(na) >= 3 else {na}
    gb = {nb[i : i + 3] for i in range(len(nb) - 2)} if len(nb) >= 3 else {nb}
    union = ga | gb
    if not union:
        return 0.0
    return len(ga & gb) / len(union)


def check_web_sources_gate(
    sources: Sequence[WebSource],
    *,
    whitelist: Sequence[str],
    blacklist: Sequence[str],
    jaccard_threshold: float = 0.60,
) -> tuple[bool, bool, str, list[WebSource]]:
    """Validate web search sources for Channel B.

    Returns ``(passed, is_authoritative, reason, accepted_sources)``.
    - Blacklisted domains are always excluded.
    - A single whitelisted domain passes immediately (``is_authoritative=True``).
    - Otherwise requires >= 2 distinct registered domains whose snippets have
      character 3-gram Jaccard strictly less than ``jaccard_threshold``.
    """
    clean = [
        s for s in sources if s.url and not is_blacklisted_domain(s.url, blacklist)
    ]
    if not clean:
        return False, False, "no_non_blacklisted_sources", []

    wl_hits = [s for s in clean if is_whitelisted_domain(s.url, whitelist)]
    if wl_hits:
        return True, True, "whitelist_hit", clean

    # Non-whitelist: deduplicate by registered domain keeping richest snippet.
    by_domain: dict[str, WebSource] = {}
    for s in clean:
        dom = extract_registered_domain(s.url)
        if not dom:
            continue
        prev = by_domain.get(dom)
        if prev is None or len(s.snippet) > len(prev.snippet):
            by_domain[dom] = s

    dom_sources = list(by_domain.values())
    if len(dom_sources) < 2:
        return False, False, "insufficient_distinct_domains", []

    # Find at least one pair with non-empty, independent snippets (Jaccard < threshold).
    for i in range(len(dom_sources)):
        text_i = dom_sources[i].snippet or dom_sources[i].title
        if not norm(text_i):
            continue
        for j in range(i + 1, len(dom_sources)):
            text_j = dom_sources[j].snippet or dom_sources[j].title
            if not norm(text_j):
                continue
            sim = char_3gram_jaccard(text_i, text_j)
            if sim < jaccard_threshold:
                return True, False, "multi_domain_independent", dom_sources

    return False, False, "snippets_too_similar", []


def filter_web_aliases(
    candidates: Sequence[str],
    *,
    query: str,
    canonical_name: str,
    source_texts: Sequence[str],
    common_words: Collection[str] = (),
) -> list[str]:
    """Filter candidate web aliases to prevent global regex false triggers.

    Only keeps aliases matching ``query``, ``canonical_name``, or appearing
    verbatim (normalized) in ``>= 2`` distinct ``source_texts``. Rejects
    single-character aliases and high-frequency common words.
    """
    stop = _DEFAULT_COMMON_WORDS | {norm(w) for w in common_words if norm(w)}
    q_norm = norm(query)
    c_norm = norm(canonical_name)
    norm_sources = [norm(t) for t in source_texts if isinstance(t, str) and t.strip()]

    kept: list[str] = []
    seen_norms: set[str] = set()
    for raw in candidates:
        cleaned = str(raw or "").strip()
        an = norm(cleaned)
        if not an or len(an) <= 1 or an in stop or an in seen_norms:
            continue
        if an == q_norm or an == c_norm:
            kept.append(cleaned)
            seen_norms.add(an)
            continue
        hits = sum(1 for st in norm_sources if an in st)
        if hits >= 2:
            kept.append(cleaned)
            seen_norms.add(an)
    return kept


# ---------------------------------------------------------------------------
# Dual-End Injection Formatters
# ---------------------------------------------------------------------------


def format_kb_for_director(
    entities: Sequence[KBEntity],
    *,
    max_cards: int = HARD_MAX_INJECT_CARDS,
    max_chars_per_card: int = 40,
) -> list[dict[str, str]]:
    """Format recalled KB entities for Director: name + first sentence (<=40 chars)."""
    cap = min(HARD_MAX_INJECT_CARDS, max(0, int(max_cards)))
    per_card = max(8, int(max_chars_per_card))
    out: list[dict[str, str]] = []
    for ent in entities[:cap]:
        first = _first_sentence(ent.card)
        budget = max(4, per_card - len(ent.name) - 1)
        if len(first) > budget:
            first = first[: max(1, budget - 1)].rstrip() + "…"
        out.append({"term": ent.name, "meaning": first})
    return out


def format_kb_for_speaker(
    entities: Sequence[KBEntity],
    *,
    max_cards: int = HARD_MAX_INJECT_CARDS,
    max_chars: int = HARD_MAX_INJECT_CHARS,
    wrap_tag: bool = True,
) -> str:
    """Format recalled KB entities for Speaker with hard caps (3 cards / 600 chars).

    Appends ``（据用法推断）`` for ``basis == 'usage'`` entities.
    """
    cap = min(HARD_MAX_INJECT_CARDS, max(0, int(max_cards)))
    char_cap = min(HARD_MAX_INJECT_CHARS, max(0, int(max_chars)))
    header = "知识库参考（仅供理解语境，请自然交流勿生硬解释）："
    lines: list[str] = []
    used_chars = len(header)

    for ent in entities[:cap]:
        body = ent.card.strip()
        if ent.basis == "usage" and USAGE_INFERRED_SUFFIX not in body:
            body = f"{body}{USAGE_INFERRED_SUFFIX}"
        line = f"- {ent.name}：{body}"
        added = 1 + len(line)
        if used_chars + added > char_cap:
            remaining = char_cap - used_chars - len(f"\n- {ent.name}：")
            if remaining < 8:
                break
            if ent.basis == "usage":
                inner_budget = remaining - len(USAGE_INFERRED_SUFFIX) - 1
                if inner_budget < 4:
                    break
                trimmed = (
                    ent.card.strip()[:inner_budget].rstrip()
                    + "…"
                    + USAGE_INFERRED_SUFFIX
                )
            else:
                trimmed = body[: remaining - 1].rstrip() + "…"
            line = f"- {ent.name}：{trimmed}"
            lines.append(line)
            break
        lines.append(line)
        used_chars += added

    if not lines:
        return ""
    content = header + "\n" + "\n".join(lines)
    if not wrap_tag:
        return content
    return f"<system_reminder>\n{content}\n</system_reminder>"


# ---------------------------------------------------------------------------
# Row Deserialization Helpers
# ---------------------------------------------------------------------------


def _parse_sources_json(raw: Any) -> tuple[str, ...]:
    if not raw or not isinstance(raw, str):
        return ()
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(x).strip() for x in parsed if str(x).strip())


def _row_to_entity(row: aiosqlite.Row, aliases: Sequence[str] = ()) -> KBEntity:
    return KBEntity(
        id=int(row["id"]),
        scope=str(row["scope"]),
        name=str(row["name"]),
        card=str(row["card"]),
        basis=str(row["basis"]),  # type: ignore[arg-type]
        sources=_parse_sources_json(row["sources_json"]),
        embedding=bytes(row["embedding"]) if row["embedding"] is not None else None,
        embedding_model=(
            str(row["embedding_model"]) if row["embedding_model"] is not None else None
        ),
        verified_at=(
            int(row["verified_at"]) if row["verified_at"] is not None else None
        ),
        updated_at=int(row["updated_at"]),
        aliases=tuple(aliases),
    )


def _row_to_evidence(row: aiosqlite.Row) -> KBEvidence:
    return KBEvidence(
        id=int(row["id"]),
        group_id=str(row["group_id"]),
        term_norm=str(row["term_norm"]),
        kind=str(row["kind"]),  # type: ignore[arg-type]
        user_id=str(row["user_id"]),
        day=int(row["day"]),
        msg_id=int(row["msg_id"]) if row["msg_id"] is not None else None,
        ref=str(row["ref"]),
        created_at=int(row["created_at"]),
    )


@dataclass(slots=True, frozen=True)
class _CompiledMatcherEntry:
    entity: KBEntity
    alias_norms: frozenset[str]
    patterns: tuple[re.Pattern[str], ...]


# ---------------------------------------------------------------------------
# KnowledgeBase Store
# ---------------------------------------------------------------------------


class KnowledgeBase:
    """Async knowledge-base store, gate engine, and 3-layer recall manager."""

    def __init__(
        self,
        db: Database,
        config: KBConfig | None = None,
        *,
        embedding_client: EmbeddingClient | None = None,
        wall_clock_fn: Callable[[], float] | None = None,
        on_layer1_hit: (
            Callable[[str, tuple[KBEntity, ...], str, int], Any] | None
        ) = None,
    ) -> None:
        self._db = db
        self._config = config or KBConfig()
        self._embedding_client = embedding_client
        self._wall_clock_fn = wall_clock_fn or time.time
        self._on_layer1_hit = on_layer1_hit
        self._same_referent_checker: (
            Callable[[str, str, KBEntity], Awaitable[str]] | None
        ) = None
        self._vector_index = VectorIndex(loader=self._load_verified_vectors)
        self._matcher_version: int = 0
        self._matcher_built_version: int = -1
        self._matcher_entries: tuple[_CompiledMatcherEntry, ...] = ()
        self._entities_by_id: dict[int, KBEntity] = {}
        self._topic_sticky: OrderedDict[str, tuple[list[int], float]] = OrderedDict()
        self._hit_tasks: set[asyncio.Task[Any]] = set()

    @property
    def config(self) -> KBConfig:
        return self._config

    @property
    def vector_index(self) -> VectorIndex:
        return self._vector_index

    def _now(self, now: int | None = None) -> int:
        return int(self._wall_clock_fn()) if now is None else int(now)

    def set_same_referent_checker(
        self,
        checker: Callable[[str, str, KBEntity], Awaitable[str]] | None,
    ) -> None:
        """Attach async checker ``(term, local_meaning, global_entity) -> verdict``."""
        self._same_referent_checker = checker

    def _invalidate_caches(self) -> None:
        self._matcher_version += 1
        self._vector_index.invalidate()

    def _resolve_target_model_tag(self) -> str | None:
        client = self._embedding_client
        if client is None:
            return None
        resolver = getattr(client, "resolve_target_model_tag", None)
        if callable(resolver):
            tag = resolver(asymmetric=True)
            return str(tag) if isinstance(tag, str) and tag else None
        return None

    async def init(self) -> None:
        """Create KB tables and rename ``group_jargon`` -> ``group_jargon_legacy``."""
        await self._db.migrate("kb", _KB_MIGRATIONS)
        await self._rename_legacy_jargon_table()
        self._invalidate_caches()

    async def _rename_legacy_jargon_table(self) -> None:
        """Idempotently rename ``group_jargon`` to legacy table (never DROP)."""
        async with self._db.transaction() as tx:
            rows = await tx.fetchall(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name IN ('group_jargon', 'group_jargon_legacy')"
            )
            names = {str(r["name"]) for r in rows}
            if "group_jargon" in names and "group_jargon_legacy" not in names:
                await tx.execute(
                    "ALTER TABLE group_jargon RENAME TO group_jargon_legacy"
                )
                logger.info("Renamed legacy table group_jargon -> group_jargon_legacy.")

    # ------------------------------------------------------------------
    # Evidence Helpers
    # ------------------------------------------------------------------

    async def record_evidence(
        self,
        group_id: str,
        term: str,
        kind: KBEvidenceKind,
        *,
        user_id: str = "",
        day: int | None = None,
        msg_id: int | None = None,
        ref: str = "",
        now: int | None = None,
    ) -> bool:
        """Insert a ``kb_evidence`` row via ``INSERT OR IGNORE``.

        Returns ``True`` if a new row was inserted, ``False`` if ignored/invalid.
        """
        if kind not in VALID_EVIDENCE_KINDS:
            raise ValueError(f"Invalid evidence kind: {kind!r}")
        gid = str(group_id or "").strip()
        tn = norm(term)
        if not gid or not tn:
            return False
        ts = self._now(now)
        uid = "" if kind in ("veto", "shadow") else str(user_id or "").strip()
        ev_day = (
            0
            if kind in ("veto", "shadow")
            else (kb_day(ts) if day is None else int(day))
        )
        ev_ref = str(ref or "").strip()
        res = await self._db.execute(
            """
            INSERT OR IGNORE INTO kb_evidence (
                group_id, term_norm, kind, user_id, day, msg_id, ref, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (gid, tn, kind, uid, ev_day, msg_id, ev_ref, ts),
        )
        if kind in ("veto", "shadow") and res.rowcount > 0:
            self._invalidate_caches()
        return res.rowcount > 0

    async def add_veto(
        self, group_id: str, term: str, *, now: int | None = None
    ) -> bool:
        """Add a veto row (``day=0, user_id='', ref=''``). Use ``'*'`` for global."""
        return await self.record_evidence(
            group_id, term, "veto", user_id="", day=0, ref="", now=now
        )

    async def add_shadow(
        self,
        group_id: str,
        term: str,
        global_entity_id: int,
        *,
        now: int | None = None,
    ) -> bool:
        """Mute a ``global`` entity in ``group_id`` via ``kind='shadow'``."""
        return await self.record_evidence(
            group_id,
            term,
            "shadow",
            user_id="",
            day=0,
            ref=str(int(global_entity_id)),
            now=now,
        )

    async def is_vetoed(self, group_id: str, term_norm: str) -> bool:
        if not term_norm:
            return False
        row = await self._db.fetchone(
            """
            SELECT 1 FROM kb_evidence
            WHERE kind = 'veto' AND term_norm = ? AND group_id IN (?, '*')
            LIMIT 1
            """,
            (term_norm, group_id),
        )
        return row is not None

    async def list_vetoes(
        self,
        *,
        group_id: str = "",
        q: str = "",
        limit: int = 200,
    ) -> list[KBEvidence]:
        where = ["kind = 'veto'"]
        params: list[Any] = []
        gid = str(group_id or "").strip()
        if gid:
            where.append("group_id = ?")
            params.append(gid)
        qn = norm(q)
        if qn:
            where.append("term_norm LIKE ?")
            params.append(f"%{qn}%")
        params.append(max(1, min(500, int(limit))))
        rows = await self._db.fetchall(
            f"""
            SELECT id, group_id, term_norm, kind, user_id, day, msg_id, ref, created_at
            FROM kb_evidence
            WHERE {" AND ".join(where)}
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            tuple(params),
        )
        return [_row_to_evidence(r) for r in rows]

    async def delete_veto(self, veto_id: int) -> bool:
        res = await self._db.execute(
            "DELETE FROM kb_evidence WHERE id = ? AND kind = 'veto'",
            (int(veto_id),),
        )
        if res.rowcount > 0:
            self._invalidate_caches()
            return True
        return False

    # ------------------------------------------------------------------
    # Entity CRUD & Same-Scope Deduplication
    # ------------------------------------------------------------------

    async def _fetch_aliases_map(
        self, entity_ids: Sequence[int]
    ) -> dict[int, list[str]]:
        if not entity_ids:
            return {}
        placeholders = ",".join("?" for _ in entity_ids)
        rows = await self._db.fetchall(
            f"SELECT entity_id, alias_norm FROM kb_alias "
            f"WHERE entity_id IN ({placeholders}) ORDER BY alias_norm ASC",
            tuple(int(i) for i in entity_ids),
        )
        out: dict[int, list[str]] = {int(i): [] for i in entity_ids}
        for r in rows:
            out[int(r["entity_id"])].append(str(r["alias_norm"]))
        return out

    async def get_entity(self, entity_id: int) -> KBEntity | None:
        row = await self._db.fetchone(
            "SELECT id, scope, name, card, basis, sources_json, embedding, "
            "embedding_model, verified_at, updated_at FROM kb_entity WHERE id = ?",
            (int(entity_id),),
        )
        if row is None:
            return None
        amap = await self._fetch_aliases_map([int(row["id"])])
        return _row_to_entity(row, amap.get(int(row["id"]), ()))

    async def _find_entity_in_scope_tx(
        self, tx: Any, scope: str, alias_norms: Collection[str]
    ) -> aiosqlite.Row | None:
        norms = [a for a in alias_norms if a]
        if not norms:
            return None
        placeholders = ",".join("?" for _ in norms)
        return await tx.fetchone(
            f"""
            SELECT e.id, e.scope, e.name, e.card, e.basis, e.sources_json,
                   e.embedding, e.embedding_model, e.verified_at, e.updated_at
            FROM kb_entity e
            JOIN kb_alias a ON a.entity_id = e.id
            WHERE e.scope = ? AND a.alias_norm IN ({placeholders})
            ORDER BY (e.verified_at IS NOT NULL) DESC, e.id ASC
            LIMIT 1
            """,
            (scope, *norms),
        )

    async def _compute_doc_embedding(
        self, name: str, card: str
    ) -> tuple[bytes | None, str | None]:
        """Compute document embedding via ``EmbeddingClient.embed_one`` (outside tx)."""
        client = self._embedding_client
        if client is None:
            return None, None
        cfg = getattr(client, "_config", None)
        if cfg is not None and hasattr(cfg, "is_configured") and not cfg.is_configured:
            return None, None
        embed_fn = getattr(client, "embed_one", None)
        if not callable(embed_fn):
            return None, None
        text = f"{name}：{card}".strip("：")
        if not text:
            return None, None
        try:
            res = await embed_fn(text, text_type="document", scene="embedding_kb")
        except Exception:
            logger.debug("KB document embedding failed for %r.", name, exc_info=True)
            return None, None
        if res is None:
            return None, None
        blob = getattr(res, "blob", None)
        if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) == 0:
            return None, None
        tag = getattr(res, "model_tag", None) or self._resolve_target_model_tag()
        return bytes(blob), (str(tag) if tag else None)

    async def _refresh_entity_embedding_cas(
        self, entity_id: int, name: str, card: str, expected_updated_at: int
    ) -> None:
        """Compute embedding outside SQLite tx and write with CAS on ``updated_at``."""
        blob, model_tag = await self._compute_doc_embedding(name, card)
        if blob is None:
            return
        res = await self._db.execute(
            """
            UPDATE kb_entity
            SET embedding = ?, embedding_model = ?
            WHERE id = ? AND updated_at = ?
            """,
            (blob, model_tag, int(entity_id), int(expected_updated_at)),
        )
        if res.rowcount > 0:
            self._invalidate_caches()

    async def upsert_entity(
        self,
        *,
        scope: str,
        name: str,
        card: str,
        basis: KBBasis,
        aliases: Sequence[str] = (),
        sources: Sequence[str] = (),
        verified: bool = True,
        embedding: bytes | None = None,
        embedding_model: str | None = None,
        compute_embedding: bool = False,
        allow_overwrite_manual: bool = False,
        now: int | None = None,
    ) -> tuple[int, bool]:
        """Insert or merge a KB entity within ``scope``.

        Application-layer guarantee: never creates duplicate cards for the same
        ``norm(name)`` or overlapping ``alias_norm`` in the same ``scope``.
        Returns ``(entity_id, merged_existing)``.
        """
        if basis not in VALID_BASES:
            raise ValueError(f"Invalid KB basis: {basis!r}")
        sc = str(scope or "").strip()
        nm = str(name or "").strip()
        cd = _truncate_card(card, self._config.card_max_chars)
        if not sc or not nm or not cd:
            raise ValueError("scope, name, and card must be non-empty.")

        all_alias_norms = {norm(nm)} | {norm(a) for a in aliases if norm(a)}
        all_alias_norms.discard("")
        if not all_alias_norms:
            raise ValueError(
                "Entity must have at least one non-empty normalized alias."
            )

        emb_blob = embedding
        emb_model = embedding_model
        if emb_blob is None and compute_embedding and verified:
            emb_blob, emb_model = await self._compute_doc_embedding(nm, cd)

        ts = self._now(now)
        ver_ts = ts if verified else None
        src_list = list(
            dict.fromkeys(str(s).strip() for s in sources if str(s).strip())
        )

        async with self._db.transaction() as tx:
            existing = await self._find_entity_in_scope_tx(tx, sc, all_alias_norms)
            if existing is not None:
                eid = int(existing["id"])
                old_basis = str(existing["basis"])
                old_ver = existing["verified_at"]
                old_sources = list(_parse_sources_json(existing["sources_json"]))
                merged_sources = list(dict.fromkeys(old_sources + src_list))
                src_json = (
                    json.dumps(merged_sources, ensure_ascii=False)
                    if merged_sources
                    else None
                )

                old_card = str(existing["card"])
                allow_insert_aliases = True
                if old_basis == "manual" and not allow_overwrite_manual:
                    # Do not overwrite manual card or inject unverified aliases.
                    new_card = old_card
                    new_basis = old_basis
                    new_name = str(existing["name"])
                    new_ver = old_ver
                    allow_insert_aliases = False
                elif old_ver is not None and not verified:
                    # Unverified candidate must not overwrite verified card or aliases.
                    new_card = old_card
                    new_basis = old_basis
                    new_name = str(existing["name"])
                    new_ver = old_ver
                    allow_insert_aliases = False
                elif old_basis in ("anchor", "web") and basis == "usage":
                    # Do not downgrade anchor or web to usage.
                    new_card = old_card
                    new_basis = old_basis
                    new_name = str(existing["name"])
                    new_ver = old_ver if old_ver is not None else ver_ts
                else:
                    new_card = cd
                    new_basis = basis
                    new_name = str(existing["name"])
                    if basis == "manual" or basis == "anchor":
                        new_ver = ver_ts if ver_ts is not None else old_ver
                    else:
                        new_ver = old_ver if old_ver is not None else ver_ts

                if new_card != old_card:
                    final_emb = emb_blob
                    final_model = emb_model if emb_blob is not None else None
                else:
                    final_emb = (
                        emb_blob if emb_blob is not None else existing["embedding"]
                    )
                    final_model = (
                        emb_model
                        if emb_blob is not None
                        else existing["embedding_model"]
                    )
                await tx.execute(
                    """
                    UPDATE kb_entity
                    SET name = ?, card = ?, basis = ?, sources_json = ?,
                        embedding = ?, embedding_model = ?,
                        verified_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_name,
                        new_card,
                        new_basis,
                        src_json,
                        final_emb,
                        final_model,
                        new_ver,
                        ts,
                        eid,
                    ),
                )
                if allow_insert_aliases and all_alias_norms:
                    ph = ",".join("?" for _ in all_alias_norms)
                    conflict_rows = await tx.fetchall(
                        f"""
                        SELECT a.alias_norm FROM kb_alias a
                        JOIN kb_entity e ON e.id = a.entity_id
                        WHERE e.scope = ? AND e.id != ? AND a.alias_norm IN ({ph})
                        """,
                        (sc, eid, *all_alias_norms),
                    )
                    taken = {str(r["alias_norm"]) for r in conflict_rows}
                    for an in all_alias_norms - taken:
                        await tx.execute(
                            "INSERT OR IGNORE INTO kb_alias (alias_norm, entity_id) "
                            "VALUES (?, ?)",
                            (an, eid),
                        )
                self._invalidate_caches()
                return eid, True

            src_json = json.dumps(src_list, ensure_ascii=False) if src_list else None
            res = await tx.execute(
                """
                INSERT INTO kb_entity (
                    scope, name, card, basis, sources_json,
                    embedding, embedding_model, verified_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (sc, nm, cd, basis, src_json, emb_blob, emb_model, ver_ts, ts),
            )
            eid = int(res.lastrowid)
            for an in all_alias_norms:
                await tx.execute(
                    "INSERT OR IGNORE INTO kb_alias (alias_norm, entity_id) "
                    "VALUES (?, ?)",
                    (an, eid),
                )
            self._invalidate_caches()
            return eid, False

    async def update_entity(
        self,
        entity_id: int,
        *,
        name: str | None = None,
        card: str | None = None,
        aliases: Sequence[str] | None = None,
        scope: str | None = None,
        now: int | None = None,
    ) -> KBEntity | None:
        """Update an entity. Editing ``card`` promotes ``basis`` to ``'manual'``."""
        ts = self._now(now)
        need_reembed = False
        reembed_name = ""
        reembed_card = ""
        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                "SELECT id, scope, name, card, basis, sources_json, embedding, "
                "embedding_model, verified_at, updated_at FROM kb_entity WHERE id = ?",
                (int(entity_id),),
            )
            if row is None:
                return None
            old_name = str(row["name"])
            old_card = str(row["card"])
            new_scope = str(scope).strip() if scope is not None else str(row["scope"])
            new_name = str(name).strip() if name is not None else old_name
            if not new_scope or not new_name:
                raise ValueError("scope and name must be non-empty.")

            new_basis = str(row["basis"])
            new_verified_at = (
                int(row["verified_at"]) if row["verified_at"] is not None else None
            )
            if card is not None:
                new_card = _truncate_card(card, self._config.card_max_chars)
                if not new_card:
                    raise ValueError("card must be non-empty.")
                if new_card != old_card:
                    new_basis = "manual"
                    if new_verified_at is None:
                        new_verified_at = ts
            else:
                new_card = old_card

            if aliases is not None:
                new_norms = {norm(new_name)} | {norm(a) for a in aliases if norm(a)}
            else:
                existing_alias_rows = await tx.fetchall(
                    "SELECT alias_norm FROM kb_alias WHERE entity_id = ?",
                    (int(entity_id),),
                )
                new_norms = {str(r["alias_norm"]) for r in existing_alias_rows}
                if norm(new_name):
                    new_norms.add(norm(new_name))
            new_norms.discard("")
            if not new_norms:
                raise ValueError("Entity must have at least one normalized alias.")

            # Enforce same-scope uniqueness invariant (no duplicate cards).
            ph = ",".join("?" for _ in new_norms)
            conflict = await tx.fetchone(
                f"""
                SELECT e.id FROM kb_entity e
                JOIN kb_alias a ON a.entity_id = e.id
                WHERE e.scope = ? AND e.id != ? AND a.alias_norm IN ({ph})
                LIMIT 1
                """,
                (new_scope, int(entity_id), *new_norms),
            )
            if conflict is not None:
                raise ValueError(
                    "Same-scope conflict: another entity shares the same alias."
                )

            text_changed = (new_card != old_card) or (new_name != old_name)
            if text_changed:
                await tx.execute(
                    """
                    UPDATE kb_entity
                    SET scope = ?, name = ?, card = ?, basis = ?,
                        embedding = NULL, embedding_model = NULL,
                        verified_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_scope,
                        new_name,
                        new_card,
                        new_basis,
                        new_verified_at,
                        ts,
                        int(entity_id),
                    ),
                )
                if new_verified_at is not None:
                    need_reembed = True
                    reembed_name = new_name
                    reembed_card = new_card
            else:
                await tx.execute(
                    """
                    UPDATE kb_entity
                    SET scope = ?, name = ?, card = ?, basis = ?,
                        verified_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_scope,
                        new_name,
                        new_card,
                        new_basis,
                        new_verified_at,
                        ts,
                        int(entity_id),
                    ),
                )

            if aliases is not None:
                await tx.execute(
                    "DELETE FROM kb_alias WHERE entity_id = ?",
                    (int(entity_id),),
                )
            for an in new_norms:
                await tx.execute(
                    "INSERT OR IGNORE INTO kb_alias (alias_norm, entity_id) "
                    "VALUES (?, ?)",
                    (an, int(entity_id)),
                )
        self._invalidate_caches()
        if need_reembed:
            with ExitStack() as scope_stack:
                if not get_current_trace_id():
                    scope_stack.enter_context(
                        model_call_scope(
                            trace_id=f"kb:{uuid4().hex[:8]}",
                            session_key=f"kb:entity:{int(entity_id)}",
                        )
                    )
                await self._refresh_entity_embedding_cas(
                    int(entity_id), reembed_name, reembed_card, ts
                )
        return await self.get_entity(int(entity_id))

    async def verify_entity(
        self, entity_id: int, *, now: int | None = None
    ) -> KBEntity | None:
        ts = self._now(now)
        res = await self._db.execute(
            "UPDATE kb_entity SET verified_at = COALESCE(verified_at, ?), "
            "updated_at = ? WHERE id = ?",
            (ts, ts, int(entity_id)),
        )
        if res.rowcount <= 0:
            return None
        self._invalidate_caches()
        ent = await self.get_entity(int(entity_id))
        if ent is not None and ent.is_verified:
            target_tag = self._resolve_target_model_tag()
            if ent.embedding is None or (
                target_tag is not None and ent.embedding_model != target_tag
            ):
                with ExitStack() as scope_stack:
                    if not get_current_trace_id():
                        scope_stack.enter_context(
                            model_call_scope(
                                trace_id=f"kb:{uuid4().hex[:8]}",
                                session_key=f"kb:entity:{int(entity_id)}",
                            )
                        )
                    await self._refresh_entity_embedding_cas(
                        ent.id, ent.name, ent.card, ts
                    )
                ent = await self.get_entity(int(entity_id))
        return ent

    async def delete_entity(
        self,
        entity_id: int,
        *,
        write_veto: bool = True,
        now: int | None = None,
    ) -> bool:
        """Delete an entity and write ``veto`` rows (``group_id='*'`` for global)."""
        ts = self._now(now)
        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                "SELECT id, scope, name FROM kb_entity WHERE id = ?",
                (int(entity_id),),
            )
            if row is None:
                return False
            scope = str(row["scope"])
            name = str(row["name"])
            alias_rows = await tx.fetchall(
                "SELECT alias_norm FROM kb_alias WHERE entity_id = ?",
                (int(entity_id),),
            )
            terms = {norm(name)} | {str(r["alias_norm"]) for r in alias_rows}
            terms.discard("")
            await tx.execute("DELETE FROM kb_entity WHERE id = ?", (int(entity_id),))
            if write_veto:
                veto_gid = "*" if scope == "global" else scope
                for tn in terms:
                    await tx.execute(
                        """
                        INSERT OR IGNORE INTO kb_evidence (
                            group_id, term_norm, kind, user_id,
                            day, msg_id, ref, created_at
                        ) VALUES (?, ?, 'veto', '', 0, NULL, '', ?)
                        """,
                        (veto_gid, tn, ts),
                    )
        self._invalidate_caches()
        return True

    async def list_entities(
        self,
        *,
        scope: str = "",
        basis: str = "",
        verified: bool | None = None,
        q: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[KBEntity], int]:
        where: list[str] = []
        params: list[Any] = []
        sc = str(scope or "").strip()
        if sc:
            where.append("e.scope = ?")
            params.append(sc)
        bs = str(basis or "").strip()
        if bs:
            where.append("e.basis = ?")
            params.append(bs)
        if verified is True:
            where.append("e.verified_at IS NOT NULL")
        elif verified is False:
            where.append("e.verified_at IS NULL")
        q_raw = str(q or "").strip()
        if q_raw:
            like = f"%{q_raw.lower()}%"
            qn = norm(q_raw)
            if qn:
                where.append(
                    "(LOWER(e.name) LIKE ? OR LOWER(e.card) LIKE ? "
                    "OR EXISTS (SELECT 1 FROM kb_alias a WHERE a.entity_id = e.id "
                    "AND a.alias_norm LIKE ?))"
                )
                params.extend([like, like, f"%{qn}%"])
            else:
                where.append("(LOWER(e.name) LIKE ? OR LOWER(e.card) LIKE ?)")
                params.extend([like, like])

        where_sql = (" WHERE " + " AND ".join(where)) if where else ""
        cnt_row = await self._db.fetchone(
            f"SELECT COUNT(*) AS cnt FROM kb_entity e{where_sql}",
            tuple(params),
        )
        total = int(cnt_row["cnt"]) if cnt_row is not None else 0

        lim = max(1, min(500, int(limit)))
        off = max(0, int(offset))
        rows = await self._db.fetchall(
            f"""
            SELECT e.id, e.scope, e.name, e.card, e.basis, e.sources_json,
                   e.embedding, e.embedding_model, e.verified_at, e.updated_at
            FROM kb_entity e{where_sql}
            ORDER BY e.updated_at DESC, e.id DESC
            LIMIT ? OFFSET ?
            """,
            (*params, lim, off),
        )
        ids = [int(r["id"]) for r in rows]
        amap = await self._fetch_aliases_map(ids)
        return [_row_to_entity(r, amap.get(int(r["id"]), ())) for r in rows], total

    async def list_scopes(self) -> list[str]:
        rows = await self._db.fetchall(
            "SELECT DISTINCT scope FROM kb_entity "
            "ORDER BY (scope != 'global'), scope ASC"
        )
        return [str(r["scope"]) for r in rows]

    # ------------------------------------------------------------------
    # Channel A: Group Term Ingestion
    # ------------------------------------------------------------------

    async def record_learner_signal(
        self,
        group_id: str,
        term: str,
        user_id: str,
        *,
        msg_id: int | None = None,
        now: int | None = None,
    ) -> bool:
        """Record that ``user_id`` asked about or professed ignorance of ``term``."""
        return await self.record_evidence(
            group_id,
            term,
            "asked",
            user_id=user_id,
            msg_id=msg_id,
            ref=LEARNER_EVIDENCE_REF,
            now=now,
        )

    async def has_recent_bot_ask(
        self,
        group_id: str,
        term: str,
        *,
        days: int = 7,
        now: int | None = None,
    ) -> bool:
        """Return whether the bot itself already asked about ``term`` recently.

        Strictly checks ``ref = 'bot_ask'`` so learner signals (``ref = 'learner'``)
        are never mistaken for bot-initiated asks (PR3).
        """
        tn = norm(term)
        if not group_id or not tn:
            return False
        ts = self._now(now)
        cutoff = ts - max(1, int(days)) * _SECONDS_PER_DAY
        row = await self._db.fetchone(
            """
            SELECT 1 FROM kb_evidence
            WHERE group_id = ? AND term_norm = ? AND kind = 'asked'
              AND ref = ? AND created_at >= ?
            LIMIT 1
            """,
            (group_id, tn, BOT_ASK_EVIDENCE_REF, cutoff),
        )
        return row is not None

    async def _get_recent_learners(
        self, group_id: str, term: str, *, now: int
    ) -> set[str]:
        tn = norm(term)
        if not group_id or not tn:
            return set()
        cutoff = now - self._config.learner_window_days * _SECONDS_PER_DAY
        rows = await self._db.fetchall(
            """
            SELECT DISTINCT user_id FROM kb_evidence
            WHERE group_id = ? AND term_norm = ? AND kind = 'asked'
              AND ref = ? AND user_id != '' AND created_at >= ?
            """,
            (group_id, tn, LEARNER_EVIDENCE_REF, cutoff),
        )
        learners = {
            str(r["user_id"]).strip() for r in rows if str(r["user_id"]).strip()
        }

        # Also scan recent group messages directly so learner signals are caught
        # even if the earlier episode LLM did not emit an op for this term.
        try:
            msg_rows = await self._db.fetchall(
                """
                SELECT user_id, content FROM messages
                WHERE group_id = ? AND role != 'assistant' AND user_id != ''
                  AND recalled = 0
                  AND created_at >= ? AND created_at <= ?
                ORDER BY id DESC
                LIMIT 5000
                """,
                (group_id, cutoff, int(now)),
            )
        except aiosqlite.OperationalError:
            msg_rows = []
        for mr in msg_rows:
            uid = str(mr["user_id"]).strip()
            if (
                uid
                and uid not in learners
                and is_learner_text(str(mr["content"]), term)
            ):
                learners.add(uid)
        return learners

    async def find_verified_global_by_terms(
        self, terms: Collection[str]
    ) -> KBEntity | None:
        """Return the first verified ``global`` entity matching any normalized term."""
        norms = {norm(t) for t in terms if norm(t)}
        if not norms:
            return None
        ph = ",".join("?" for _ in norms)
        row = await self._db.fetchone(
            f"""
            SELECT e.id, e.scope, e.name, e.card, e.basis, e.sources_json,
                   e.embedding, e.embedding_model, e.verified_at, e.updated_at
            FROM kb_entity e
            JOIN kb_alias a ON a.entity_id = e.id
            WHERE e.scope = 'global' AND e.verified_at IS NOT NULL
              AND a.alias_norm IN ({ph})
            ORDER BY e.id ASC
            LIMIT 1
            """,
            tuple(norms),
        )
        if row is None:
            return None
        eid = int(row["id"])
        amap = await self._fetch_aliases_map([eid])
        return _row_to_entity(row, amap.get(eid, ()))

    async def is_global_shadowed(self, group_id: str, global_entity_id: int) -> bool:
        """Return whether ``global_entity_id`` is shadowed in ``group_id``."""
        row = await self._db.fetchone(
            """
            SELECT 1 FROM kb_evidence
            WHERE group_id = ? AND kind = 'shadow' AND ref = ?
              AND day = 0 AND user_id = ''
            LIMIT 1
            """,
            (group_id, str(int(global_entity_id))),
        )
        return row is not None

    async def ingest_group_candidate(
        self,
        *,
        group_id: str,
        term: str,
        meaning: str,
        kind: KBGroupCandidateKind = "group_term",
        track: Literal["anchor", "usage"] = "usage",
        source_messages: Sequence[KBSourceMessage] = (),
        quotes: Sequence[Mapping[str, Any]] = (),
        anchor_msg: KBSourceMessage | None = None,
        aliases: Sequence[str] = (),
        same_referent_fn: (
            Callable[[str, str, KBEntity], Awaitable[str]] | None
        ) = None,
        now: int | None = None,
    ) -> KBIngestResult:
        """Ingest a Channel A candidate through all anti-poisoning gates.

        - ``group_term`` is always scoped to ``group_id`` (never ``'global'``).
        - ``role == 'assistant'`` messages are strictly ignored.
        - ``public_ref`` never goes through group consensus; it only records
          ``kind='search'`` (``ref='public_ref'``) evidence for the web channel.
        """
        gid = str(group_id or "").strip()
        t = str(term or "").strip()
        tn = norm(t)
        ts = self._now(now)
        if not gid or not t or not tn:
            return KBIngestResult("rejected", "empty_group_or_term")

        # Reject single-character terms and high-frequency stopwords.
        if not is_valid_kb_term_norm(tn):
            return KBIngestResult("rejected", "invalid_or_common_term")

        if await self.is_vetoed(gid, tn):
            return KBIngestResult("rejected", "vetoed")

        # Filter Channel A aliases: reject single-char, stopwords, and vetoed aliases.
        clean_aliases: list[str] = []
        seen_alias_norms: set[str] = {tn}
        for raw_a in aliases:
            a_str = str(raw_a or "").strip()
            an = norm(a_str)
            if not an or an in seen_alias_norms:
                continue
            if not is_valid_kb_term_norm(an):
                continue
            if await self.is_vetoed(gid, an):
                continue
            clean_aliases.append(a_str)
            seen_alias_norms.add(an)

        # Filter out assistant messages up front.
        human_msgs = [
            m for m in source_messages if str(m.role).strip().lower() != "assistant"
        ]

        # Record learner signals observed in human_msgs.
        for msg in human_msgs:
            uid = str(msg.user_id).strip()
            if uid and is_learner_text(msg.content, t):
                await self.record_learner_signal(
                    gid, t, uid, msg_id=msg.msg_id, now=int(msg.created_at)
                )

        if kind == "public_ref":
            written = 0
            for msg in human_msgs:
                uid = str(msg.user_id).strip()
                if uid and tn in norm(msg.content):
                    ok = await self.record_evidence(
                        gid,
                        t,
                        "search",
                        user_id=uid,
                        day=kb_day(msg.created_at),
                        msg_id=msg.msg_id,
                        ref="public_ref",
                        now=int(msg.created_at),
                    )
                    if ok:
                        written += 1
            return KBIngestResult(
                "evidence_only", "public_ref_routed_to_web", evidence_written=written
            )

        # Numeric / date / version gate on meaning body only.
        num_ok, num_reason = check_numeric_gate(t, meaning)
        if not num_ok:
            return KBIngestResult("rejected", num_reason)

        if track == "anchor":
            if anchor_msg is None:
                return KBIngestResult("rejected", "missing_anchor_message")
            if str(anchor_msg.role).strip().lower() == "assistant":
                return KBIngestResult("rejected", "anchor_from_assistant")
            if is_question_text(anchor_msg.content):
                return KBIngestResult("rejected", "anchor_is_question")
            if is_learner_text(anchor_msg.content, t):
                return KBIngestResult("rejected", "anchor_from_learner")
            if is_hedge_or_uncertain(anchor_msg.content):
                return KBIngestResult("rejected", "anchor_source_hedged")
            if is_hedge_or_uncertain(meaning):
                return KBIngestResult("rejected", "anchor_meaning_hedged")
            anchor_norm = norm(anchor_msg.content)
            if not any(an in anchor_norm for an in seen_alias_norms):
                return KBIngestResult("rejected", "anchor_missing_term")
            if not has_definition_pattern(anchor_msg.content):
                return KBIngestResult("rejected", "anchor_missing_definition_pattern")
            # Check for rebuttal in window after anchor_msg.
            anchor_key = (int(anchor_msg.created_at), int(anchor_msg.msg_id or 0))
            for msg in human_msgs:
                msg_key = (int(msg.created_at), int(msg.msg_id or 0))
                if msg_key <= anchor_key:
                    continue
                if str(msg.user_id).strip() == str(anchor_msg.user_id).strip():
                    continue
                if is_rebuttal_text(msg.content):
                    return KBIngestResult("rejected", "anchor_rebutted")

            await self.record_evidence(
                gid,
                t,
                "anchor",
                user_id=str(anchor_msg.user_id).strip(),
                day=kb_day(anchor_msg.created_at),
                msg_id=anchor_msg.msg_id,
                ref="anchor",
                now=int(anchor_msg.created_at),
            )
            eid, merged = await self.upsert_entity(
                scope=gid,
                name=t,
                card=meaning,
                basis="anchor",
                aliases=clean_aliases,
                verified=True,
                compute_embedding=True,
                now=ts,
            )
            return KBIngestResult(
                "merged" if merged else "verified",
                "anchor_promoted",
                entity_id=eid,
                basis="anchor",
                evidence_written=1,
            )

        # Track: usage
        learners = await self._get_recent_learners(gid, t, now=ts)
        for msg in human_msgs:
            uid = str(msg.user_id).strip()
            if uid and is_learner_text(msg.content, t):
                learners.add(uid)

        q_ok, q_reason, accepted_quotes = validate_usage_quotes(
            quotes,
            human_msgs,
            term=t,
            aliases=clean_aliases,
            learner_user_ids=learners,
        )
        if not q_ok:
            return KBIngestResult("rejected", q_reason)

        written = 0
        for aq in accepted_quotes:
            ok = await self.record_evidence(
                gid,
                t,
                "use",
                user_id=aq["user_id"],
                day=aq["day"],
                msg_id=aq["msg_id"],
                ref="usage",
                now=aq["created_at"],
            )
            if ok:
                written += 1

        # Count distinct non-learner users & kb_day from extraction use evidence.
        # Layer-1 keepalive hits (ref='hit') MUST NOT count toward promotion.
        ev_rows = await self._db.fetchall(
            """
            SELECT user_id, day FROM kb_evidence
            WHERE group_id = ? AND term_norm = ? AND kind = 'use'
              AND user_id != '' AND ref != ?
            """,
            (gid, tn, HIT_EVIDENCE_REF),
        )
        valid_users = {
            str(r["user_id"]) for r in ev_rows if str(r["user_id"]) not in learners
        }
        valid_days = {
            int(r["day"]) for r in ev_rows if str(r["user_id"]) not in learners
        }

        # Homonym shadowing check: if this group usage term collides with a verified
        # global card and LLM determines same_referent == 'no', shadow the global card.
        checker = same_referent_fn or self._same_referent_checker
        if checker is not None:
            global_ent = await self.find_verified_global_by_terms([t, *clean_aliases])
            if global_ent is not None and not await self.is_global_shadowed(
                gid, global_ent.id
            ):
                try:
                    verdict = str(await checker(t, meaning, global_ent)).strip().lower()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "KB same_referent check failed "
                        "(group=%s, term=%r, global_id=%d).",
                        gid,
                        t,
                        global_ent.id,
                        exc_info=True,
                    )
                    verdict = "unclear"
                if verdict == "no":
                    await self.add_shadow(gid, t, global_ent.id, now=ts)

        if (
            len(valid_users) >= self._config.usage_min_users
            and len(valid_days) >= self._config.usage_min_days
        ):
            eid, merged = await self.upsert_entity(
                scope=gid,
                name=t,
                card=meaning,
                basis="usage",
                aliases=clean_aliases,
                verified=True,
                compute_embedding=True,
                now=ts,
            )
            return KBIngestResult(
                "merged" if merged else "verified",
                "usage_promoted",
                entity_id=eid,
                basis="usage",
                evidence_written=written,
            )

        # Keep as unverified candidate (never injected, never compiled).
        eid, _ = await self.upsert_entity(
            scope=gid,
            name=t,
            card=meaning,
            basis="usage",
            aliases=clean_aliases,
            verified=False,
            now=ts,
        )
        return KBIngestResult(
            "candidate",
            "usage_insufficient_evidence",
            entity_id=eid,
            basis="usage",
            evidence_written=written,
        )

    async def fallback_public_ref_to_usage(
        self,
        *,
        group_id: str,
        term: str,
        meaning: str,
        source_messages: Sequence[KBSourceMessage],
        quotes: Sequence[Mapping[str, Any]],
        aliases: Sequence[str] = (),
        now: int | None = None,
    ) -> KBIngestResult:
        """Fallback a ``public_ref`` to ``group/usage`` on web miss or mismatch."""
        return await self.ingest_group_candidate(
            group_id=group_id,
            term=term,
            meaning=meaning,
            kind="group_term",
            track="usage",
            source_messages=source_messages,
            quotes=quotes,
            aliases=aliases,
            now=now,
        )

    # ------------------------------------------------------------------
    # Channel B: Web Facts / Public Memes
    # ------------------------------------------------------------------

    async def record_search_evidence(
        self,
        *,
        group_id: str,
        subject: str,
        user_id: str = "",
        msg_id: int | None = None,
        provider: str = "web_search",
        now: int | None = None,
    ) -> bool:
        """Write ``kind='search'`` evidence keyed by ``norm(subject)``."""
        return await self.record_evidence(
            group_id,
            subject,
            "search",
            user_id=user_id,
            msg_id=msg_id,
            ref=provider or "web_search",
            now=now,
        )

    async def check_web_promotion_eligible(
        self, group_id: str, term: str
    ) -> tuple[bool, int, int]:
        """Return ``(eligible, distinct_days, distinct_users)`` for web promotion.

        Requires ``>= web_min_days`` (2) distinct ``kb_day`` AND
        ``>= web_min_users`` (2) distinct non-empty ``user_id`` (no hits>=3 shortcut).
        """
        tn = norm(term)
        if not group_id or not tn:
            return False, 0, 0
        row = await self._db.fetchone(
            """
            SELECT COUNT(DISTINCT day) AS d_cnt, COUNT(DISTINCT user_id) AS u_cnt
            FROM kb_evidence
            WHERE group_id = ? AND term_norm = ? AND kind = 'search' AND user_id != ''
            """,
            (group_id, tn),
        )
        d_cnt = int(row["d_cnt"]) if row is not None else 0
        u_cnt = int(row["u_cnt"]) if row is not None else 0
        eligible = (
            d_cnt >= self._config.web_min_days and u_cnt >= self._config.web_min_users
        )
        return eligible, d_cnt, u_cnt

    async def _count_distinct_search_groups(self, term_norm: str) -> int:
        row = await self._db.fetchone(
            """
            SELECT COUNT(DISTINCT group_id) AS g_cnt
            FROM kb_evidence
            WHERE term_norm = ? AND kind = 'search' AND group_id != '*'
            """,
            (term_norm,),
        )
        return int(row["g_cnt"]) if row is not None else 0

    async def ingest_web_entity(
        self,
        *,
        trigger_group_id: str,
        query: str,
        canonical_name: str,
        card: str,
        sources: Sequence[WebSource],
        same_referent: Literal["yes", "no", "unclear"],
        candidate_aliases: Sequence[str] = (),
        common_words: Collection[str] = (),
        embedding: Sequence[float] | None = None,
        same_referent_merge_fn: (Callable[[KBEntity], Awaitable[bool]] | None) = None,
        check_eligibility: bool = False,
        now: int | None = None,
    ) -> KBIngestResult:
        """Ingest a Channel B web entity after the 3 quality gates & entity resolution.

        - Gate 1: ``same_referent == 'yes'`` (mandatory even for whitelist).
        - Gate 2: whitelist domain (1 suffices) OR >=2 distinct registered domains
          with snippet char 3-gram Jaccard < 0.6 (excluding blacklist).
        - Gate 3: alias filter (query / canonical / >=2 sources; no 1-char / common).
        - Default scope is ``trigger_group_id``; promoted to ``'global'`` only if
          whitelist hit OR >=2 distinct groups triggered search.
        - Pre-write entity resolution: exact alias -> vector + same_referent merge.
        """
        gid = str(trigger_group_id or "").strip()
        q = str(query or "").strip()
        cname = str(canonical_name or "").strip()
        tn = norm(q) or norm(cname)
        ts = self._now(now)
        if not gid or not cname or not card.strip() or not tn:
            return KBIngestResult("rejected", "empty_required_field")

        if check_eligibility:
            elig, _, _ = await self.check_web_promotion_eligible(gid, tn)
            if not elig:
                return KBIngestResult("rejected", "web_ineligible")

        # Gate 1: same_referent == 'yes' (mandatory even for whitelist)
        if same_referent != "yes":
            return KBIngestResult("rejected", f"same_referent_{same_referent}")

        # Gate 2: source domain & Jaccard gate
        src_ok, is_auth, src_reason, accepted_sources = check_web_sources_gate(
            sources,
            whitelist=self._config.web_whitelist_domains,
            blacklist=self._config.web_blacklist_domains,
            jaccard_threshold=self._config.web_jaccard_threshold,
        )
        if not src_ok:
            return KBIngestResult("rejected", src_reason)

        # Gate 3: alias filtering
        source_texts = [f"{s.title} {s.snippet}" for s in accepted_sources]
        raw_aliases = list(dict.fromkeys([q, cname, *candidate_aliases]))
        aliases = filter_web_aliases(
            raw_aliases,
            query=q,
            canonical_name=cname,
            source_texts=source_texts,
            common_words=common_words,
        )
        if not aliases:
            return KBIngestResult("rejected", "no_valid_aliases")

        # Scope determination
        group_cnt = await self._count_distinct_search_groups(tn)
        target_scope = "global" if (is_auth or group_cnt >= 2) else gid

        # Check veto across query, canonical_name, and all filtered aliases.
        veto_scope = "*" if target_scope == "global" else gid
        terms_to_check = {norm(q), norm(cname)} | {norm(a) for a in aliases if norm(a)}
        terms_to_check.discard("")
        for check_tn in terms_to_check:
            if await self.is_vetoed(veto_scope, check_tn):
                return KBIngestResult("rejected", "vetoed")

        source_domains = list(
            dict.fromkeys(
                extract_registered_domain(s.url)
                for s in accepted_sources
                if extract_registered_domain(s.url)
            )
        )

        # Prepare embedding blob (outside SQLite tx)
        emb_blob: bytes | None = None
        emb_model: str | None = None
        if embedding is not None:
            emb_blob, _ = pack_normalized_vector(embedding)
            emb_model = self._resolve_target_model_tag()
        else:
            emb_blob, emb_model = await self._compute_doc_embedding(cname, card)

        # Pre-write entity resolution step 1: exact alias match in target_scope only
        # (never let non-authoritative single-group web overwrite global).
        search_norms = {norm(cname)} | {norm(a) for a in aliases if norm(a)}
        search_norms.discard("")
        if search_norms:
            placeholders = ",".join("?" for _ in search_norms)
            match_row = await self._db.fetchone(
                f"""
                SELECT e.id, e.scope FROM kb_entity e
                JOIN kb_alias a ON a.entity_id = e.id
                WHERE e.scope = ? AND a.alias_norm IN ({placeholders})
                ORDER BY (e.verified_at IS NOT NULL) DESC, e.id ASC
                LIMIT 1
                """,
                (target_scope, *search_norms),
            )
            if match_row is not None:
                eid, _ = await self.upsert_entity(
                    scope=str(match_row["scope"]),
                    name=cname,
                    card=card,
                    basis="web",
                    aliases=aliases,
                    sources=source_domains,
                    verified=True,
                    embedding=emb_blob,
                    embedding_model=emb_model,
                    now=ts,
                )
                return KBIngestResult(
                    "merged", "exact_alias_merge", entity_id=eid, basis="web"
                )

        # Pre-write entity resolution step 2: scoped vector + same_referent merge.
        if emb_blob is not None and same_referent_merge_fn is not None:
            scope_rows = await self._db.fetchall(
                "SELECT id FROM kb_entity "
                "WHERE scope = ? AND verified_at IS NOT NULL AND embedding IS NOT NULL",
                (target_scope,),
            )
            allowed_merge_ids = {int(r["id"]) for r in scope_rows}
            if target_scope == "global":
                # Also allow merging into non-shadowed/non-vetoed global only.
                _, shadowed_ids = await self._get_shadowing_state(gid)
                allowed_merge_ids -= shadowed_ids
            if allowed_merge_ids:
                hits = await self._vector_index.search(
                    emb_blob,
                    top_k=1,
                    min_score=self._config.merge_vector_threshold,
                    allowed_ids=allowed_merge_ids,
                    model_tag=self._resolve_target_model_tag(),
                )
                if hits:
                    cand_id, _score = hits[0]
                    cand_ent = await self.get_entity(cand_id)
                    if cand_ent is not None and await same_referent_merge_fn(cand_ent):
                        eid, _ = await self.upsert_entity(
                            scope=cand_ent.scope,
                            name=cand_ent.name,
                            card=card,
                            basis="web",
                            aliases=[*cand_ent.aliases, *aliases],
                            sources=source_domains,
                            verified=True,
                            embedding=emb_blob,
                            embedding_model=emb_model,
                            now=ts,
                        )
                        return KBIngestResult(
                            "merged",
                            "vector_same_referent_merge",
                            entity_id=eid,
                            basis="web",
                        )

        eid, merged = await self.upsert_entity(
            scope=target_scope,
            name=cname,
            card=card,
            basis="web",
            aliases=aliases,
            sources=source_domains,
            verified=True,
            embedding=emb_blob,
            embedding_model=emb_model,
            now=ts,
        )
        return KBIngestResult(
            "merged" if merged else "verified",
            f"web_created_{target_scope}",
            entity_id=eid,
            basis="web",
        )

    async def refresh_web_entity(
        self,
        entity_id: int,
        *,
        new_card: str,
        sources: Sequence[WebSource],
        same_referent: Literal["yes", "no", "unclear"],
        now: int | None = None,
    ) -> tuple[bool, str]:
        """Refresh a ``web`` entity; keep old card if new result fails gates."""
        ent = await self.get_entity(entity_id)
        if ent is None:
            return False, "not_found"
        if ent.basis == "manual":
            return False, "manual_protected"
        if same_referent != "yes":
            return False, f"same_referent_{same_referent}_kept_old"
        ok, _is_auth, reason, accepted = check_web_sources_gate(
            sources,
            whitelist=self._config.web_whitelist_domains,
            blacklist=self._config.web_blacklist_domains,
            jaccard_threshold=self._config.web_jaccard_threshold,
        )
        if not ok:
            return False, f"{reason}_kept_old"
        domains = list(
            dict.fromkeys(
                extract_registered_domain(s.url)
                for s in accepted
                if extract_registered_domain(s.url)
            )
        )
        trunc_card = _truncate_card(new_card, self._config.card_max_chars)
        ts = self._now(now)
        card_changed = trunc_card != ent.card
        emb_blob, emb_model = (
            await self._compute_doc_embedding(ent.name, trunc_card)
            if card_changed
            else (ent.embedding, ent.embedding_model)
        )
        await self._db.execute(
            """
            UPDATE kb_entity
            SET card = ?, sources_json = ?, embedding = ?, embedding_model = ?,
                verified_at = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                trunc_card,
                json.dumps(domains, ensure_ascii=False),
                emb_blob,
                emb_model if emb_blob is not None else None,
                ts,
                ts,
                int(entity_id),
            ),
        )
        self._invalidate_caches()
        return True, "refreshed"

    # ------------------------------------------------------------------
    # Shadowing, Scoped Evidence Union & Lifecycle GC
    # ------------------------------------------------------------------

    async def get_entity_evidence_stats(
        self,
        entity_id: int,
        *,
        since_ts: int | None = None,
        include_hits: bool = False,
    ) -> KBEvidenceStats | None:
        """Compute scoped evidence union across all aliases of ``entity_id``.

        For ``global`` entities, excludes any group that recorded ``shadow``
        (``ref = str(entity_id)``) or ``veto`` on any alias of the entity.
        """
        ent = await self.get_entity(entity_id)
        if ent is None:
            return None
        terms = {norm(ent.name)} | set(ent.aliases)
        terms.discard("")
        if not terms:
            return KBEvidenceStats(ent.id, ent.scope, 0, 0, 0, 0, 0)

        t_ph = ",".join("?" for _ in terms)
        if ent.scope != "global":
            where = [
                "group_id = ?",
                f"term_norm IN ({t_ph})",
                "kind IN ('use','anchor','search','asked')",
            ]
            params: list[Any] = [ent.scope, *terms]
        else:
            # Exclude groups that shadowed or vetoed this global entity.
            excluded_rows = await self._db.fetchall(
                f"""
                SELECT DISTINCT group_id FROM kb_evidence
                WHERE group_id != '*'
                  AND (
                    (kind = 'shadow' AND ref = ?)
                    OR (kind = 'veto' AND term_norm IN ({t_ph}))
                  )
                """,
                (str(ent.id), *terms),
            )
            excluded = [str(r["group_id"]) for r in excluded_rows]
            where = [
                "group_id != '*'",
                f"term_norm IN ({t_ph})",
                "kind IN ('use','anchor','search','asked')",
            ]
            params = [*terms]
            if excluded:
                ex_ph = ",".join("?" for _ in excluded)
                where.append(f"group_id NOT IN ({ex_ph})")
                params.extend(excluded)

        if not include_hits:
            where.append("ref != ?")
            params.append(HIT_EVIDENCE_REF)
        if since_ts is not None:
            where.append("created_at >= ?")
            params.append(int(since_ts))

        row = await self._db.fetchone(
            f"""
            SELECT
                COUNT(DISTINCT day) AS d_cnt,
                COUNT(DISTINCT CASE WHEN user_id != '' THEN user_id END) AS u_cnt,
                COUNT(DISTINCT group_id) AS g_cnt,
                COALESCE(MAX(created_at), 0) AS max_ts,
                COUNT(*) AS total
            FROM kb_evidence
            WHERE {" AND ".join(where)}
            """,
            tuple(params),
        )
        if row is None:
            return KBEvidenceStats(ent.id, ent.scope, 0, 0, 0, 0, 0)
        return KBEvidenceStats(
            entity_id=ent.id,
            scope=ent.scope,
            distinct_days=int(row["d_cnt"]),
            distinct_users=int(row["u_cnt"]),
            distinct_groups=int(row["g_cnt"]),
            latest_created_at=int(row["max_ts"]),
            total_rows=int(row["total"]),
        )

    async def list_web_refresh_candidates(
        self, *, now: int | None = None
    ) -> list[KBEntity]:
        """Return ``web`` cards aged >= 30d with scoped activity in the last 14d."""
        ts = self._now(now)
        stale_cutoff = ts - self._config.web_refresh_days * _SECONDS_PER_DAY
        active_cutoff = ts - self._config.web_active_window_days * _SECONDS_PER_DAY
        rows = await self._db.fetchall(
            """
            SELECT id, scope, name, card, basis, sources_json, embedding,
                   embedding_model, verified_at, updated_at
            FROM kb_entity
            WHERE basis = 'web' AND verified_at IS NOT NULL AND verified_at <= ?
            ORDER BY verified_at ASC
            """,
            (stale_cutoff,),
        )
        due: list[KBEntity] = []
        for r in rows:
            eid = int(r["id"])
            stats = await self.get_entity_evidence_stats(
                eid, since_ts=active_cutoff, include_hits=True
            )
            if stats is not None and stats.total_rows > 0:
                amap = await self._fetch_aliases_map([eid])
                due.append(_row_to_entity(r, amap.get(eid, ())))
        return due

    async def run_gc(self, *, now: int | None = None) -> KBGCReport:
        """Run lifecycle garbage collection.

        - ``basis='manual'`` is NEVER auto-deleted.
        - Unverified candidates with 14d zero new evidence -> deleted.
        - Verified normal cards with 45d zero new evidence -> deleted.
        - ``web`` cards >= 30d & active in 14d are counted in ``web_refresh_due``.
        - ``use/search/asked/anchor`` evidence older than 45d -> deleted.
        - ``veto`` and ``shadow`` are NEVER deleted.
        """
        ts = self._now(now)
        cand_cutoff = ts - self._config.gc_candidate_days * _SECONDS_PER_DAY
        ent_cutoff = ts - self._config.gc_entity_days * _SECONDS_PER_DAY
        ev_cutoff = ts - self._config.gc_evidence_days * _SECONDS_PER_DAY

        refresh_due = await self.list_web_refresh_candidates(now=ts)

        rows = await self._db.fetchall(
            "SELECT id, basis, verified_at, updated_at FROM kb_entity "
            "WHERE basis != 'manual'"
        )
        to_delete_cand: list[int] = []
        to_delete_ent: list[int] = []

        for r in rows:
            eid = int(r["id"])
            ver = r["verified_at"]
            upd = int(r["updated_at"])
            stats = await self.get_entity_evidence_stats(
                eid, include_hits=(ver is not None)
            )
            latest_ev = stats.latest_created_at if stats is not None else 0
            last_activity = max(upd, latest_ev)
            if ver is None:
                if last_activity < cand_cutoff:
                    to_delete_cand.append(eid)
            else:
                if last_activity < ent_cutoff:
                    to_delete_ent.append(eid)

        all_del = to_delete_cand + to_delete_ent
        if all_del:
            ph = ",".join("?" for _ in all_del)
            await self._db.execute(
                f"DELETE FROM kb_entity WHERE id IN ({ph})",
                tuple(all_del),
            )
            self._invalidate_caches()

        ev_res = await self._db.execute(
            """
            DELETE FROM kb_evidence
            WHERE kind IN ('use','search','asked','anchor') AND created_at < ?
            """,
            (ev_cutoff,),
        )
        return KBGCReport(
            candidates_deleted=len(to_delete_cand),
            entities_deleted=len(to_delete_ent),
            evidence_deleted=max(0, ev_res.rowcount),
            web_refresh_due=len(refresh_due),
        )

    # ------------------------------------------------------------------
    # Online 3-Layer Recall
    # ------------------------------------------------------------------

    async def _load_verified_vectors(self) -> list[tuple[int, bytes]]:
        target_tag = self._resolve_target_model_tag()
        if target_tag is not None:
            rows = await self._db.fetchall(
                "SELECT id, embedding FROM kb_entity "
                "WHERE verified_at IS NOT NULL AND embedding IS NOT NULL "
                "AND embedding_model = ?",
                (target_tag,),
            )
        else:
            rows = await self._db.fetchall(
                "SELECT id, embedding FROM kb_entity "
                "WHERE verified_at IS NOT NULL AND embedding IS NOT NULL"
            )
        return [(int(r["id"]), bytes(r["embedding"])) for r in rows]

    async def _ensure_matcher_fresh(self) -> None:
        if self._matcher_built_version == self._matcher_version:
            return
        rows = await self._db.fetchall(
            """
            SELECT id, scope, name, card, basis, sources_json, embedding,
                   embedding_model, verified_at, updated_at
            FROM kb_entity
            WHERE verified_at IS NOT NULL
            ORDER BY (scope != 'global') DESC, updated_at DESC, id ASC
            """
        )
        ids = [int(r["id"]) for r in rows]
        amap = await self._fetch_aliases_map(ids)
        compiled: list[_CompiledMatcherEntry] = []
        by_id: dict[int, KBEntity] = {}
        for r in rows:
            eid = int(r["id"])
            aliases = amap.get(eid, ())
            ent = _row_to_entity(r, aliases)
            by_id[eid] = ent
            a_norms = frozenset({norm(ent.name)} | set(aliases)) - {""}
            terms_to_compile = list(dict.fromkeys([ent.name, *aliases]))
            pats = tuple(
                compile_kb_term_pattern(t) for t in terms_to_compile if t.strip()
            )
            compiled.append(_CompiledMatcherEntry(ent, a_norms, pats))
        self._matcher_entries = tuple(compiled)
        self._entities_by_id = by_id
        self._matcher_built_version = self._matcher_version

    async def _get_shadowing_state(self, group_id: str) -> tuple[set[str], set[int]]:
        """Return ``(vetoed_term_norms, shadowed_global_ids)`` for ``group_id``."""
        rows = await self._db.fetchall(
            """
            SELECT kind, term_norm, ref FROM kb_evidence
            WHERE (kind = 'veto' AND group_id IN (?, '*'))
               OR (kind = 'shadow' AND group_id = ? AND day = 0 AND user_id = '')
            """,
            (group_id, group_id),
        )
        vetoed: set[str] = set()
        shadowed: set[int] = set()
        for r in rows:
            if str(r["kind"]) == "veto":
                vetoed.add(str(r["term_norm"]))
            else:
                try:
                    shadowed.add(int(str(r["ref"]).strip()))
                except ValueError:
                    pass
        return vetoed, shadowed

    def _is_entry_visible(
        self,
        entry: _CompiledMatcherEntry,
        *,
        group_id: str,
        vetoed_norms: set[str],
        shadowed_global_ids: set[int],
        local_verified_norms: set[str],
    ) -> bool:
        ent = entry.entity
        if ent.scope != group_id and ent.scope != "global":
            return False
        if entry.alias_norms & vetoed_norms:
            return False
        if ent.scope == "global":
            if ent.id in shadowed_global_ids:
                return False
            if entry.alias_norms & local_verified_norms:
                return False
        return True

    def _get_sticky_ids(self, topic_key: str, *, now: float | None = None) -> list[int]:
        if not topic_key or self._config.sticky_max_per_topic <= 0:
            return []
        entry = self._topic_sticky.get(topic_key)
        if entry is None:
            return []
        ids, updated_ts = entry
        cur = float(self._wall_clock_fn()) if now is None else float(now)
        if cur - updated_ts > _STICKY_TTL_SECONDS:
            del self._topic_sticky[topic_key]
            return []
        self._topic_sticky.move_to_end(topic_key)
        return list(ids)

    def _update_sticky_ids(
        self,
        topic_key: str,
        matched_ids: Sequence[int],
        *,
        now: float | None = None,
    ) -> None:
        cap = self._config.sticky_max_per_topic
        if not topic_key or cap <= 0 or not matched_ids:
            return
        cur = float(self._wall_clock_fn()) if now is None else float(now)
        existing_entry = self._topic_sticky.get(topic_key)
        if (
            existing_entry is not None
            and (cur - existing_entry[1]) <= _STICKY_TTL_SECONDS
        ):
            existing = existing_entry[0]
        else:
            existing = []
        combined: list[int] = []
        for eid in (*matched_ids, *existing):
            if eid not in combined:
                combined.append(eid)
            if len(combined) >= cap:
                break
        self._topic_sticky[topic_key] = (combined, cur)
        self._topic_sticky.move_to_end(topic_key)
        while len(self._topic_sticky) > _MAX_STICKY_TOPICS:
            self._topic_sticky.popitem(last=False)

    def update_topic_sticky(
        self,
        topic_key: str,
        entity_ids: Sequence[int],
        *,
        now: float | None = None,
    ) -> None:
        """Public wrapper to refresh Layer-2 sticky cache for a resolved topic."""
        self._update_sticky_ids(topic_key, entity_ids, now=now)

    async def record_layer1_hits(
        self,
        group_id: str,
        entities: Sequence[KBEntity],
        *,
        user_id: str = "",
        now: int | None = None,
    ) -> int:
        """Persist ``kind='use', ref='hit'`` keepalive rows for Layer-1 hits.

        ``INSERT OR IGNORE`` guarantees at most one row per (group, term, user, day).
        These rows extend GC ``last_activity`` and NEVER count toward promotion.
        """
        gid = str(group_id or "").strip()
        if not gid or not entities:
            return 0
        ts = self._now(now)
        uid = str(user_id or "").strip()
        written = 0
        for ent in entities:
            try:
                ok = await self.record_evidence(
                    gid,
                    ent.name,
                    "use",
                    user_id=uid,
                    ref=HIT_EVIDENCE_REF,
                    now=ts,
                )
                if ok:
                    written += 1
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug(
                    "Failed to record Layer-1 hit keepalive (group=%s, entity=%d).",
                    gid,
                    ent.id,
                    exc_info=True,
                )
        return written

    def _schedule_layer1_hits(
        self,
        group_id: str,
        entities: Sequence[KBEntity],
        *,
        user_id: str = "",
        now: int | None = None,
    ) -> None:
        """Schedule non-blocking Layer-1 hit keepalive recording."""
        if not entities or not group_id:
            return
        ents_tuple = tuple(entities)
        ts = self._now(now)
        if self._on_layer1_hit is not None:
            try:
                maybe = self._on_layer1_hit(group_id, ents_tuple, user_id, ts)
                if asyncio.iscoroutine(maybe):
                    task = asyncio.create_task(maybe, name="kb-l1-hit-cb")
                    self._hit_tasks.add(task)
                    task.add_done_callback(self._on_hit_task_done)
            except Exception:
                logger.debug("on_layer1_hit callback failed.", exc_info=True)
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(
            self.record_layer1_hits(group_id, ents_tuple, user_id=user_id, now=ts),
            name="kb-l1-hit-keepalive",
        )
        self._hit_tasks.add(task)
        task.add_done_callback(self._on_hit_task_done)

    def _on_hit_task_done(self, task: asyncio.Task[Any]) -> None:
        self._hit_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.debug("KB Layer-1 hit task failed: %s", exc)

    async def flush_hit_tasks(self) -> None:
        """Await all pending background Layer-1 hit keepalive tasks."""
        if not self._hit_tasks:
            return
        pending = list(self._hit_tasks)
        await asyncio.gather(*pending, return_exceptions=True)

    async def recall(
        self,
        group_id: str,
        text: str,
        *,
        topic_key: str = "",
        user_id: str = "",
        query_embedding: Sequence[float] | bytes | None = None,
        update_sticky: bool = True,
        wrap_speaker_tag: bool = True,
        record_hits: bool = True,
        now: int | None = None,
    ) -> KBRecallResult:
        """Run online 3-layer recall and format Director & Speaker payloads."""
        gid = str(group_id or "").strip()
        if not self._config.enabled or not gid:
            return KBRecallResult(entities=())

        await self._ensure_matcher_fresh()
        vetoed_norms, shadowed_global_ids = await self._get_shadowing_state(gid)

        # Collect verified local alias norms (unverified candidates NEVER mute global).
        local_verified_norms: set[str] = set()
        for entry in self._matcher_entries:
            if entry.entity.scope == gid and entry.entity.is_verified:
                local_verified_norms.update(entry.alias_norms)

        visible_entries = [
            e
            for e in self._matcher_entries
            if self._is_entry_visible(
                e,
                group_id=gid,
                vetoed_norms=vetoed_norms,
                shadowed_global_ids=shadowed_global_ids,
                local_verified_norms=local_verified_norms,
            )
        ]
        visible_by_id = {e.entity.id: e.entity for e in visible_entries}
        card_cap = min(HARD_MAX_INJECT_CARDS, self._config.max_inject_cards)

        selected: list[KBEntity] = []
        selected_ids: set[int] = set()
        l1_ids: list[int] = []
        l2_ids: list[int] = []
        l3_ids: list[int] = []

        l1_entities: list[KBEntity] = []
        # Layer 1: exact boundary matcher over verified visible entities.
        if text and text.strip():
            for entry in visible_entries:
                if entry.entity.id in selected_ids:
                    continue
                if any(p.search(text) is not None for p in entry.patterns):
                    selected.append(entry.entity)
                    selected_ids.add(entry.entity.id)
                    l1_ids.append(entry.entity.id)
                    l1_entities.append(entry.entity)
                    if len(selected) >= card_cap:
                        break

        if record_hits and l1_entities and str(user_id or "").strip():
            self._schedule_layer1_hits(gid, l1_entities, user_id=user_id, now=now)

        # Layer 2: topic sticky memory (zero DB changes, 30-min TTL).
        if topic_key and len(selected) < card_cap:
            for sid in self._get_sticky_ids(topic_key, now=now):
                if sid in selected_ids:
                    continue
                ent = visible_by_id.get(sid)
                if ent is not None:
                    selected.append(ent)
                    selected_ids.add(sid)
                    l2_ids.append(sid)
                    if len(selected) >= card_cap:
                        break

        # Layer 3: VectorIndex fallback (always scored when query_embedding is given).
        shadow_trace: list[dict[str, Any]] = []
        if query_embedding is not None and visible_by_id:
            allowed_ids = {eid for eid in visible_by_id if eid not in selected_ids}
            if allowed_ids:
                model_tag = self._resolve_target_model_tag()
                vec_hits = await self._vector_index.search(
                    query_embedding,
                    top_k=max(2, card_cap - len(selected) + 1),
                    min_score=self._config.vector_min_score,
                    allowed_ids=allowed_ids,
                    model_tag=model_tag,
                )
                projected_selected = len(selected)
                blocked_by_ambiguity = False
                for idx, (eid, score) in enumerate(vec_hits):
                    runner_up = vec_hits[idx + 1][1] if idx + 1 < len(vec_hits) else 0.0
                    margin = score - runner_up
                    is_ambiguous = (
                        idx + 1 < len(vec_hits)
                        and margin < self._config.vector_min_margin
                    )
                    if is_ambiguous:
                        blocked_by_ambiguity = True
                    would_inject = (
                        not blocked_by_ambiguity and projected_selected < card_cap
                    )
                    ent = visible_by_id.get(eid)
                    if ent is None:
                        continue
                    shadow_trace.append(
                        {
                            "entity_id": eid,
                            "name": ent.name,
                            "score": round(float(score), 4),
                            "margin": round(float(margin), 4),
                            "would_inject": bool(would_inject),
                            "shadow_only": bool(self._config.kb_vector_shadow_only),
                        }
                    )
                    if would_inject:
                        projected_selected += 1
                        if not self._config.kb_vector_shadow_only:
                            selected.append(ent)
                            selected_ids.add(eid)
                            l3_ids.append(eid)

        if shadow_trace:
            logger.debug(
                "KB Layer 3 vector trace (group=%s, shadow_only=%s): %s",
                gid,
                self._config.kb_vector_shadow_only,
                shadow_trace,
            )

        if update_sticky and topic_key and (l1_ids or l3_ids):
            self._update_sticky_ids(topic_key, [*l1_ids, *l3_ids], now=now)

        final_entities = tuple(selected[:card_cap])
        director_items = tuple(
            format_kb_for_director(
                final_entities,
                max_cards=card_cap,
                max_chars_per_card=self._config.director_max_chars_per_card,
            )
        )
        speaker_text = format_kb_for_speaker(
            final_entities,
            max_cards=card_cap,
            max_chars=self._config.max_inject_chars,
            wrap_tag=wrap_speaker_tag,
        )
        return KBRecallResult(
            entities=final_entities,
            layer_hits={"l1": l1_ids, "l2": l2_ids, "l3": l3_ids},
            vector_shadow_trace=tuple(shadow_trace),
            director_items=director_items,
            speaker_text=speaker_text,
        )


# ---------------------------------------------------------------------------
# Channel B: Nightly Web Distiller & Homonym Shadowing
# ---------------------------------------------------------------------------

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    """Best-effort parse of a JSON object from LLM text."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    m = _JSON_FENCE_RE.search(text)
    if m is not None:
        text = m.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except (ValueError, TypeError):
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            pass
    return None


FetchStatus = Literal["hit", "empty", "unavailable", "budget_exhausted", "error"]


def _parse_web_sources_with_status(raw: str) -> tuple[list[WebSource], FetchStatus]:
    """Parse search payload and distinguish valid empty results from errors."""
    if not isinstance(raw, str) or not raw.strip() or raw.startswith("Error:"):
        return [], "error"
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return [], "error"
    items: Any = parsed.get("results") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        return [], "error"
    out: list[WebSource] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("snippet") or item.get("content") or "").strip()
        out.append(WebSource(url=url, title=title, snippet=snippet))
    return (out, "hit") if out else ([], "empty")


def _parse_web_sources(raw: str) -> list[WebSource]:
    """Parse ``web_cache.results_json`` or ``WebSearchToolkit.search`` payload."""
    sources, _ = _parse_web_sources_with_status(raw)
    return sources


def _extract_verbatim_quote(
    content: str, term_norm: str, *, max_chars: int = MAX_USAGE_QUOTE_CHARS
) -> str:
    """Return a trimmed verbatim slice of ``content`` (<= max_chars) near term."""
    cleaned = str(content or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if not term_norm:
        return cleaned[:max_chars].strip()
    orig_start = cleaned.casefold().find(term_norm.casefold())
    orig_end = orig_start + len(term_norm) if orig_start >= 0 else -1
    if orig_start < 0:
        # Map normalized chars back to original indices for spaced/punctuated terms.
        norm_chars: list[str] = []
        norm_to_orig: list[int] = []
        for idx, ch in enumerate(cleaned):
            nch = norm(ch)
            for c in nch:
                norm_chars.append(c)
                norm_to_orig.append(idx)
        joined = "".join(norm_chars)
        n_idx = joined.find(term_norm)
        if n_idx >= 0 and n_idx + len(term_norm) <= len(norm_to_orig):
            orig_start = norm_to_orig[n_idx]
            orig_end = norm_to_orig[n_idx + len(term_norm) - 1] + 1
    if orig_start < 0:
        return cleaned[:max_chars].strip()
    span = orig_end - orig_start
    half = max(0, (max_chars - span) // 2)
    start = max(0, orig_start - half)
    end = min(len(cleaned), start + max_chars)
    start = max(0, end - max_chars)
    return cleaned[start:end].strip()


def _normalize_same_referent(raw: Any) -> Literal["yes", "no", "unclear"]:
    val = str(raw or "").strip().lower()
    if val == "yes":
        return "yes"
    if val == "no":
        return "no"
    return "unclear"


class KBWebDistiller:
    """Nightly Channel B consumer: promotes ``search`` evidence to ``web`` cards.

    Also handles:
    - ``public_ref`` fallback to ``group/usage`` when web misses or mismatches.
    - Refreshing stale (``>= web_refresh_days``) active ``web`` cards via
      :meth:`KnowledgeBase.refresh_web_entity`.
    - Homonym shadowing when a group ``usage`` term collides with a verified
      ``global`` card and LLM judges ``same_referent == 'no'``.
    """

    def __init__(
        self,
        kb: KnowledgeBase,
        db: Database,
        *,
        llm_client: Any = None,
        web_search: Any = None,
        max_searches_per_run: int = 10,
        max_candidates_per_run: int = 30,
        wall_clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._kb = kb
        self._db = db
        self._llm_client = llm_client
        self._web_search = web_search
        self._max_searches_per_run = max(0, int(max_searches_per_run))
        self._max_candidates_per_run = max(1, int(max_candidates_per_run))
        self._wall_clock_fn = wall_clock_fn or time.time

    def _now(self, now: int | None = None) -> int:
        return int(self._wall_clock_fn()) if now is None else int(now)

    async def _read_cached_sources(
        self, term_norm: str
    ) -> tuple[list[WebSource], FetchStatus | None]:
        if not term_norm:
            return [], None
        like_prefix = (
            term_norm.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        )
        try:
            row = await self._db.fetchone(
                """
                SELECT results_json FROM web_cache
                WHERE query_norm = ?
                   OR query_norm LIKE ? || char(31) || '%' ESCAPE '\\'
                ORDER BY fetched_at DESC
                LIMIT 1
                """,
                (term_norm, like_prefix),
            )
        except aiosqlite.OperationalError:
            return [], None
        if row is None:
            return [], None
        sources, status = _parse_web_sources_with_status(str(row["results_json"] or ""))
        if status in ("hit", "empty"):
            return sources, status
        return [], None

    async def _fetch_sources(
        self,
        query: str,
        *,
        searches_used: list[int],
        force_refresh: bool = False,
        allow_live_search: bool = True,
    ) -> tuple[list[WebSource], FetchStatus]:
        qn = norm(query)
        if not force_refresh and qn:
            cached, c_status = await self._read_cached_sources(qn)
            if c_status is not None:
                return cached, c_status
        if not allow_live_search or self._web_search is None:
            return [], "unavailable"
        search_fn = getattr(self._web_search, "search", None)
        if not callable(search_fn):
            return [], "unavailable"
        if searches_used[0] >= self._max_searches_per_run:
            return [], "budget_exhausted"
        searches_used[0] += 1
        try:
            raw = await search_fn(query, max_results=5)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "KBWebDistiller web search failed (query=%r).", query, exc_info=True
            )
            return [], "error"
        return _parse_web_sources_with_status(str(raw or ""))

    async def _fetch_context_messages(
        self, group_id: str, term_norm: str, *, limit: int = 3
    ) -> list[KBSourceMessage]:
        """Fetch up to ``limit`` recent human trigger messages for a term."""
        if not term_norm:
            return []
        out: list[KBSourceMessage] = []
        seen_ids: set[int] = set()
        try:
            if group_id and group_id != "global":
                ev_rows = await self._db.fetchall(
                    """
                    SELECT DISTINCT msg_id FROM kb_evidence
                    WHERE group_id = ? AND term_norm = ? AND kind = 'search'
                      AND msg_id IS NOT NULL
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (group_id, term_norm, limit),
                )
            else:
                ev_rows = await self._db.fetchall(
                    """
                    SELECT DISTINCT msg_id FROM kb_evidence
                    WHERE term_norm = ? AND kind = 'search' AND msg_id IS NOT NULL
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (term_norm, limit),
                )
            msg_ids = [int(r["msg_id"]) for r in ev_rows if r["msg_id"] is not None]
            if msg_ids:
                ph = ",".join("?" for _ in msg_ids)
                m_rows = await self._db.fetchall(
                    f"""
                    SELECT id, user_id, role, content, created_at
                    FROM messages
                    WHERE id IN ({ph}) AND role != 'assistant' AND recalled = 0
                    ORDER BY created_at ASC, id ASC
                    """,
                    tuple(msg_ids),
                )
                for r in m_rows:
                    mid = int(r["id"])
                    seen_ids.add(mid)
                    out.append(
                        KBSourceMessage(
                            msg_id=mid,
                            user_id=str(r["user_id"]),
                            role=str(r["role"]),
                            content=str(r["content"]),
                            created_at=int(r["created_at"]),
                        )
                    )
            if len(out) < limit and group_id and group_id != "global":
                recent_rows = await self._db.fetchall(
                    """
                    SELECT id, user_id, role, content, created_at
                    FROM messages
                    WHERE group_id = ? AND role != 'assistant' AND recalled = 0
                    ORDER BY id DESC
                    LIMIT 200
                    """,
                    (group_id,),
                )
                for r in recent_rows:
                    mid = int(r["id"])
                    if mid in seen_ids:
                        continue
                    content = str(r["content"])
                    if term_norm in norm(content):
                        seen_ids.add(mid)
                        out.append(
                            KBSourceMessage(
                                msg_id=mid,
                                user_id=str(r["user_id"]),
                                role=str(r["role"]),
                                content=content,
                                created_at=int(r["created_at"]),
                            )
                        )
                        if len(out) >= limit:
                            break
        except aiosqlite.OperationalError:
            return out
        out.sort(key=lambda m: (int(m.created_at), int(m.msg_id or 0)))
        return out[:limit]

    async def _is_already_covered(
        self,
        group_id: str,
        term_norm: str,
        *,
        now: int,
        include_unverified_local: bool = False,
        check_global: bool = True,
    ) -> bool:
        """Return whether ``term_norm`` is covered by a local or fresh global card."""
        local_filter = (
            "" if include_unverified_local else "AND e.verified_at IS NOT NULL"
        )
        local_row = await self._db.fetchone(
            f"""
            SELECT 1 FROM kb_entity e
            JOIN kb_alias a ON a.entity_id = e.id
            WHERE e.scope = ? AND a.alias_norm = ? {local_filter}
            LIMIT 1
            """,
            (group_id, term_norm),
        )
        if local_row is not None:
            return True
        if not check_global:
            return False
        global_ent = await self._kb.find_verified_global_by_terms([term_norm])
        if global_ent is not None and not await self._kb.is_global_shadowed(
            group_id, global_ent.id
        ):
            stale_cutoff = now - self._kb.config.web_refresh_days * _SECONDS_PER_DAY
            if (
                global_ent.verified_at is not None
                and global_ent.verified_at > stale_cutoff
            ):
                return True
        return False

    async def _call_llm_json(
        self, system_prompt: str, user_prompt: str, *, scene: str
    ) -> dict[str, Any] | None:
        if self._llm_client is None:
            return None
        complete_fn = getattr(self._llm_client, "complete", None)
        if not callable(complete_fn):
            return None
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            resp = await complete_fn(messages, effort="default", scene=scene)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "KBWebDistiller LLM call failed (scene=%s).", scene, exc_info=True
            )
            return None
        content = getattr(resp, "content", resp)
        if not isinstance(content, str):
            return None
        return _parse_json_object(content)

    async def _distill_term(
        self,
        term: str,
        sources: Sequence[WebSource],
        context_msgs: Sequence[KBSourceMessage],
    ) -> dict[str, Any] | None:
        ctx_lines = [
            f"- {m.content.strip()[:160]}" for m in context_msgs if m.content.strip()
        ]
        src_lines = [
            f"- [{s.title[:80]}]({s.url})：{s.snippet[:220]}" for s in sources[:5]
        ]
        sys_prompt = (
            "你是知识库提炼器。根据网页搜索结果与群聊上下文，提炼一条简洁准确的中文词条卡片，"
            "并严格判断搜索结果与群聊中所指是否为同一事物（same_referent）。\n"
            "只输出合法 JSON，不要输出其他文字，字段如下：\n"
            '{"canonical_name": "规范名", "card": "≤120字客观释义，不含日期/版本号", '
            '"same_referent": "yes|no|unclear", "aliases": ["常见别名"]}'
        )
        user_prompt = (
            f"词条：{term}\n\n"
            f"群聊触发上下文：\n{chr(10).join(ctx_lines) or '（无）'}\n\n"
            f"搜索结果：\n{chr(10).join(src_lines)}"
        )
        return await self._call_llm_json(
            sys_prompt, user_prompt, scene="kb_web_distill"
        )

    async def _infer_local_meaning(
        self, term: str, context_msgs: Sequence[KBSourceMessage]
    ) -> str:
        ctx_lines = [
            f"- {m.content.strip()[:160]}" for m in context_msgs if m.content.strip()
        ]
        if not ctx_lines:
            return ""
        sys_prompt = (
            "你是群黑话语境推断器。根据群聊片段，用一句话简洁概括该词在群里的用法或含义"
            '（≤60字，不含日期或版本号）。只输出 JSON：{"meaning": "..."}。'
        )
        user_prompt = f"词条：{term}\n\n群聊片段：\n{chr(10).join(ctx_lines)}"
        parsed = await self._call_llm_json(
            sys_prompt, user_prompt, scene="kb_public_ref_fallback"
        )
        if parsed is None:
            return ""
        return str(parsed.get("meaning") or "").strip()

    async def check_same_referent(
        self, term: str, local_meaning: str, global_entity: KBEntity
    ) -> Literal["yes", "no", "unclear"]:
        """Ask the LLM whether a group ``usage`` term matches a global card."""
        if self._llm_client is None:
            return "unclear"
        sys_prompt = (
            "判断群聊中的词条含义与全局知识卡是否指代同一事物。"
            '只输出 JSON：{"same_referent": "yes|no|unclear"}。'
        )
        user_prompt = (
            f"词条：{term}\n"
            f"群聊推断含义：{local_meaning}\n"
            f"全局卡片（{global_entity.name}）：{global_entity.card}"
        )
        parsed = await self._call_llm_json(
            sys_prompt, user_prompt, scene="kb_same_referent"
        )
        if parsed is None:
            return "unclear"
        return _normalize_same_referent(parsed.get("same_referent"))

    async def _try_fallback_public_ref(
        self,
        group_id: str,
        term_norm: str,
        context_msgs: Sequence[KBSourceMessage],
        *,
        now: int,
        hint_meaning: str = "",
    ) -> bool:
        if not context_msgs:
            return False
        meaning = hint_meaning.strip()
        if not meaning:
            meaning = await self._infer_local_meaning(term_norm, context_msgs)
        if not meaning:
            return False
        quotes = [
            {
                "quote": _extract_verbatim_quote(m.content, term_norm),
                "user_id": m.user_id,
                "msg_id": m.msg_id,
            }
            for m in context_msgs
            if m.user_id and term_norm in norm(m.content)
        ]
        if not quotes:
            return False
        res = await self._kb.fallback_public_ref_to_usage(
            group_id=group_id,
            term=term_norm,
            meaning=meaning,
            source_messages=context_msgs,
            quotes=quotes,
            now=now,
        )
        return res.status in ("candidate", "verified", "merged")

    async def _maybe_shadow_global(
        self, group_id: str, term_norm: str, *, now: int
    ) -> bool:
        global_ent = await self._kb.find_verified_global_by_terms([term_norm])
        if global_ent is None:
            return False
        if await self._kb.is_global_shadowed(group_id, global_ent.id):
            return False
        return await self._kb.add_shadow(group_id, term_norm, global_ent.id, now=now)

    async def _scan_usage_homonym_shadows(self, *, now: int) -> int:
        """Detect unshadowed ``usage`` entities colliding with global cards."""
        if self._llm_client is None:
            return 0
        rows = await self._db.fetchall(
            """
            SELECT DISTINCT le.scope AS group_id, le.name AS local_name,
                            le.card AS local_card, ge.id AS global_id,
                            le.updated_at AS local_updated_at, le.id AS local_id
            FROM kb_entity le
            JOIN kb_alias la ON la.entity_id = le.id
            JOIN kb_alias ga ON ga.alias_norm = la.alias_norm
            JOIN kb_entity ge ON ge.id = ga.entity_id
            WHERE le.scope != 'global'
              AND le.basis = 'usage'
              AND ge.scope = 'global'
              AND ge.verified_at IS NOT NULL
              AND NOT EXISTS (
                  SELECT 1 FROM kb_evidence ev
                  WHERE ev.group_id = le.scope
                    AND ev.kind = 'shadow'
                    AND ev.ref = CAST(ge.id AS TEXT)
                    AND ev.day = 0
                    AND ev.user_id = ''
              )
            ORDER BY le.updated_at DESC, le.id DESC, ge.id ASC
            LIMIT 20
            """
        )
        shadowed = 0
        for r in rows:
            gid = str(r["group_id"])
            local_name = str(r["local_name"])
            local_card = str(r["local_card"])
            global_ent = await self._kb.get_entity(int(r["global_id"]))
            if global_ent is None:
                continue
            verdict = await self.check_same_referent(local_name, local_card, global_ent)
            if verdict == "no":
                ok = await self._kb.add_shadow(gid, local_name, global_ent.id, now=now)
                if ok:
                    shadowed += 1
        return shadowed

    async def run_web_distillation_once(
        self, *, now: int | None = None
    ) -> KBWebDistillReport:
        """Run one bounded pass of Channel B distillation, refresh, and shadowing."""
        if not self._kb.config.enabled:
            return KBWebDistillReport()
        ts = self._now(now)

        with ExitStack() as scope_stack:
            if not get_current_trace_id():
                scope_stack.enter_context(
                    model_call_scope(
                        trace_id=f"kb:{uuid4().hex[:8]}",
                        session_key="kb:web_distill",
                    )
                )
            return await self._run_web_distillation_body(ts=ts)

    async def _run_web_distillation_body(self, *, ts: int) -> KBWebDistillReport:
        attempted = 0
        created = 0
        merged = 0
        refreshed = 0
        fallback_usage = 0
        shadowed = 0
        skipped = 0
        failed = 0
        searches_used = [0]

        # 1. Scan search evidence grouped by (group_id, term_norm), eligible first.
        cand_rows = await self._db.fetchall(
            """
            SELECT group_id, term_norm,
                   MAX(CASE WHEN ref = 'public_ref' THEN 1 ELSE 0 END)
                       AS has_public_ref,
                   CASE WHEN COUNT(DISTINCT day) >= ?
                         AND COUNT(DISTINCT user_id) >= ?
                        THEN 1 ELSE 0 END AS is_eligible
            FROM kb_evidence
            WHERE kind = 'search' AND group_id != '*' AND user_id != ''
            GROUP BY group_id, term_norm
            ORDER BY is_eligible DESC, MAX(created_at) DESC
            LIMIT ?
            """,
            (
                self._kb.config.web_min_days,
                self._kb.config.web_min_users,
                self._max_candidates_per_run * 3,
            ),
        )

        for r in cand_rows:
            if attempted >= self._max_candidates_per_run:
                break
            gid = str(r["group_id"])
            tn = str(r["term_norm"])
            has_public_ref = bool(r["has_public_ref"])
            if not gid or not tn or await self._kb.is_vetoed(gid, tn):
                skipped += 1
                continue
            # Do not let a fresh global card skip public_ref homonym/shadow checks.
            if await self._is_already_covered(
                gid, tn, now=ts, check_global=not has_public_ref
            ):
                skipped += 1
                continue

            eligible, _d_cnt, _u_cnt = await self._kb.check_web_promotion_eligible(
                gid, tn
            )
            if not eligible:
                if not has_public_ref:
                    skipped += 1
                    continue
                if await self._is_already_covered(
                    gid,
                    tn,
                    now=ts,
                    include_unverified_local=True,
                    check_global=False,
                ):
                    skipped += 1
                    continue
                # Cache-only for ineligible public_ref: never burn live search cap.
                attempted += 1
                sources, fetch_status = await self._fetch_sources(
                    tn, searches_used=searches_used, allow_live_search=False
                )
                if fetch_status == "empty":
                    ctx_msgs = await self._fetch_context_messages(gid, tn)
                    if await self._try_fallback_public_ref(gid, tn, ctx_msgs, now=ts):
                        fallback_usage += 1
                    else:
                        skipped += 1
                    continue
                if fetch_status != "hit":
                    skipped += 1
                    continue
                ctx_msgs = await self._fetch_context_messages(gid, tn)
                distilled = await self._distill_term(tn, sources, ctx_msgs)
                if distilled is None:
                    skipped += 1
                    continue
                sr = _normalize_same_referent(distilled.get("same_referent"))
                if sr == "no" and await self._maybe_shadow_global(gid, tn, now=ts):
                    shadowed += 1
                if sr != "yes":
                    if await self._try_fallback_public_ref(gid, tn, ctx_msgs, now=ts):
                        fallback_usage += 1
                    else:
                        skipped += 1
                else:
                    skipped += 1
                continue

            # Eligible for web promotion (>=2 kb_day and >=2 distinct users).
            attempted += 1
            ctx_msgs = await self._fetch_context_messages(gid, tn)
            sources, fetch_status = await self._fetch_sources(
                tn, searches_used=searches_used, allow_live_search=True
            )
            if fetch_status == "empty":
                if has_public_ref and await self._try_fallback_public_ref(
                    gid, tn, ctx_msgs, now=ts
                ):
                    fallback_usage += 1
                else:
                    skipped += 1
                continue
            if fetch_status != "hit":
                if fetch_status == "error":
                    failed += 1
                else:
                    skipped += 1
                continue

            distilled = await self._distill_term(tn, sources, ctx_msgs)
            if distilled is None:
                failed += 1
                continue

            cname = str(distilled.get("canonical_name") or tn).strip()
            card = str(distilled.get("card") or "").strip()
            sr = _normalize_same_referent(distilled.get("same_referent"))
            raw_aliases = distilled.get("aliases")
            cand_aliases = (
                [
                    str(a).strip()
                    for a in raw_aliases
                    if isinstance(a, str) and a.strip()
                ]
                if isinstance(raw_aliases, list)
                else []
            )

            if sr != "yes":
                if sr == "no" and await self._maybe_shadow_global(gid, tn, now=ts):
                    shadowed += 1
                if has_public_ref and await self._try_fallback_public_ref(
                    gid, tn, ctx_msgs, now=ts
                ):
                    fallback_usage += 1
                else:
                    skipped += 1
                continue

            async def _merge_check(
                cand_ent: KBEntity,
                _cname: str = cname,
                _card: str = card,
            ) -> bool:
                return (
                    await self.check_same_referent(_cname, _card, cand_ent)
                ) == "yes"

            res = await self._kb.ingest_web_entity(
                trigger_group_id=gid,
                query=tn,
                canonical_name=cname,
                card=card,
                sources=sources,
                same_referent=sr,
                candidate_aliases=cand_aliases,
                same_referent_merge_fn=_merge_check,
                check_eligibility=True,
                now=ts,
            )
            if res.status == "verified":
                created += 1
            elif res.status == "merged":
                merged += 1
            else:
                skipped += 1

        # 2. Refresh stale active web entities (keeps old card on gate failure).
        refresh_cands = await self._kb.list_web_refresh_candidates(now=ts)
        for ent in refresh_cands:
            sources, fetch_status = await self._fetch_sources(
                ent.name, searches_used=searches_used, force_refresh=True
            )
            if fetch_status != "hit":
                if fetch_status == "error":
                    failed += 1
                else:
                    skipped += 1
                continue
                continue
            ctx_msgs = await self._fetch_context_messages(ent.scope, norm(ent.name))
            distilled = await self._distill_term(ent.name, sources, ctx_msgs)
            if distilled is None:
                failed += 1
                continue
            new_card = str(distilled.get("card") or "").strip()
            sr = _normalize_same_referent(distilled.get("same_referent"))
            if not new_card:
                skipped += 1
                continue
            ok, _reason = await self._kb.refresh_web_entity(
                ent.id,
                new_card=new_card,
                sources=sources,
                same_referent=sr,
                now=ts,
            )
            if ok:
                refreshed += 1
            else:
                skipped += 1

        # 3. Homonym shadowing scan for usage entities colliding with global cards.
        shadowed += await self._scan_usage_homonym_shadows(now=ts)

        report = KBWebDistillReport(
            attempted=attempted,
            created=created,
            merged=merged,
            refreshed=refreshed,
            fallback_usage=fallback_usage,
            shadowed=shadowed,
            skipped=skipped,
            failed=failed,
            searches_used=searches_used[0],
        )
        logger.info(
            "KB web distillation completed "
            "(attempted=%d, created=%d, merged=%d, refreshed=%d, "
            "fallback_usage=%d, shadowed=%d, skipped=%d, failed=%d, searches=%d)",
            report.attempted,
            report.created,
            report.merged,
            report.refreshed,
            report.fallback_usage,
            report.shadowed,
            report.skipped,
            report.failed,
            report.searches_used,
        )
        return report
