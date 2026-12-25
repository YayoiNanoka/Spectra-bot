"""Situational meme & reply reference library with dual-track recall.

Provides an independent SQLite-backed store (``reply_references``) for reusable
situational reply templates / meme references, combining:

1. **Zero-latency keyword fast path**: case-insensitive substring matching.
2. **Semantic vector fallback**: reuses the 512d :class:`VectorIndex` (accepting
   a ``precomputed_query_vec`` from memory recall for 0 extra Embedding API
   calls, or lazily embedding on demand when no keyword matched).
3. **Persona scoping, probability lottery & per-session cooldown**: prevents
   repetitive parroting while keeping persona boundaries clean.
4. **Safe placeholder rendering & prompt formatting**: single-pass substitution
   for ``{bot_name}``, ``{user_name}``, and ``{owner_name}`` without ever
   crashing on user-authored braces, plus compact trailing
   ``<system-reminder>`` and 1-line Critic Gate anti-false-positive hints.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import re
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from spectra.db import Database
from spectra.embedding import EmbeddingClient
from spectra.vector_index import VectorIndex

logger = logging.getLogger(__name__)

ReplyRefMode = Literal["soft", "prefer"]
MatchSource = Literal["keyword", "vector"]

VALID_MODES: frozenset[str] = frozenset({"soft", "prefer"})
MAX_TITLE_CHARS = 120
MAX_SITUATION_CHARS = 1000
MAX_KEYWORDS = 50
MAX_KEYWORD_CHARS = 100
MAX_VARIANTS = 10
MAX_VARIANT_CHARS = 1000
MAX_RENDERED_VARIANTS = 3
MAX_IMPORT_ITEMS = 200
MAX_COOLDOWN_ENTRIES = 4096

_PLACEHOLDER_RE = re.compile(r"\{(bot_name|user_name|owner_name)\}")

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS reply_references (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        situation TEXT NOT NULL,
        keywords_json TEXT NOT NULL DEFAULT '[]',
        variants_json TEXT NOT NULL DEFAULT '[]',
        persona_id TEXT NOT NULL DEFAULT '',
        mode TEXT NOT NULL DEFAULT 'soft',
        probability REAL NOT NULL DEFAULT 1.0,
        cooldown_seconds INTEGER NOT NULL DEFAULT 0,
        enabled INTEGER NOT NULL DEFAULT 1,
        embedding BLOB,
        embedding_model TEXT NOT NULL DEFAULT '',
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_reply_refs_persona_enabled
        ON reply_references(persona_id, enabled);
    """,
)


@dataclass(slots=True, frozen=True)
class ReplyReference:
    """Persisted situational reply / meme reference template."""

    id: int
    title: str
    situation: str
    keywords: tuple[str, ...]
    variants: tuple[str, ...]
    persona_id: str = ""
    mode: ReplyRefMode = "soft"
    probability: float = 1.0
    cooldown_seconds: int = 0
    enabled: bool = True
    embedding_model: str = ""
    has_embedding: bool = False
    created_at: int = 0
    updated_at: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary for WebUI APIs and export."""
        return {
            "id": self.id,
            "title": self.title,
            "situation": self.situation,
            "keywords": list(self.keywords),
            "variants": list(self.variants),
            "persona_id": self.persona_id,
            "mode": self.mode,
            "probability": self.probability,
            "cooldown_seconds": self.cooldown_seconds,
            "enabled": self.enabled,
            "embedding_model": self.embedding_model,
            "has_embedding": self.has_embedding,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def to_export_dict(self) -> dict[str, Any]:
        """Serialize portable fields for JSON export / re-import."""
        return {
            "title": self.title,
            "situation": self.situation,
            "keywords": list(self.keywords),
            "variants": list(self.variants),
            "persona_id": self.persona_id,
            "mode": self.mode,
            "probability": self.probability,
            "cooldown_seconds": self.cooldown_seconds,
            "enabled": self.enabled,
        }


@dataclass(slots=True, frozen=True)
class ReplyRefHit:
    """A matched and rendered reply reference for the current Speaker turn."""

    ref: ReplyReference
    match_source: MatchSource
    score: float
    rendered_variants: tuple[str, ...]

    def to_trace_dict(self) -> dict[str, Any]:
        """Serialize compact trace metadata for chatroom Trace inspection."""
        return {
            "id": self.ref.id,
            "title": self.ref.title,
            "match_source": self.match_source,
            "score": round(float(self.score), 4),
            "mode": self.ref.mode,
        }


def render_variant(
    template: str,
    *,
    bot_name: str = "",
    user_name: str = "",
    owner_name: str = "",
) -> str:
    """Safely substitute ``{bot_name}``, ``{user_name}``, ``{owner_name}``.

    Uses a single-pass regex replacement so arbitrary user braces like
    ``{foo}``, ``{0}``, or malformed ``{`` never raise, and substituted values
    containing braces are never re-expanded.
    """
    if not template:
        return ""
    values = {
        "bot_name": str(bot_name or "").strip(),
        "user_name": str(user_name or "").strip(),
        "owner_name": str(owner_name or "").strip(),
    }
    return _PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], template)


def format_reply_refs_reminder(
    hits: Sequence[ReplyRefHit],
    *,
    wrap_tag: bool = False,
) -> str:
    """Format matched reply references into a compact trailing reminder block.

    Returns ``""`` when ``hits`` is empty (zero prompt overhead).
    """
    if not hits:
        return ""

    prefer_lines: list[str] = []
    soft_lines: list[str] = []
    for hit in hits:
        variants = [v.strip() for v in hit.rendered_variants if v and v.strip()]
        if not variants:
            continue
        joined = " / ".join(variants)
        line = f"- 「{hit.ref.title}」：{joined}"
        if hit.ref.mode == "prefer":
            prefer_lines.append(line)
        else:
            soft_lines.append(line)

    blocks: list[str] = []
    if prefer_lines:
        blocks.append(
            "【优先回复 / 玩梗参考（符合语境时优先参考以下说法自然化用回应，"
            "保持当前人设口吻）】\n" + "\n".join(prefer_lines)
        )
    if soft_lines:
        blocks.append(
            "【可选回复 / 玩梗参考（仅供灵感，贴合语境时可自然化用或改写；"
            "不合适直接忽略，不要生搬硬套）】\n" + "\n".join(soft_lines)
        )
    if not blocks:
        return ""

    body = "\n\n".join(blocks)
    if wrap_tag:
        return f"<system-reminder>\n{body}\n</system-reminder>"
    return body


def format_reply_refs_critic_hint(hits: Sequence[ReplyRefHit]) -> str:
    """Return a single-line hint for Critic Gate to prevent meme false drops."""
    if not hits:
        return ""
    snippets: list[str] = []
    for hit in hits:
        sample = next(
            (v.strip() for v in hit.rendered_variants if v and v.strip()),
            "",
        )
        if sample:
            if len(sample) > 40:
                sample = sample[:39] + "…"
            snippets.append(f"「{hit.ref.title}」({sample})")
        else:
            snippets.append(f"「{hit.ref.title}」")
    if not snippets:
        return ""
    joined = "；".join(snippets)
    return (
        f"【授权玩梗/参考话术提示】本轮允许参考预设情景话术（{joined}），"
        "若草稿自然化用了上述预设梗或台词，属授权表达，勿误判为怪话或出戏。"
    )


def _normalize_str_list(
    raw: Any,
    *,
    field_name: str,
    max_items: int,
    max_item_chars: int,
    dedupe_casefold: bool = False,
) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        raise ValueError(
            f"'{field_name}' must be a list of strings, not a bare string."
        )
    if not isinstance(raw, Sequence):
        raise ValueError(f"'{field_name}' must be a list of strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"Every entry in '{field_name}' must be a string.")
        s = item.strip()
        if not s:
            continue
        if len(s) > max_item_chars:
            raise ValueError(
                f"Entry in '{field_name}' exceeds {max_item_chars} characters."
            )
        key = s.casefold() if dedupe_casefold else s
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(s)
        if len(cleaned) > max_items:
            raise ValueError(f"'{field_name}' supports at most {max_items} items.")
    return tuple(cleaned)


def validate_reply_ref_payload(
    data: Mapping[str, Any],
    *,
    partial: bool = False,
) -> dict[str, Any]:
    """Validate and normalize a create/update/import payload for a reply ref.

    Args:
        data: Raw JSON dictionary.
        partial: When ``True`` (PUT update), omitted fields are left out of the
            returned dict; when ``False`` (POST create / import), required
            fields must be present and defaults are filled.

    Returns:
        Normalized dictionary of validated fields.

    Raises:
        ValueError: If any field is invalid or missing when required.
    """
    if not isinstance(data, Mapping):
        raise ValueError("Payload must be a JSON object.")

    out: dict[str, Any] = {}

    if not partial or "title" in data:
        raw_title = data.get("title")
        if not isinstance(raw_title, str) or not raw_title.strip():
            raise ValueError("场景标题 (title) 不能为空。")
        title = raw_title.strip()
        if len(title) > MAX_TITLE_CHARS:
            raise ValueError(f"场景标题最多 {MAX_TITLE_CHARS} 个字符。")
        out["title"] = title

    if not partial or "situation" in data:
        raw_sit = data.get("situation")
        if not isinstance(raw_sit, str) or not raw_sit.strip():
            raise ValueError("触发场景描述 (situation) 不能为空。")
        situation = raw_sit.strip()
        if len(situation) > MAX_SITUATION_CHARS:
            raise ValueError(f"触发场景描述最多 {MAX_SITUATION_CHARS} 个字符。")
        out["situation"] = situation

    if not partial or "keywords" in data:
        out["keywords"] = _normalize_str_list(
            data.get("keywords", []),
            field_name="keywords",
            max_items=MAX_KEYWORDS,
            max_item_chars=MAX_KEYWORD_CHARS,
            dedupe_casefold=True,
        )

    if not partial or "variants" in data:
        variants = _normalize_str_list(
            data.get("variants", []),
            field_name="variants",
            max_items=MAX_VARIANTS,
            max_item_chars=MAX_VARIANT_CHARS,
            dedupe_casefold=False,
        )
        if not variants:
            raise ValueError("至少需要提供 1 条参考回复话术 (variants)。")
        out["variants"] = variants

    if not partial or "persona_id" in data:
        raw_pid = data.get("persona_id", "")
        if raw_pid is None:
            raw_pid = ""
        if not isinstance(raw_pid, str):
            raise ValueError("persona_id 必须为字符串。")
        out["persona_id"] = raw_pid.strip()

    if not partial or "mode" in data:
        raw_mode = data.get("mode", "soft")
        if not isinstance(raw_mode, str) or raw_mode.strip() not in VALID_MODES:
            raise ValueError("mode 必须为 'soft' 或 'prefer'。")
        out["mode"] = raw_mode.strip()

    if not partial or "probability" in data:
        raw_prob = data.get("probability", 1.0)
        if isinstance(raw_prob, bool) or not isinstance(raw_prob, (int, float)):
            raise ValueError("probability 必须为 0.0 ~ 1.0 之间的数字。")
        prob = float(raw_prob)
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise ValueError("probability 必须为 0.0 ~ 1.0 之间的有限数字。")
        out["probability"] = prob

    if not partial or "cooldown_seconds" in data:
        raw_cd = data.get("cooldown_seconds", 0)
        if isinstance(raw_cd, bool) or not isinstance(raw_cd, int):
            raise ValueError("cooldown_seconds 必须为非负整数。")
        if raw_cd < 0:
            raise ValueError("cooldown_seconds 不能为负数。")
        out["cooldown_seconds"] = raw_cd

    if not partial or "enabled" in data:
        raw_enabled = data.get("enabled", True)
        if not isinstance(raw_enabled, bool):
            raise ValueError("enabled 必须为布尔值。")
        out["enabled"] = raw_enabled

    return out


def _safe_json_str_tuple(raw: Any) -> tuple[str, ...]:
    if not raw or not isinstance(raw, str):
        return ()
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(s for item in parsed if isinstance(item, str) and (s := item.strip()))


def _row_to_ref(row: Any) -> ReplyReference:
    keys = row.keys()
    raw_mode = str(row["mode"] or "soft").strip()
    mode: ReplyRefMode = "prefer" if raw_mode == "prefer" else "soft"
    emb_blob = row["embedding"] if "embedding" in keys else None
    has_emb = bool(emb_blob and len(emb_blob) > 0)
    return ReplyReference(
        id=int(row["id"]),
        title=str(row["title"] or ""),
        situation=str(row["situation"] or ""),
        keywords=_safe_json_str_tuple(row["keywords_json"]),
        variants=_safe_json_str_tuple(row["variants_json"]),
        persona_id=str(row["persona_id"] or ""),
        mode=mode,
        probability=float(row["probability"]),
        cooldown_seconds=max(0, int(row["cooldown_seconds"])),
        enabled=bool(row["enabled"]),
        embedding_model=str(row["embedding_model"] or ""),
        has_embedding=has_emb,
        created_at=int(row["created_at"]),
        updated_at=int(row["updated_at"]),
    )


def _is_missing_table_error(exc: sqlite3.OperationalError) -> bool:
    return "no such table" in str(exc).lower()


class ReplyRefStore:
    """SQLite-backed store and dual-track recall engine for reply references."""

    def __init__(
        self,
        db: Database,
        *,
        embedding_client: EmbeddingClient | None = None,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self._db = db
        self._embedding_client = embedding_client
        self._time_fn = time_fn
        self._table_available: bool = True
        self._vector_index = VectorIndex(loader=self._load_vector_entries)
        self._enabled_cache: list[ReplyReference] | None = None
        self._cooldowns: dict[tuple[str, int], float] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._closed: bool = False

    async def init(self) -> None:
        """Idempotently init schema, or safely disable on read-only DBs."""
        if self._db.read_only:
            try:
                row = await self._db.fetchone(
                    "SELECT 1 FROM sqlite_master "
                    "WHERE type='table' AND name='reply_references'"
                )
                self._table_available = row is not None
            except sqlite3.OperationalError:
                self._table_available = False
            self._enabled_cache = None
            self._vector_index.invalidate()
            return

        await self._db.migrate("reply_references", _MIGRATIONS)
        self._table_available = True
        self._enabled_cache = None
        self._vector_index.invalidate()

    async def close(self) -> None:
        """Cancel and await any pending background embedding tasks."""
        self._closed = True
        tasks = list(self._bg_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._bg_tasks.clear()

    def _spawn_bg_task(self, coro: Any) -> None:
        if self._closed:
            coro.close()
            return
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _embedding_ready(self) -> bool:
        return (
            self._embedding_client is not None
            and getattr(self._embedding_client, "is_configured", False)
            and not getattr(self._embedding_client, "_closed", False)
        )

    async def _load_vector_entries(self) -> list[tuple[int, bytes]]:
        if not self._table_available:
            return []
        try:
            rows = await self._db.fetchall(
                "SELECT id, embedding FROM reply_references "
                "WHERE enabled = 1 AND embedding IS NOT NULL AND length(embedding) > 0"
            )
        except sqlite3.OperationalError as exc:
            if _is_missing_table_error(exc):
                self._table_available = False
                return []
            raise
        return [(int(r["id"]), bytes(r["embedding"])) for r in rows]

    async def _get_enabled_refs(self) -> list[ReplyReference]:
        if not self._table_available:
            return []
        if self._enabled_cache is not None:
            return self._enabled_cache
        try:
            rows = await self._db.fetchall(
                "SELECT id, title, situation, keywords_json, variants_json, "
                "persona_id, mode, probability, cooldown_seconds, enabled, "
                "embedding, embedding_model, created_at, updated_at "
                "FROM reply_references WHERE enabled = 1 ORDER BY id ASC"
            )
        except sqlite3.OperationalError as exc:
            if _is_missing_table_error(exc):
                self._table_available = False
                return []
            raise
        refs = [_row_to_ref(r) for r in rows]
        self._enabled_cache = refs
        return refs

    def _invalidate_caches(self) -> None:
        self._enabled_cache = None
        self._vector_index.invalidate()

    async def list_refs(
        self,
        *,
        persona_id: str | None = None,
        q: str | None = None,
        enabled_only: bool = False,
    ) -> list[ReplyReference]:
        """List reply references with optional persona and text search filters."""
        if not self._table_available:
            return []
        sql = (
            "SELECT id, title, situation, keywords_json, variants_json, "
            "persona_id, mode, probability, cooldown_seconds, enabled, "
            "embedding, embedding_model, created_at, updated_at "
            "FROM reply_references"
        )
        clauses: list[str] = []
        params: list[Any] = []
        if persona_id is not None:
            clauses.append("persona_id = ?")
            params.append(persona_id.strip())
        if enabled_only:
            clauses.append("enabled = 1")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY updated_at DESC, id DESC"
        try:
            rows = await self._db.fetchall(sql, params)
        except sqlite3.OperationalError as exc:
            if _is_missing_table_error(exc):
                self._table_available = False
                return []
            raise
        refs = [_row_to_ref(r) for r in rows]
        query = (q or "").strip().casefold()
        if query:
            filtered: list[ReplyReference] = []
            for ref in refs:
                if (
                    query in ref.title.casefold()
                    or query in ref.situation.casefold()
                    or any(query in kw.casefold() for kw in ref.keywords)
                    or any(query in v.casefold() for v in ref.variants)
                ):
                    filtered.append(ref)
            return filtered
        return refs

    async def get_ref(self, ref_id: int) -> ReplyReference | None:
        """Fetch a single reply reference by ID, or ``None`` if absent."""
        if not self._table_available:
            return None
        try:
            row = await self._db.fetchone(
                "SELECT id, title, situation, keywords_json, variants_json, "
                "persona_id, mode, probability, cooldown_seconds, enabled, "
                "embedding, embedding_model, created_at, updated_at "
                "FROM reply_references WHERE id = ?",
                (int(ref_id),),
            )
        except sqlite3.OperationalError as exc:
            if _is_missing_table_error(exc):
                self._table_available = False
                return None
            raise
        return _row_to_ref(row) if row is not None else None

    async def _embed_and_store(
        self,
        ref_id: int,
        situation: str,
        *,
        enabled: bool,
    ) -> None:
        if self._closed or self._db.read_only or not self._embedding_ready():
            return
        assert self._embedding_client is not None
        try:
            res = await self._embedding_client.embed_one(
                situation,
                scene="embedding_kb",
                text_type="document",
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Failed to compute embedding for reply_ref id=%d.",
                ref_id,
                exc_info=True,
            )
            return
        if res is None:
            return
        try:
            upd = await self._db.execute(
                "UPDATE reply_references SET embedding = ?, embedding_model = ? "
                "WHERE id = ? AND situation = ?",
                (res.blob, res.model_tag, int(ref_id), situation),
            )
            if upd.rowcount == 0:
                return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Failed to persist embedding for reply_ref id=%d.",
                ref_id,
                exc_info=True,
            )
            return
        self._enabled_cache = None
        if enabled:
            if not self._vector_index.upsert(ref_id, res.blob, model_tag=res.model_tag):
                self._vector_index.invalidate()
        else:
            self._vector_index.remove(ref_id)

    async def set_embedding(
        self,
        ref_id: int,
        blob: bytes,
        *,
        model_tag: str = "",
    ) -> None:
        """Persist a precomputed unit-normalized embedding blob for ``ref_id``."""
        await self._db.execute(
            "UPDATE reply_references SET embedding = ?, embedding_model = ? "
            "WHERE id = ?",
            (bytes(blob), str(model_tag or ""), int(ref_id)),
        )
        self._invalidate_caches()

    async def create_ref(
        self,
        data: Mapping[str, Any],
        *,
        embed_sync: bool = False,
    ) -> ReplyReference:
        """Create a new reply reference and optionally compute its embedding."""
        norm = validate_reply_ref_payload(data, partial=False)
        now = int(self._time_fn())
        emb_blob: bytes | None = None
        emb_model = ""
        if embed_sync and self._embedding_ready():
            assert self._embedding_client is not None
            try:
                emb_res = await self._embedding_client.embed_one(
                    norm["situation"],
                    scene="embedding_kb",
                    text_type="document",
                )
                if emb_res is not None:
                    emb_blob = emb_res.blob
                    emb_model = emb_res.model_tag
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "Synchronous embedding failed while creating reply_ref.",
                    exc_info=True,
                )

        res = await self._db.execute(
            "INSERT INTO reply_references ("
            "title, situation, keywords_json, variants_json, persona_id, mode, "
            "probability, cooldown_seconds, enabled, embedding, embedding_model, "
            "created_at, updated_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                norm["title"],
                norm["situation"],
                json.dumps(list(norm["keywords"]), ensure_ascii=False),
                json.dumps(list(norm["variants"]), ensure_ascii=False),
                norm["persona_id"],
                norm["mode"],
                norm["probability"],
                norm["cooldown_seconds"],
                1 if norm["enabled"] else 0,
                emb_blob,
                emb_model,
                now,
                now,
            ),
        )
        ref_id = int(res.lastrowid)
        self._invalidate_caches()
        if not embed_sync and emb_blob is None and self._embedding_ready():
            self._spawn_bg_task(
                self._embed_and_store(
                    ref_id, norm["situation"], enabled=bool(norm["enabled"])
                )
            )
        created = await self.get_ref(ref_id)
        assert created is not None
        return created

    async def update_ref(
        self,
        ref_id: int,
        data: Mapping[str, Any],
        *,
        embed_sync: bool = False,
    ) -> ReplyReference | None:
        """Update an existing reply reference; re-embeds if ``situation`` changes."""
        existing = await self.get_ref(ref_id)
        if existing is None:
            return None
        patch = validate_reply_ref_payload(data, partial=True)
        if not patch:
            return existing

        new_title = patch.get("title", existing.title)
        new_situation = patch.get("situation", existing.situation)
        new_keywords = patch.get("keywords", existing.keywords)
        new_variants = patch.get("variants", existing.variants)
        new_persona_id = patch.get("persona_id", existing.persona_id)
        new_mode = patch.get("mode", existing.mode)
        new_probability = patch.get("probability", existing.probability)
        new_cooldown = patch.get("cooldown_seconds", existing.cooldown_seconds)
        new_enabled = patch.get("enabled", existing.enabled)
        now = int(self._time_fn())

        situation_changed = new_situation != existing.situation
        needs_reembed = situation_changed or not existing.has_embedding

        if situation_changed:
            await self._db.execute(
                "UPDATE reply_references SET "
                "title = ?, situation = ?, keywords_json = ?, variants_json = ?, "
                "persona_id = ?, mode = ?, probability = ?, cooldown_seconds = ?, "
                "enabled = ?, embedding = NULL, embedding_model = '', updated_at = ? "
                "WHERE id = ?",
                (
                    new_title,
                    new_situation,
                    json.dumps(list(new_keywords), ensure_ascii=False),
                    json.dumps(list(new_variants), ensure_ascii=False),
                    new_persona_id,
                    new_mode,
                    new_probability,
                    new_cooldown,
                    1 if new_enabled else 0,
                    now,
                    int(ref_id),
                ),
            )
        else:
            await self._db.execute(
                "UPDATE reply_references SET "
                "title = ?, situation = ?, keywords_json = ?, variants_json = ?, "
                "persona_id = ?, mode = ?, probability = ?, cooldown_seconds = ?, "
                "enabled = ?, updated_at = ? "
                "WHERE id = ?",
                (
                    new_title,
                    new_situation,
                    json.dumps(list(new_keywords), ensure_ascii=False),
                    json.dumps(list(new_variants), ensure_ascii=False),
                    new_persona_id,
                    new_mode,
                    new_probability,
                    new_cooldown,
                    1 if new_enabled else 0,
                    now,
                    int(ref_id),
                ),
            )

        self._invalidate_caches()
        if needs_reembed and self._embedding_ready():
            if embed_sync:
                await self._embed_and_store(
                    ref_id, new_situation, enabled=bool(new_enabled)
                )
            else:
                self._spawn_bg_task(
                    self._embed_and_store(
                        ref_id, new_situation, enabled=bool(new_enabled)
                    )
                )
        return await self.get_ref(ref_id)

    async def delete_ref(self, ref_id: int) -> bool:
        """Delete a reply reference by ID. Returns ``True`` if a row was removed."""
        res = await self._db.execute(
            "DELETE FROM reply_references WHERE id = ?",
            (int(ref_id),),
        )
        deleted = res.rowcount > 0
        if deleted:
            self._enabled_cache = None
            self._vector_index.remove(int(ref_id))
        return deleted

    async def import_refs(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        embed_async: bool = True,
    ) -> list[ReplyReference]:
        """Validate and atomically batch-import up to ``MAX_IMPORT_ITEMS`` entries."""
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            raise ValueError("导入数据必须为 JSON 数组。")
        if len(items) == 0:
            raise ValueError("导入数组不能为空。")
        if len(items) > MAX_IMPORT_ITEMS:
            raise ValueError(f"单次最多导入 {MAX_IMPORT_ITEMS} 条参考模板。")

        validated: list[dict[str, Any]] = []
        for idx, raw in enumerate(items):
            try:
                validated.append(validate_reply_ref_payload(raw, partial=False))
            except ValueError as exc:
                raise ValueError(f"第 {idx + 1} 条数据无效：{exc}") from exc

        now = int(self._time_fn())
        inserted_ids: list[tuple[int, str, bool]] = []
        async with self._db.transaction() as tx:
            for norm in validated:
                res = await tx.execute(
                    "INSERT INTO reply_references ("
                    "title, situation, keywords_json, variants_json, persona_id, "
                    "mode, probability, cooldown_seconds, enabled, embedding, "
                    "embedding_model, created_at, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, '', ?, ?)",
                    (
                        norm["title"],
                        norm["situation"],
                        json.dumps(list(norm["keywords"]), ensure_ascii=False),
                        json.dumps(list(norm["variants"]), ensure_ascii=False),
                        norm["persona_id"],
                        norm["mode"],
                        norm["probability"],
                        norm["cooldown_seconds"],
                        1 if norm["enabled"] else 0,
                        now,
                        now,
                    ),
                )
                inserted_ids.append(
                    (int(res.lastrowid), norm["situation"], bool(norm["enabled"]))
                )

        self._invalidate_caches()
        if embed_async and self._embedding_ready():
            self._spawn_bg_task(self._backfill_embeddings_batch(inserted_ids))

        created: list[ReplyReference] = []
        for ref_id, _, _ in inserted_ids:
            ref = await self.get_ref(ref_id)
            if ref is not None:
                created.append(ref)
        return created

    async def _backfill_embeddings_batch(
        self,
        entries: Sequence[tuple[int, str, bool]],
    ) -> None:
        if self._closed or self._db.read_only or not self._embedding_ready():
            return
        assert self._embedding_client is not None
        texts = [sit for _, sit, _ in entries]
        try:
            results = await self._embedding_client.embed_texts(
                texts,
                scene="embedding_kb",
                text_type="document",
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Batch embedding backfill for reply_refs failed.", exc_info=True
            )
            return
        updated = False
        for (ref_id, _, _), emb in zip(entries, results, strict=False):
            if emb is None:
                continue
            try:
                await self._db.execute(
                    "UPDATE reply_references SET embedding = ?, embedding_model = ? "
                    "WHERE id = ?",
                    (emb.blob, emb.model_tag, int(ref_id)),
                )
                updated = True
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "Failed to persist backfilled embedding for reply_ref id=%d.",
                    ref_id,
                    exc_info=True,
                )
        if updated:
            self._invalidate_caches()

    def _record_cooldown(self, session_key: str, ref_id: int, now_ts: float) -> None:
        if not session_key:
            return
        if len(self._cooldowns) >= MAX_COOLDOWN_ENTRIES:
            # Prune oldest half to bound memory cleanly.
            sorted_keys = sorted(self._cooldowns.items(), key=lambda kv: kv[1])
            for k, _ in sorted_keys[: MAX_COOLDOWN_ENTRIES // 2]:
                self._cooldowns.pop(k, None)
        self._cooldowns[(session_key, int(ref_id))] = now_ts

    async def recall(
        self,
        query_text: str,
        *,
        persona_id: str = "",
        session_key: str = "",
        bot_name: str = "",
        user_name: str = "",
        owner_name: str = "",
        precomputed_query_vec: np.ndarray | bytes | Sequence[float] | None = None,
        max_items: int = 2,
        min_vector_similarity: float = 0.60,
        rng: random.Random | None = None,
        now: float | None = None,
    ) -> list[ReplyRefHit]:
        """Recall matching situational reply references via keyword + vector tracks.

        Args:
            query_text: Target message content (plus quoted snippet / focus).
            persona_id: Active persona ID; matches global (``""``) and this persona.
            session_key: Session key for per-session cooldown tracking.
            bot_name: Bot display name for ``{bot_name}`` rendering.
            user_name: Target user name for ``{user_name}`` rendering.
            owner_name: Owner display name for ``{owner_name}`` rendering.
            precomputed_query_vec: Optional already-computed query embedding
                (bytes blob, ndarray, or float sequence) reused from memory
                recall for zero extra embedding API calls.
            max_items: Maximum number of references to return (default 2).
            min_vector_similarity: Cosine similarity threshold for vector track
                (default 0.60).
            rng: Optional deterministic :class:`random.Random` for tests.
            now: Optional wall-clock timestamp override for cooldown checks.

        Returns:
            List of matched and rendered :class:`ReplyRefHit` instances.
        """
        if not self._table_available or max_items <= 0:
            return []
        q_clean = str(query_text or "").strip()
        if not q_clean and precomputed_query_vec is None:
            return []

        all_enabled = await self._get_enabled_refs()
        if not all_enabled:
            return []

        norm_pid = str(persona_id or "").strip()
        norm_sk = str(session_key or "").strip()
        now_ts = float(self._time_fn() if now is None else now)

        eligible: list[ReplyReference] = []
        for ref in all_enabled:
            if ref.persona_id and ref.persona_id != norm_pid:
                continue
            if norm_sk and ref.cooldown_seconds > 0:
                last_ts = self._cooldowns.get((norm_sk, ref.id))
                if last_ts is not None and (now_ts - last_ts) < ref.cooldown_seconds:
                    continue
            eligible.append(ref)

        if not eligible:
            return []

        # Track 1: Keyword fast path (0 ms)
        q_lower = q_clean.casefold()
        candidates: dict[int, tuple[ReplyReference, MatchSource, float]] = {}
        if q_lower:
            for ref in eligible:
                if any(kw.casefold() in q_lower for kw in ref.keywords if kw):
                    candidates[ref.id] = (ref, "keyword", 1.0)

        # Track 2: Semantic vector fallback (< 0.2 ms in-memory dot product)
        vector_eligible = {
            ref.id: ref
            for ref in eligible
            if ref.id not in candidates and ref.has_embedding
        }
        if vector_eligible:
            query_vec: np.ndarray | bytes | Sequence[float] | None = (
                precomputed_query_vec
            )
            if (
                query_vec is None
                and not candidates
                and q_clean
                and self._embedding_ready()
            ):
                assert self._embedding_client is not None
                try:
                    emb_res = await self._embedding_client.embed_one(
                        q_clean,
                        scene="embedding_kb",
                        text_type="query",
                    )
                    if emb_res is not None:
                        query_vec = emb_res.blob
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "On-demand query embedding failed for reply_refs recall.",
                        exc_info=True,
                    )

            if query_vec is not None:
                vec_hits = await self._vector_index.search(
                    query_vec,
                    top_k=max(max_items * 4, 8),
                    min_score=float(min_vector_similarity),
                    allowed_ids=vector_eligible.keys(),
                )
                for ref_id, score in vec_hits:
                    ref_obj = vector_eligible.get(ref_id)
                    if ref_obj is not None:
                        candidates[ref_id] = (ref_obj, "vector", float(score))

        if not candidates:
            return []

        # Sort: keyword > vector, persona > global, score desc, id asc
        ranked = sorted(
            candidates.values(),
            key=lambda item: (
                item[1] == "keyword",
                bool(item[0].persona_id),
                item[2],
                -item[0].id,
            ),
            reverse=True,
        )

        rand_src = rng if rng is not None else random
        selected: list[ReplyRefHit] = []
        for ref, source, score in ranked:
            if len(selected) >= max_items:
                break
            prob = ref.probability
            if prob <= 0.0:
                continue
            if prob < 1.0 and rand_src.random() >= prob:
                continue

            raw_variants = list(ref.variants)
            if len(raw_variants) > MAX_RENDERED_VARIANTS:
                sampled = rand_src.sample(raw_variants, MAX_RENDERED_VARIANTS)
            else:
                sampled = raw_variants
            rendered = tuple(
                r
                for v in sampled
                if (
                    r := render_variant(
                        v,
                        bot_name=bot_name,
                        user_name=user_name,
                        owner_name=owner_name,
                    ).strip()
                )
            )
            if not rendered:
                continue
            selected.append(
                ReplyRefHit(
                    ref=ref,
                    match_source=source,
                    score=score,
                    rendered_variants=rendered,
                )
            )
            if norm_sk and ref.cooldown_seconds > 0:
                self._record_cooldown(norm_sk, ref.id, now_ts)

        return selected
