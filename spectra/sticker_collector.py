"""Dual-track automatic sticker collector with four-layer anti-spam guardrails.

Track 1 (``auto_tool``): Active ``collect_sticker`` LLM tool when the bot genuinely
likes a sticker in the current chat.
Track 2 (``auto_popular``): Group social-consensus observation that promotes
repeatedly shared stickers after a single pure-text Jev ``noul`` check.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from spectra.config import StickerConfig
from spectra.db import Database
from spectra.jev import JevClient
from spectra.llm import ToolSpec
from spectra.model_transport import get_current_trace_id, model_call_scope
from spectra.stickers import (
    _FORMAT_MIME_EXT,
    AUTO_STICKER_SOURCES,
    StickerRecord,
    StickerStore,
    _compute_dhash64,
    normalize_identity_sha256,
)
from spectra.vision import find_cached_media_file

logger = logging.getLogger(__name__)

_MIN_ASPECT_RATIO = 0.33
_MAX_ASPECT_RATIO = 3.0
_JEV_REJECT_TTL_SECONDS = 30 * 86400
_SEQ_REF_RE = re.compile(r"^#?(\d{1,12})$")
_HEX_REF_RE = re.compile(r"^[0-9a-fA-F]{6,64}$")


@dataclass(slots=True, frozen=True)
class StickerCollectOutcome:
    """Structured outcome from :class:`StickerCollector` operations."""

    ok: bool
    status: str
    reason: str = ""
    sticker: StickerRecord | None = None
    sha256: str = ""
    evicted_ids: tuple[int, ...] = ()
    daily_used: int | None = None
    daily_limit: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "status": self.status,
            "reason": self.reason,
        }
        if self.sha256:
            payload["sha256"] = self.sha256
        if self.sticker is not None:
            payload["sticker_id"] = self.sticker.id
            payload["scope"] = self.sticker.scope
            payload["enabled"] = self.sticker.enabled
            payload["source"] = self.sticker.source
            payload["description"] = self.sticker.description
        if self.evicted_ids:
            payload["evicted_ids"] = list(self.evicted_ids)
        if self.daily_used is not None:
            payload["daily_used"] = self.daily_used
        if self.daily_limit is not None:
            payload["daily_limit"] = self.daily_limit
        return payload


def _inspect_candidate_image_sync(
    raw_bytes: bytes,
) -> tuple[str, bool, int, int, str]:
    """Validate raster image bytes and return ``(mime, is_animated, w, h, dhash)``."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        fmt = (img.format or "").upper()
        if fmt not in _FORMAT_MIME_EXT:
            raise ValueError(f"Unsupported image format: {fmt or 'unknown'}")
        mime, _ = _FORMAT_MIME_EXT[fmt]
        is_anim = bool(
            getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1
        )
        width, height = img.size
        dhash = "" if is_anim else _compute_dhash64(img)
    return mime, is_anim, int(width), int(height), dhash


def _find_cached_media_by_prefix_sync(
    cache_dir: Path | None, prefix: str
) -> tuple[str, Path, str] | None:
    """Resolve a 6..64-char hex SHA-256 prefix against ``cache_dir``."""
    if cache_dir is None or not cache_dir.is_dir():
        return None
    clean = (prefix or "").strip().lower()
    if not _HEX_REF_RE.fullmatch(clean):
        return None
    if len(clean) == 64:
        found = find_cached_media_file(cache_dir, clean)
        if found is not None:
            return clean, found[0], found[1]
        return None
    matches: list[tuple[str, Path, str]] = []
    for child in sorted(cache_dir.iterdir()):
        if not child.is_file():
            continue
        stem = child.stem.lower()
        if len(stem) == 64 and stem.startswith(clean):
            found = find_cached_media_file(cache_dir, stem)
            if found is not None:
                matches.append((stem, found[0], found[1]))
                if len(matches) > 1:
                    return None
    return matches[0] if len(matches) == 1 else None


class StickerCollector:
    """Dual-track automatic sticker collection engine with anti-spam guardrails."""

    def __init__(
        self,
        sticker_store: StickerStore,
        *,
        db: Database | None = None,
        config_getter: Callable[[], StickerConfig] | None = None,
        jev_client_getter: Callable[[], JevClient | None] | None = None,
        media_cache_dir: Path | None = None,
        message_store: Any = None,
        persona_style_getter: Callable[[str | None, str], Awaitable[str]]
        | Callable[[str | None, str], str]
        | None = None,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self._store = sticker_store
        self._db = db if db is not None else getattr(sticker_store, "_db", None)
        self._config_getter = config_getter
        self._jev_client_getter = jev_client_getter
        self._media_cache_dir = media_cache_dir
        self._message_store = message_store
        self._persona_style_getter = persona_style_getter
        self._time_fn = time_fn
        self._last_collect_ts: dict[str, float] = {}
        self._inflight_shas: set[str] = set()

    @property
    def config(self) -> StickerConfig:
        if self._config_getter is not None:
            return self._config_getter()
        return self._store._config

    @property
    def media_cache_dir(self) -> Path | None:
        return self._media_cache_dir

    def _resolve_scope(self, group_id: str | None) -> str:
        if self.config.auto_collect_scope == "group" and group_id:
            return f"group:{group_id}"
        return "global"

    def _check_category_gate(
        self, *, kind: str = "", category: str = ""
    ) -> tuple[bool, str]:
        """Gate 1: enforce OneBot sticker signal or allowed Vision category."""
        kind_norm = (kind or "").strip().lower()
        cat_norm = (category or "").strip().lower()
        if cat_norm == "nsfw" or kind_norm == "nsfw":
            return False, "rejected_nsfw"
        if cat_norm == "other":
            return False, "rejected_other"
        if cat_norm == "meme" or kind_norm == "meme":
            if self.config.auto_collect_allow_meme:
                return True, ""
            return False, "rejected_meme_disabled"
        if cat_norm == "sticker" or kind_norm in {"sticker", "mface"}:
            return True, ""
        return False, "rejected_not_sticker"

    def _check_cooldown(self, track: str, scope_key: str, now_ts: float) -> bool:
        cd = max(0, int(self.config.auto_collect_cooldown_seconds))
        if cd <= 0:
            return False
        key = f"{track}:{scope_key}"
        last_ts = self._last_collect_ts.get(key)
        return last_ts is not None and (now_ts - last_ts) < cd

    def _mark_cooldown(self, track: str, scope_key: str, now_ts: float) -> None:
        key = f"{track}:{scope_key}"
        self._last_collect_ts[key] = now_ts
        if len(self._last_collect_ts) > 512:
            oldest_key = min(
                self._last_collect_ts, key=self._last_collect_ts.__getitem__
            )
            self._last_collect_ts.pop(oldest_key, None)

    async def _check_daily_limit(self, now_ts: float) -> tuple[bool, int, int]:
        """Return ``(reached, used_today, daily_limit)`` for shared quota."""
        limit = max(0, int(self.config.auto_collect_daily_limit))
        if limit <= 0:
            return False, 0, 0
        used = await self._store.count_auto_collected_today(now=now_ts)
        return used >= limit, used, limit

    @staticmethod
    def _build_daily_limit_outcome(
        used: int,
        limit: int,
        *,
        sha256: str = "",
    ) -> StickerCollectOutcome:
        return StickerCollectOutcome(
            ok=False,
            status="daily_limit_reached",
            reason=f"今日自动新增表情包已达上限（{used}/{limit}），今天不再新增",
            sha256=sha256,
            daily_used=used,
            daily_limit=limit,
        )

    async def _validate_bytes_and_dedup(
        self,
        raw_bytes: bytes,
        *,
        scope: str,
        now_ts: int,
        identity_sha256: str | None = None,
    ) -> tuple[str | None, str, str]:
        """Run Gates 2 & 3 on raw bytes. Returns ``(error_status, sha256, dhash)``."""
        max_bytes = max(1, int(self.config.auto_collect_max_bytes))
        if not raw_bytes or len(raw_bytes) > max_bytes:
            return "rejected_size", "", ""
        digest = (
            normalize_identity_sha256(identity_sha256)
            or hashlib.sha256(raw_bytes).hexdigest()
        )
        try:
            _mime, is_anim, width, height, dhash = await asyncio.to_thread(
                _inspect_candidate_image_sync, raw_bytes
            )
        except Exception:
            return "rejected_invalid_image", digest, ""

        if not is_anim:
            if width <= 0 or height <= 0:
                return "rejected_invalid_image", digest, dhash
            ratio = width / height
            if ratio < _MIN_ASPECT_RATIO or ratio > _MAX_ASPECT_RATIO:
                return "rejected_aspect_ratio", digest, dhash

        if await self._store.is_rejected_candidate(digest, dhash, now=now_ts):
            return "rejected_blacklisted", digest, dhash
        if await self._store.has_sticker_candidate(digest, dhash, scope=scope):
            return "duplicate", digest, dhash
        return None, digest, dhash

    async def _lookup_image_cache(self, sha256: str) -> tuple[str, str, str]:
        """Return ``(caption, category, ocr_text)`` from ``image_cache`` if present."""
        if self._db is None or not sha256:
            return "", "", ""
        try:
            row = await self._db.fetchone(
                "SELECT caption, category, ocr_text FROM image_cache WHERE sha256 = ?",
                (sha256.lower(),),
            )
        except Exception:
            return "", "", ""
        if row is None:
            return "", "", ""
        return (
            str(row["caption"] or "").strip(),
            str(row["category"] or "").strip().lower(),
            str(row["ocr_text"] or "").strip(),
        )

    async def _get_persona_style(self, group_id: str | None, user_id: str) -> str:
        getter = self._persona_style_getter
        if getter is None:
            return ""
        try:
            res = getter(group_id, user_id)
            if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                res = await res
            return str(res or "").strip()[:300]
        except Exception:
            return ""

    async def collect_bytes(
        self,
        raw_bytes: bytes,
        *,
        source: str,
        group_id: str | None = None,
        kind: str = "",
        category: str = "",
        caption: str = "",
        ocr_text: str = "",
        hint: str = "",
        now: int | None = None,
        identity_sha256: str | None = None,
    ) -> StickerCollectOutcome:
        """Validate all four guardrails and ingest bytes into ``StickerStore``."""
        ok_cat, cat_err = self._check_category_gate(kind=kind, category=category)
        if not ok_cat:
            return StickerCollectOutcome(
                ok=False,
                status=cat_err,
                reason=f"类别不符合自动收藏条件（{cat_err}）",
            )

        now_ts = int(now if now is not None else self._time_fn())
        if source in AUTO_STICKER_SOURCES:
            reached, used, limit = await self._check_daily_limit(float(now_ts))
            if reached:
                logger.info(
                    "Sticker auto-collect blocked by daily_limit_reached "
                    "(track=%s, group=%s, used=%d, limit=%d)",
                    source,
                    group_id or "",
                    used,
                    limit,
                )
                return self._build_daily_limit_outcome(used, limit)

        scope = self._resolve_scope(group_id)
        err, digest, dhash = await self._validate_bytes_and_dedup(
            raw_bytes,
            scope=scope,
            now_ts=now_ts,
            identity_sha256=identity_sha256,
        )
        if err is not None:
            return StickerCollectOutcome(
                ok=False,
                status=err,
                reason=f"未通过防垃圾/去重门禁（{err}）",
                sha256=digest,
            )

        enabled = not bool(self.config.auto_collect_require_review)
        hint_parts = [p.strip() for p in (caption, ocr_text, hint) if p and p.strip()]
        merged_hint = " / ".join(dict.fromkeys(hint_parts))
        daily_limit = max(0, int(self.config.auto_collect_daily_limit))
        rec, status = await self._store.add_sticker_bytes(
            raw_bytes,
            scope=scope,
            source=source,
            ocr_text=ocr_text or None,
            hint=merged_hint,
            use_vlm=True,
            trusted=False,
            enabled=enabled,
            now=now_ts,
            group_id=group_id,
            daily_limit=daily_limit,
            identity_sha256=digest,
        )
        if status == "daily_limit_reached":
            used_now = await self._store.count_auto_collected_today(now=float(now_ts))
            logger.info(
                "Sticker auto-collect blocked by daily_limit_reached "
                "(atomic_recheck, track=%s, group=%s, sha256=%s, used=%d, limit=%d)",
                source,
                group_id or "",
                digest[:12],
                used_now,
                daily_limit,
            )
            return self._build_daily_limit_outcome(used_now, daily_limit, sha256=digest)
        if status == "rejected":
            await self._store.record_rejected_candidate(
                digest,
                dhash=dhash,
                reason="vlm_rejected",
                expires_at=now_ts + _JEV_REJECT_TTL_SECONDS,
                now=now_ts,
            )
            return StickerCollectOutcome(
                ok=False,
                status="vlm_rejected",
                reason="视觉审核判定该图片不适合作为表情包",
                sha256=digest,
            )
        if status != "added" or rec is None:
            return StickerCollectOutcome(
                ok=False,
                status=status,
                reason=f"未能入库（{status}）",
                sha256=digest,
            )

        try:
            self._store.start_prewarm_task()
        except Exception:
            logger.debug("Prewarm task trigger skipped.", exc_info=True)
        evicted = await self._store.evict_auto_stickers_if_needed(now=now_ts)
        return StickerCollectOutcome(
            ok=True,
            status="added",
            reason="已收藏到表情库",
            sticker=rec,
            sha256=digest,
            evicted_ids=tuple(evicted),
        )

    async def _resolve_media_ref(
        self,
        media_ref: str,
        *,
        group_id: str | None,
        user_id: str,
    ) -> tuple[str, dict[str, Any]] | None:
        """Resolve ``media_ref`` (``#seq``, ``sha256`` prefix, or latest media)."""
        ref = (media_ref or "").strip()
        recent_rows: list[Any] = []
        if self._message_store is not None:
            try:
                if group_id is not None:
                    recent_rows = await self._message_store.get_group_messages(
                        group_id, limit=30
                    )
                else:
                    recent_rows = await self._message_store.get_private_messages(
                        user_id, limit=30
                    )
            except Exception:
                recent_rows = []

        # 1. Explicit #seq or integer group_seq lookup.
        seq_match = _SEQ_REF_RE.fullmatch(ref)
        if seq_match is not None:
            target_seq = int(seq_match.group(1))
            for row in reversed(recent_rows):
                if getattr(row, "group_seq", None) == target_seq:
                    media_list = getattr(row, "media", None) or ()
                    for item in media_list:
                        if (
                            isinstance(item, Mapping)
                            and str(item.get("sha256") or "").strip()
                        ):
                            return str(item["sha256"]).strip().lower(), dict(item)
            if ref.startswith("#") or not _HEX_REF_RE.fullmatch(ref):
                return None

        # 2. Hex sha256 prefix lookup in current chat's recent messages.
        # Only fall back to flat media_cache_dir scan when message_store is not mounted
        # (standalone unit-test mode), preventing cross-session cache leakage.
        if ref and _HEX_REF_RE.fullmatch(ref):
            ref_lower = ref.lower()
            for row in reversed(recent_rows):
                for item in getattr(row, "media", None) or ():
                    if not isinstance(item, Mapping):
                        continue
                    sha = str(item.get("sha256") or "").strip().lower()
                    if sha and sha.startswith(ref_lower):
                        return sha, dict(item)
            if self._message_store is None:
                found = await asyncio.to_thread(
                    _find_cached_media_by_prefix_sync,
                    self._media_cache_dir,
                    ref_lower,
                )
                if found is not None:
                    sha, _path, mime = found
                    cap, cat, ocr = await self._lookup_image_cache(sha)
                    return sha, {
                        "sha256": sha,
                        "kind": "sticker" if cat == "sticker" else (cat or ""),
                        "category": cat,
                        "caption": cap,
                        "ocr_text": ocr,
                        "mime_type": mime,
                    }
            return None

        # 3. Empty ref -> fallback to the most recent media item in the chat.
        if not ref:
            for row in reversed(recent_rows):
                for item in reversed(getattr(row, "media", None) or ()):
                    if (
                        isinstance(item, Mapping)
                        and str(item.get("sha256") or "").strip()
                    ):
                        return str(item["sha256"]).strip().lower(), dict(item)
        return None

    async def collect_by_tool(
        self,
        *,
        media_ref: str = "",
        reason: str = "",
        group_id: str | None = None,
        user_id: str = "",
        now: int | None = None,
    ) -> StickerCollectOutcome:
        """Track 1: Active heartbeat collection invoked via ``collect_sticker`` tool."""
        if not self.config.enabled or not self.config.allow_collect_tool:
            return StickerCollectOutcome(
                ok=False, status="disabled", reason="主动收藏表情包功能未开启"
            )
        now_f = float(now if now is not None else self._time_fn())
        now_ts = int(now_f)
        scope_key = (
            f"group:{group_id}" if group_id is not None else f"private:{user_id}"
        )
        reached, used, limit = await self._check_daily_limit(now_f)
        if reached:
            logger.info(
                "Sticker auto-collect blocked by daily_limit_reached "
                "(track=auto_tool, scope=%s, used=%d, limit=%d)",
                scope_key,
                used,
                limit,
            )
            return self._build_daily_limit_outcome(used, limit)
        if self._check_cooldown("tool", scope_key, now_f):
            return StickerCollectOutcome(
                ok=False, status="cooldown", reason="刚刚才收藏过表情包，先冷静一会儿"
            )

        resolved = await self._resolve_media_ref(
            media_ref, group_id=group_id, user_id=user_id
        )
        if resolved is None:
            return StickerCollectOutcome(
                ok=False,
                status="not_found",
                reason="未在最近消息或本地缓存中找到对应的表情包",
            )
        sha, item = resolved
        cached = await asyncio.to_thread(
            find_cached_media_file, self._media_cache_dir, sha
        )
        if cached is None:
            return StickerCollectOutcome(
                ok=False,
                status="media_missing",
                reason="该表情包的本地缓存文件已不存在",
                sha256=sha,
            )
        media_path, _mime = cached
        try:
            raw_bytes = await asyncio.to_thread(media_path.read_bytes)
        except OSError:
            return StickerCollectOutcome(
                ok=False,
                status="media_unreadable",
                reason="读取本地缓存图片失败",
                sha256=sha,
            )

        cap_db, cat_db, ocr_db = await self._lookup_image_cache(sha)
        kind = str(item.get("kind") or "").strip().lower()
        category = str(item.get("category") or cat_db or "").strip().lower()
        caption = str(item.get("caption") or cap_db or "").strip()
        ocr_text = str(item.get("ocr_text") or ocr_db or "").strip()

        active_tid = get_current_trace_id()
        scope_cm = (
            nullcontext()
            if active_tid
            else model_call_scope(
                trace_id=f"sticker_collect:{group_id or user_id or 'global'}:{sha[:8]}",
                session_key=scope_key,
            )
        )
        with scope_cm:
            outcome = await self.collect_bytes(
                raw_bytes,
                source="auto_tool",
                group_id=group_id,
                kind=kind,
                category=category,
                caption=caption,
                ocr_text=ocr_text,
                hint=reason,
                now=now_ts,
                identity_sha256=sha,
            )
        if outcome.ok:
            self._mark_cooldown("tool", scope_key, now_f)
        return outcome

    def _touch_cached_media_sync(self, sha256: str) -> None:
        cached = find_cached_media_file(self._media_cache_dir, sha256)
        if cached is not None:
            try:
                os.utime(cached[0], None)
            except OSError:
                pass

    async def observe_inbound_sticker(
        self,
        *,
        group_id: str,
        speaker_id: str,
        sha256: str,
        kind: str = "",
        category: str = "",
        caption: str = "",
        ocr_text: str = "",
        now: int | None = None,
    ) -> StickerCollectOutcome:
        """Track 2: Observe an inbound group sticker and promote on social consensus."""
        cfg = self.config
        if not cfg.enabled:
            return StickerCollectOutcome(ok=False, status="disabled")
        gid = str(group_id or "").strip()
        uid = str(speaker_id or "").strip()
        digest = (sha256 or "").strip().lower()
        if not gid or not uid or len(digest) != 64:
            return StickerCollectOutcome(ok=False, status="invalid_input")

        ok_cat, cat_err = self._check_category_gate(kind=kind, category=category)
        if not ok_cat:
            return StickerCollectOutcome(ok=False, status=cat_err, sha256=digest)

        now_f = float(now if now is not None else self._time_fn())
        now_ts = int(now_f)
        (
            local_speakers,
            local_seen,
            local_promoted,
        ) = await self._store.record_sticker_observation(gid, digest, uid, now=now_ts)
        if self._media_cache_dir is not None:
            await asyncio.to_thread(self._touch_cached_media_sync, digest)

        if not cfg.auto_collect_popular_enabled:
            return StickerCollectOutcome(
                ok=False, status="popular_disabled", sha256=digest
            )

        if local_promoted:
            return StickerCollectOutcome(
                ok=False, status="already_promoted", sha256=digest
            )

        is_global_scope = cfg.auto_collect_scope == "global"
        if is_global_scope:
            (
                speakers_cnt,
                seen_cnt,
                global_promoted,
            ) = await self._store.get_observation_stats(digest, group_id=None)
        else:
            speakers_cnt, seen_cnt, global_promoted = (
                local_speakers,
                local_seen,
                local_promoted,
            )

        min_speakers = max(1, int(cfg.auto_collect_popular_min_speakers))
        min_count = max(1, int(cfg.auto_collect_popular_min_count))
        if speakers_cnt < min_speakers or seen_cnt < min_count:
            return StickerCollectOutcome(ok=False, status="observed", sha256=digest)

        if digest in self._inflight_shas:
            return StickerCollectOutcome(ok=False, status="inflight", sha256=digest)
        self._inflight_shas.add(digest)
        try:
            scope = self._resolve_scope(gid)
            if await self._store.is_rejected_candidate(digest, now=now_ts):
                return StickerCollectOutcome(
                    ok=False, status="rejected_blacklisted", sha256=digest
                )
            if await self._store.has_sticker_candidate(digest, scope=scope):
                await self._store.mark_observation_promoted(gid, digest, now=now_ts)
                return StickerCollectOutcome(
                    ok=False, status="duplicate", sha256=digest
                )
            if global_promoted:
                await self._store.mark_observation_promoted(gid, digest, now=now_ts)
                return StickerCollectOutcome(
                    ok=False, status="already_promoted", sha256=digest
                )

            reached, used, limit = await self._check_daily_limit(now_f)
            if reached:
                logger.info(
                    "Sticker auto-collect blocked by daily_limit_reached "
                    "(track=auto_popular, group=%s, sha256=%s, used=%d, limit=%d)",
                    gid,
                    digest[:12],
                    used,
                    limit,
                )
                return self._build_daily_limit_outcome(used, limit, sha256=digest)
            if self._check_cooldown("popular", f"group:{gid}", now_f):
                return StickerCollectOutcome(ok=False, status="cooldown", sha256=digest)

            cached = await asyncio.to_thread(
                find_cached_media_file, self._media_cache_dir, digest
            )
            if cached is None:
                return StickerCollectOutcome(
                    ok=False, status="media_missing", sha256=digest
                )
            try:
                raw_bytes = await asyncio.to_thread(cached[0].read_bytes)
            except OSError:
                return StickerCollectOutcome(
                    ok=False, status="media_unreadable", sha256=digest
                )

            pre_err, actual_sha, dhash = await self._validate_bytes_and_dedup(
                raw_bytes,
                scope=scope,
                now_ts=now_ts,
                identity_sha256=digest,
            )
            if pre_err is not None:
                if pre_err == "duplicate":
                    await self._store.mark_observation_promoted(gid, digest, now=now_ts)
                return StickerCollectOutcome(
                    ok=False, status=pre_err, sha256=actual_sha or digest
                )

            jev_client = (
                self._jev_client_getter()
                if self._jev_client_getter is not None
                else None
            )
            if jev_client is None or not jev_client.is_configured:
                return StickerCollectOutcome(
                    ok=False, status="jev_unavailable", sha256=digest
                )

            cap_db, cat_db, ocr_db = await self._lookup_image_cache(digest)
            eff_cap = (caption or cap_db or "").strip()
            eff_ocr = (ocr_text or ocr_db or "").strip()
            eff_cat = (category or cat_db or "sticker").strip().lower()
            persona_style = await self._get_persona_style(gid, uid)

            with model_call_scope(
                trace_id=f"sticker_collect:{gid}:{digest[:8]}",
                session_key=f"group:{gid}",
            ):
                verdict = await jev_client.evaluate_sticker_collect(
                    caption=eff_cap,
                    ocr_text=eff_ocr,
                    category=eff_cat,
                    persona_style=persona_style,
                    speaker_count=speakers_cnt,
                    seen_count=seen_cnt,
                )
                if verdict.degraded:
                    return StickerCollectOutcome(
                        ok=False, status="jev_degraded", sha256=digest
                    )
                if not verdict.should_collect:
                    await self._store.record_rejected_candidate(
                        digest,
                        dhash=dhash,
                        reason="jev_rejected",
                        expires_at=now_ts + _JEV_REJECT_TTL_SECONDS,
                        now=now_ts,
                    )
                    await self._store.mark_observation_promoted(gid, digest, now=now_ts)
                    return StickerCollectOutcome(
                        ok=False,
                        status="jev_rejected",
                        reason="Jev 评估不值得收藏",
                        sha256=digest,
                    )

                outcome = await self.collect_bytes(
                    raw_bytes,
                    source="auto_popular",
                    group_id=gid,
                    kind=kind,
                    category=eff_cat,
                    caption=eff_cap,
                    ocr_text=eff_ocr,
                    now=now_ts,
                    identity_sha256=digest,
                )
            if outcome.status != "daily_limit_reached":
                if is_global_scope:
                    await self._store.mark_observation_promoted_all(digest, now=now_ts)
                else:
                    await self._store.mark_observation_promoted(gid, digest, now=now_ts)
            if outcome.ok:
                self._mark_cooldown("popular", f"group:{gid}", now_f)
            return outcome
        finally:
            self._inflight_shas.discard(digest)


def build_collect_sticker_tool_impl(
    sticker_store: StickerStore,
    *,
    group_id: str | None,
    user_id: str,
    collector: StickerCollector | None = None,
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> ToolSpec:
    """Build the Speaker ``collect_sticker`` :class:`ToolSpec` with per-turn limit."""
    _ = sticker_store
    turn_calls = 0

    async def _collect_sticker(
        media_ref: Any = "",
        reason: Any = "",
        description: Any = "",
        **_ignored: Any,
    ) -> str:
        nonlocal turn_calls
        if collector is None:
            payload = {"ok": False, "error": "表情包收集器暂未初始化。"}
            if on_result is not None:
                on_result(payload)
            return json.dumps(payload, ensure_ascii=False)

        if turn_calls >= 1:
            payload = {
                "ok": False,
                "status": "turn_limit",
                "error": "本轮最多只能收藏 1 张表情包。",
            }
            if on_result is not None:
                on_result(payload)
            return json.dumps(payload, ensure_ascii=False)

        ref_str = str(media_ref or "").strip()
        reason_str = str(reason or description or "").strip()
        outcome = await collector.collect_by_tool(
            media_ref=ref_str,
            reason=reason_str,
            group_id=group_id,
            user_id=user_id,
        )
        if outcome.ok:
            turn_calls += 1
        payload = outcome.to_dict()
        if not outcome.ok and outcome.reason:
            payload["error"] = outcome.reason
        if on_result is not None:
            on_result(payload)
        return json.dumps(payload, ensure_ascii=False)

    return ToolSpec(
        name="collect_sticker",
        description=(
            "将当前聊天里刚看到、真正戳中你笑点或很贴合人设的表情包收藏进本地表情库。"
            "仅在真心喜欢时偶尔顺手收藏，每轮最多 1 次，勿收藏普通截图或照片。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "media_ref": {
                    "type": "string",
                    "description": (
                        "目标表情包的引用：可填群消息序号（如 '#42' 或 '42'）、"
                        "图片 sha256 前缀，或留空以自动匹配最近一条带表情的消息。"
                    ),
                },
                "reason": {
                    "type": "string",
                    "description": "简短说明你喜欢这张表情包的原因或适用场景。",
                },
            },
            "required": [],
        },
        handler=_collect_sticker,
    )
