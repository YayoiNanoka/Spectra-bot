"""Sticker library, VLM tagging, pack importer, inline query parser, and recall."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx
from PIL import Image, ImageOps

from spectra.config import DEFAULT_STICKER_TAGGING_PROMPT, StickerConfig
from spectra.db import Database
from spectra.embedding import (
    EmbeddingClient,
    EmbeddingResult,
    cosine_similarity,
    unpack_vector,
)
from spectra.jev import JevClient
from spectra.llm import ToolSpec
from spectra.model_transport import get_current_trace_id, model_call_scope
from spectra.vision import ImageCaptioner

logger = logging.getLogger(__name__)

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE stickers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sha256 TEXT NOT NULL,
        dhash TEXT NOT NULL DEFAULT '',
        scope TEXT NOT NULL DEFAULT 'global',
        enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
        pack_id TEXT NOT NULL DEFAULT '',
        category TEXT NOT NULL DEFAULT '',
        file_path TEXT NOT NULL,
        mime_type TEXT NOT NULL DEFAULT 'image/png',
        is_animated INTEGER NOT NULL DEFAULT 0 CHECK (is_animated IN (0, 1)),
        source TEXT NOT NULL DEFAULT 'manual',
        qq_res_id TEXT NOT NULL DEFAULT '',
        qq_md5 TEXT NOT NULL DEFAULT '',
        description TEXT NOT NULL DEFAULT '',
        emotion_tags TEXT NOT NULL DEFAULT '[]',
        usage_scenarios TEXT NOT NULL DEFAULT '[]',
        ocr_text TEXT NOT NULL DEFAULT '',
        embedding BLOB,
        embedding_model TEXT NOT NULL DEFAULT '',
        use_count INTEGER NOT NULL DEFAULT 0,
        last_used_at INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        UNIQUE (sha256, scope)
    );
    CREATE INDEX idx_stickers_scope_enabled ON stickers(scope, enabled);
    CREATE INDEX idx_stickers_category ON stickers(category);
    """,
    """
    ALTER TABLE stickers
        ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1));
    CREATE INDEX IF NOT EXISTS idx_stickers_source_pinned ON stickers(source, pinned);
    CREATE TABLE IF NOT EXISTS sticker_observations (
        group_id TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        speakers_json TEXT NOT NULL DEFAULT '[]',
        seen_count INTEGER NOT NULL DEFAULT 1,
        first_seen_at INTEGER NOT NULL,
        last_seen_at INTEGER NOT NULL,
        promoted_at INTEGER,
        PRIMARY KEY (group_id, sha256)
    );
    CREATE TABLE IF NOT EXISTS sticker_rejected (
        sha256 TEXT PRIMARY KEY,
        dhash TEXT NOT NULL DEFAULT '',
        reason TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS idx_sticker_rejected_expires
        ON sticker_rejected(expires_at);
    """,
    """
    CREATE TABLE IF NOT EXISTS sticker_auto_collect_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sha256 TEXT NOT NULL,
        source TEXT NOT NULL,
        group_id TEXT NOT NULL DEFAULT '',
        created_at REAL NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_sticker_auto_collect_log_created_at
        ON sticker_auto_collect_log(created_at);
    INSERT INTO sticker_auto_collect_log (sha256, source, group_id, created_at)
    SELECT
        s.sha256,
        s.source,
        CASE
            WHEN s.scope LIKE 'group:%' THEN substr(s.scope, 7)
            ELSE ''
        END,
        CAST(s.created_at AS REAL)
    FROM stickers s
    WHERE s.source IN ('auto_tool', 'auto_popular')
      AND NOT EXISTS (
          SELECT 1
          FROM sticker_auto_collect_log l
          WHERE l.sha256 = s.sha256
            AND l.source = s.source
            AND l.created_at = CAST(s.created_at AS REAL)
      );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_sticker_obs_sha256
        ON sticker_observations(sha256);
    CREATE INDEX IF NOT EXISTS idx_sticker_obs_last_seen
        ON sticker_observations(last_seen_at);
    """,
)

_IMAGE_EXTS = frozenset({".gif", ".png", ".jpg", ".jpeg", ".webp"})
_FORMAT_MIME_EXT = {
    "GIF": ("image/gif", ".gif"),
    "PNG": ("image/png", ".png"),
    "WEBP": ("image/webp", ".webp"),
    "JPEG": ("image/jpeg", ".jpg"),
    "JPG": ("image/jpeg", ".jpg"),
}
_CODE_SPAN_RE = re.compile(r"```[\s\S]*?```|`[^`\r\n]*`")
_STICKER_DELIM = r"(?:&&|＆＆)"
_SINGLE_STICKER_MARKER_RE = re.compile(
    rf"{_STICKER_DELIM}([^&＆\r\n]{{1,60}}){_STICKER_DELIM}"
)
_LINE_TRAILING_MARKERS_RE = re.compile(
    rf"(?:[ \t]*{_STICKER_DELIM}[^&＆\r\n]{{1,60}}{_STICKER_DELIM}"
    r"[ \t]*[。！？!?.~～…]*)+[ \t]*$"
)
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_+#.-]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_DEFAULT_REEMBED_BATCH_SIZE = 10
_DEFAULT_REEMBED_CONCURRENCY = 2
STICKER_FULL_JEV_THRESHOLD = 48
STICKER_EMBEDDING_VERSION = "sticker-v2"
_PENDING_LEASE_PREFIX = "__pending__:"
_DEFAULT_EMBED_LEASE_TTL_SEC = 180
PREVIEW_VERSION = 2
_PREVIEW_DIR_NAME = ".thumbs"
_PREVIEW_MAX_SIDE = 200
_PREVIEW_MAX_FRAMES = 36
_PREVIEW_MIN_FRAME_MS = 20
_PREVIEW_ANIM_QUALITY = 60
_PREVIEW_ANIM_METHOD = 2
_PREVIEW_STATIC_QUALITY = 78
_PREVIEW_PASSTHROUGH_MAX_BYTES = 40 * 1024
_PREVIEW_PASSTHROUGH_MAX_SIDE = 400
_SAFE_SHA256_RE = re.compile(r"^[0-9a-fA-F]{8,128}$")
_STRICT_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_OBS_GC_INTERVAL_SECONDS = 6 * 3600
_OBS_RETENTION_SECONDS = 30 * 86400
_OBS_SPEAKER_CAP = 64


def normalize_identity_sha256(identity_sha256: str | None) -> str | None:
    """Return normalized lowercase 64-hex SHA-256 if valid, else ``None``."""
    raw = str(identity_sha256 or "").strip()
    if raw and _STRICT_SHA256_RE.fullmatch(raw):
        return raw.lower()
    return None


_PREVIEW_LOCKS_GUARD = threading.Lock()
_PREVIEW_LOCKS: dict[str, threading.Lock] = {}
_SELECT_COLS_LEGACY = (
    "id, sha256, dhash, scope, enabled, pack_id, category, file_path, mime_type, "
    "is_animated, source, qq_res_id, qq_md5, description, emotion_tags, "
    "usage_scenarios, ocr_text, embedding, embedding_model, use_count, "
    "last_used_at, created_at, updated_at"
)
_SELECT_COLS = f"{_SELECT_COLS_LEGACY}, pinned"
AUTO_STICKER_SOURCES: frozenset[str] = frozenset({"auto_tool", "auto_popular"})
MANUAL_STICKER_SOURCES: frozenset[str] = frozenset(
    {"manual", "meme_pack", "qq_favorite"}
)
_DEFAULT_TIMEZONE_NAME = "Asia/Shanghai"


def _resolve_tz(tz_name: str | None) -> ZoneInfo:
    cleaned = (tz_name or "").strip() or _DEFAULT_TIMEZONE_NAME
    try:
        return ZoneInfo(cleaned)
    except Exception:
        return ZoneInfo(_DEFAULT_TIMEZONE_NAME)


def _local_day_bounds(now_ts: float, tz: ZoneInfo) -> tuple[float, float]:
    """Return ``[start_ts, next_day_start_ts)`` for the local calendar day."""
    local_dt = datetime.fromtimestamp(float(now_ts), tz=tz)
    start_dt = local_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    end_dt = start_dt + timedelta(days=1)
    return start_dt.timestamp(), end_dt.timestamp()


def _dumps_list(items: Sequence[str]) -> str:
    return json.dumps(list(items), ensure_ascii=False)


def _join_searchable(
    description: str,
    emotion_tags: Sequence[str],
    usage_scenarios: Sequence[str],
    ocr_text: str,
    category: str,
) -> str:
    parts = (
        description,
        " ".join(emotion_tags),
        " ".join(usage_scenarios),
        ocr_text,
        category,
    )
    return " ".join(p.strip() for p in parts if p and p.strip())


def _join_retrieval_text(
    description: str,
    emotion_tags: Sequence[str],
    usage_scenarios: Sequence[str],
    ocr_text: str,
) -> str:
    """Build focused vector-retrieval text (action/scene + tags + scenarios + OCR)."""
    parts = (
        description,
        " ".join(emotion_tags),
        " ".join(usage_scenarios),
        ocr_text,
    )
    return " ".join(p.strip() for p in parts if p and p.strip())


def build_sticker_retrieval_text(rec: StickerRecord) -> str:
    """Pure derived retrieval text for sticker embedding and recall scoring."""
    return _join_retrieval_text(
        rec.description,
        rec.emotion_tags,
        rec.usage_scenarios,
        rec.ocr_text,
    )


_EDITABLE_METADATA_KEYS: frozenset[str] = frozenset(
    {"description", "category", "ocr_text", "emotion_tags", "usage_scenarios"}
)


def compute_sticker_metadata_revision(rec: StickerRecord) -> str:
    """Compute a deterministic 16-hex SHA-256 revision from editable metadata fields.

    Intentionally excludes ``updated_at``, ``use_count``, ``last_used_at``,
    ``enabled``, and ``embedding`` so routine sends (``record_used``) or
    enable/disable toggles never cause false optimistic-lock conflicts.
    """
    canonical = json.dumps(
        {
            "description": rec.description,
            "category": rec.category,
            "ocr_text": rec.ocr_text,
            "emotion_tags": list(rec.emotion_tags),
            "usage_scenarios": list(rec.usage_scenarios),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def sticker_embedding_model_tag(base_model_tag: str) -> str:
    """Append the ``:sticker-v2`` version suffix to a base embedding model tag."""
    tag = (base_model_tag or "").strip()
    if not tag:
        return ""
    suffix = f":{STICKER_EMBEDDING_VERSION}"
    return tag if tag.endswith(suffix) else f"{tag}{suffix}"


def _make_pending_lease_tag(
    now_ts: int, ttl_sec: int = _DEFAULT_EMBED_LEASE_TTL_SEC
) -> str:
    """Build a unique time-bounded lease tag stored in ``embedding_model``."""
    return (
        f"{_PENDING_LEASE_PREFIX}{uuid.uuid4().hex[:12]}:"
        f"{int(now_ts) + max(1, int(ttl_sec))}"
    )


def _is_active_pending_lease(embedding_model: str | None, now_ts: int) -> bool:
    """Return True if ``embedding_model`` holds an unexpired foreground lease."""
    raw = str(embedding_model or "").strip()
    if not raw.startswith(_PENDING_LEASE_PREFIX):
        return False
    parts = raw.split(":")
    if len(parts) != 3:
        return False
    try:
        expire_ts = int(parts[2])
    except ValueError:
        return False
    return int(now_ts) < expire_ts


@dataclass(slots=True, frozen=True)
class StickerRecord:
    """Persisted sticker metadata and optional float32 embedding."""

    id: int
    sha256: str
    dhash: str
    scope: str
    enabled: bool
    pack_id: str
    category: str
    file_path: str
    mime_type: str
    is_animated: bool
    source: str
    qq_res_id: str
    qq_md5: str
    description: str
    emotion_tags: tuple[str, ...]
    usage_scenarios: tuple[str, ...]
    ocr_text: str
    embedding: bytes | None
    embedding_model: str
    use_count: int
    last_used_at: int
    created_at: int
    updated_at: int
    pinned: bool = False

    @property
    def searchable_text(self) -> str:
        return _join_searchable(
            self.description,
            self.emotion_tags,
            self.usage_scenarios,
            self.ocr_text,
            self.category,
        )

    def to_jev_candidate(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "emotion_tags": list(self.emotion_tags),
            "usage_scenarios": list(self.usage_scenarios),
            "ocr_text": self.ocr_text,
            "category": self.category,
        }


@dataclass(slots=True, frozen=True)
class StickerSearchHit:
    """Scored recall candidate returned by :meth:`StickerStore.search_stickers`."""

    record: StickerRecord
    score: float
    raw_score: float
    cooldown_factor: float


@dataclass(slots=True, frozen=True)
class StickerSyncResult:
    """Summary counters returned by pack import or QQ favorite sync."""

    total: int = 0
    added: int = 0
    skipped: int = 0
    rejected: int = 0
    failed: int = 0


def _parse_str_tuple(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return ()
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        return ()
    return tuple(dict.fromkeys(s for x in raw if (s := str(x).strip())))


def _row_to_record(row: Any) -> StickerRecord:
    raw_emb = row["embedding"]
    keys = row.keys() if hasattr(row, "keys") else ()
    return StickerRecord(
        id=int(row["id"]),
        sha256=str(row["sha256"]),
        dhash=str(row["dhash"] or ""),
        scope=str(row["scope"]),
        enabled=bool(row["enabled"]),
        pack_id=str(row["pack_id"] or ""),
        category=str(row["category"] or ""),
        file_path=str(row["file_path"]),
        mime_type=str(row["mime_type"] or "image/png"),
        is_animated=bool(row["is_animated"]),
        source=str(row["source"] or "manual"),
        qq_res_id=str(row["qq_res_id"] or ""),
        qq_md5=str(row["qq_md5"] or ""),
        description=str(row["description"] or ""),
        emotion_tags=_parse_str_tuple(row["emotion_tags"]),
        usage_scenarios=_parse_str_tuple(row["usage_scenarios"]),
        ocr_text=str(row["ocr_text"] or ""),
        embedding=bytes(raw_emb) if raw_emb is not None else None,
        embedding_model=str(row["embedding_model"] or ""),
        use_count=int(row["use_count"] or 0),
        last_used_at=int(row["last_used_at"] or 0),
        created_at=int(row["created_at"] or 0),
        updated_at=int(row["updated_at"] or 0),
        pinned=bool(row["pinned"]) if "pinned" in keys else False,
    )


def _compute_dhash64(image: Image.Image) -> str:
    oriented = ImageOps.exif_transpose(image)
    try:
        with oriented.convert("L").resize((9, 8), Image.Resampling.LANCZOS) as gray:
            px = gray.tobytes()
    finally:
        if oriented is not image:
            oriented.close()
    bits = 0
    for r in range(8):
        off = r * 9
        for c in range(8):
            bits = (bits << 1) | (1 if px[off + c] > px[off + c + 1] else 0)
    return f"{bits:016x}"


def _inspect_image_sync(raw_bytes: bytes) -> tuple[str, str, bool, str]:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        is_anim = bool(
            getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1
        )
        mime, ext = _FORMAT_MIME_EXT.get(
            (img.format or "PNG").upper(), ("image/png", ".png")
        )
        dhash = "" if is_anim else _compute_dhash64(img)
    return mime, ext, is_anim, dhash


def _hamming_hex(a: str, b: str) -> int:
    if len(a) != 16 or len(b) != 16:
        return 64
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except ValueError:
        return 64


def _write_file_atomic(target: Path, data: bytes, *, overwrite: bool = False) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and target.is_file():
        return
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _get_preview_lock(key: str) -> threading.Lock:
    with _PREVIEW_LOCKS_GUARD:
        lock = _PREVIEW_LOCKS.get(key)
        if lock is None:
            if len(_PREVIEW_LOCKS) > 2048:
                # Prune unlocked entries to bound memory in long-running servers.
                for k in list(_PREVIEW_LOCKS.keys()):
                    cand = _PREVIEW_LOCKS[k]
                    if not cand.locked():
                        del _PREVIEW_LOCKS[k]
            lock = threading.Lock()
            _PREVIEW_LOCKS[key] = lock
        return lock


def sticker_preview_path(storage_dir: Path, sha256: str) -> Path | None:
    """Return disk cache path ``storage_dir/.thumbs/v<ver>/<sha256>.webp``."""
    digest = (sha256 or "").strip()
    if not _SAFE_SHA256_RE.match(digest):
        return None
    return storage_dir / _PREVIEW_DIR_NAME / f"v{PREVIEW_VERSION}" / f"{digest}.webp"


def _legacy_sticker_preview_path(storage_dir: Path, sha256: str) -> Path | None:
    digest = (sha256 or "").strip()
    if not _SAFE_SHA256_RE.match(digest):
        return None
    return storage_dir / _PREVIEW_DIR_NAME / f"{digest}.webp"


def resolve_sticker_file_path(
    file_path: str | Path, storage_dir: Path | None
) -> Path | None:
    """Resolve a sticker file path strictly inside ``storage_dir`` when set.

    Handles relative DB paths when the process starts outside the project root
    by falling back to ``storage_dir / Path(file_path).name`` while enforcing
    directory containment.
    """
    raw = str(file_path or "").strip()
    if not raw:
        return None
    path_obj = Path(raw)
    resolved_root = storage_dir.resolve() if storage_dir is not None else None
    candidates: list[Path] = [path_obj]
    if storage_dir is not None and path_obj.name:
        candidates.append(storage_dir / path_obj.name)
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved_root is not None and not resolved.is_relative_to(resolved_root):
            continue
        if resolved.is_file():
            return resolved
    return None


def _fit_dimensions(width: int, height: int, max_side: int) -> tuple[int, int]:
    if width <= max_side and height <= max_side:
        return width, height
    if width >= height:
        new_w = max_side
        new_h = max(1, round(height * max_side / width))
    else:
        new_h = max_side
        new_w = max(1, round(width * max_side / height))
    return new_w, new_h


def generate_sticker_preview_webp_sync(
    raw_bytes: bytes,
    *,
    max_side: int = _PREVIEW_MAX_SIDE,
    max_frames: int = _PREVIEW_MAX_FRAMES,
) -> bytes | None:
    """Encode a lightweight WebP preview (animated WebP for GIF/animated WebP).

    Returns ``None`` on corrupted/unreadable input so callers can gracefully
    fall back to the original image bytes.
    """
    if not raw_bytes:
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            n_frames = max(1, int(getattr(img, "n_frames", 1) or 1))
            is_anim = bool(getattr(img, "is_animated", False) or n_frames > 1)
            fmt = (img.format or "").upper()

            if is_anim and n_frames > 1:
                step = max(1, (n_frames + max_frames - 1) // max_frames)
                frames: list[Image.Image] = []
                source_durations: list[int] = []
                sampled_starts: list[int] = []
                try:
                    for idx in range(n_frames):
                        img.seek(idx)
                        if fmt == "WEBP":
                            img.load()
                        raw_dur = img.info.get("duration", 100)
                        try:
                            dur_ms = int(raw_dur) if raw_dur else 100
                        except (TypeError, ValueError):
                            dur_ms = 100
                        if dur_ms <= 0:
                            dur_ms = 100
                        source_durations.append(dur_ms)

                        if idx % step != 0:
                            continue
                        sampled_starts.append(idx)
                        rgba = img.convert("RGBA")
                        w, h = rgba.size
                        nw, nh = _fit_dimensions(w, h, max_side)
                        if (nw, nh) != (w, h):
                            resized = rgba.resize((nw, nh), Image.Resampling.BILINEAR)
                            rgba.close()
                            frames.append(resized)
                        else:
                            frames.append(rgba)

                    if not frames:
                        return None
                    durations = [
                        max(
                            _PREVIEW_MIN_FRAME_MS,
                            sum(
                                source_durations[
                                    start : (
                                        sampled_starts[pos + 1]
                                        if pos + 1 < len(sampled_starts)
                                        else n_frames
                                    )
                                ]
                            ),
                        )
                        for pos, start in enumerate(sampled_starts)
                    ]
                    out = io.BytesIO()
                    frames[0].save(
                        out,
                        format="WEBP",
                        save_all=True,
                        append_images=frames[1:],
                        duration=durations,
                        loop=0,
                        quality=_PREVIEW_ANIM_QUALITY,
                        method=_PREVIEW_ANIM_METHOD,
                    )
                    return out.getvalue()
                finally:
                    for frame in frames:
                        frame.close()

            # Static image path
            oriented = ImageOps.exif_transpose(img)
            try:
                w, h = oriented.size
                if (
                    fmt == "WEBP"
                    and len(raw_bytes) <= _PREVIEW_PASSTHROUGH_MAX_BYTES
                    and max(w, h) <= _PREVIEW_PASSTHROUGH_MAX_SIDE
                ):
                    return raw_bytes
                has_alpha = oriented.mode in ("RGBA", "LA", "PA") or (
                    oriented.mode == "P" and "transparency" in oriented.info
                )
                target_mode = "RGBA" if has_alpha else "RGB"
                converted = (
                    oriented
                    if oriented.mode == target_mode
                    else oriented.convert(target_mode)
                )
                try:
                    nw, nh = _fit_dimensions(w, h, max_side)
                    final_img = (
                        converted.resize((nw, nh), Image.Resampling.BILINEAR)
                        if (nw, nh) != (w, h)
                        else converted
                    )
                    try:
                        out = io.BytesIO()
                        final_img.save(
                            out,
                            format="WEBP",
                            quality=_PREVIEW_STATIC_QUALITY,
                            method=_PREVIEW_ANIM_METHOD,
                        )
                        return out.getvalue()
                    finally:
                        if final_img is not converted:
                            final_img.close()
                finally:
                    if converted is not oriented:
                        converted.close()
            finally:
                if oriented is not img:
                    oriented.close()
    except Exception as exc:
        logger.warning("Failed to generate sticker WebP preview: %s", exc)
        return None


def get_or_create_sticker_preview_ex_sync(
    file_path: Path,
    storage_dir: Path,
    sha256: str,
    orig_mime: str,
    *,
    raw_bytes: bytes | None = None,
) -> tuple[bytes, str, bool] | None:
    """Return ``(bytes, mime_type, is_preview)`` for a sticker preview.

    ``is_preview`` is ``True`` only when a cached or freshly encoded WebP
    preview is returned, and ``False`` when transcoding failed and original
    bytes are returned as fallback.
    """
    thumb_path = sticker_preview_path(storage_dir, sha256)
    if thumb_path is not None and thumb_path.is_file():
        try:
            cached = thumb_path.read_bytes()
            if cached:
                return cached, "image/webp", True
        except OSError:
            pass

    lock_key = str(thumb_path) if thumb_path is not None else str(file_path)
    lock = _get_preview_lock(lock_key)
    with lock:
        if thumb_path is not None and thumb_path.is_file():
            try:
                cached = thumb_path.read_bytes()
                if cached:
                    return cached, "image/webp", True
            except OSError:
                pass

        source_bytes = raw_bytes
        if source_bytes is None:
            try:
                source_bytes = file_path.read_bytes()
            except OSError as exc:
                logger.warning("Failed to read sticker file %s: %s", file_path, exc)
                return None
        if not source_bytes:
            return None

        preview_bytes = generate_sticker_preview_webp_sync(source_bytes)
        if preview_bytes:
            if thumb_path is not None:
                try:
                    _write_file_atomic(thumb_path, preview_bytes, overwrite=True)
                except OSError as exc:
                    logger.warning(
                        "Failed to persist sticker preview %s: %s", thumb_path, exc
                    )
            return preview_bytes, "image/webp", True

        return source_bytes, orig_mime, False


def get_or_create_sticker_preview_sync(
    file_path: Path,
    storage_dir: Path,
    sha256: str,
    orig_mime: str,
    *,
    raw_bytes: bytes | None = None,
) -> tuple[bytes, str] | None:
    """Return cached or freshly generated WebP preview bytes and MIME type.

    Uses a per-``sha256`` lock and atomic temp-file + ``os.replace`` write so
    concurrent requests never duplicate transcoding or observe partial files.
    Gracefully falls back to original image bytes if transcoding fails.
    """
    res = get_or_create_sticker_preview_ex_sync(
        file_path, storage_dir, sha256, orig_mime, raw_bytes=raw_bytes
    )
    return (res[0], res[1]) if res is not None else None


def load_sticker_base64_uri(
    record: StickerRecord, *, storage_dir: Path | None = None
) -> str | None:
    """Read a sticker file from disk and return a OneBot ``base64://`` URI."""
    path = resolve_sticker_file_path(record.file_path, storage_dir)
    if path is None:
        return None
    try:
        raw = path.read_bytes()
    except OSError as exc:
        logger.warning("Failed to read sticker file %s: %s", path, exc)
        return None
    return f"base64://{base64.b64encode(raw).decode('ascii')}" if raw else None


def clean_meme_stem(stem: str) -> str:
    """Clean numeric prefixes and trailing copy indices from meme filenames."""
    cleaned = re.sub(r"^\d+[_\-\s]+", "", stem.strip())
    cleaned = re.sub(r"(?:\s+|_)\d+$", "", cleaned)
    return cleaned.strip() or stem.strip()


def extract_sticker_queries(
    text: str, *, max_queries: int = 1
) -> tuple[str, list[str]]:
    """Safely extract inline ``&&query&&`` markers outside code spans.

    Matches own-line and end-of-line markers (including full-width ``＆＆`` at
    marker boundaries and optional trailing punctuation such as ``。！？!?.~～…``),
    strips all valid markers even beyond ``max_queries`` so raw delimiters never
    leak to chat, and preserves fenced/inline code spans as well as mid-sentence
    logical ``A && B && C`` expressions.
    """
    if not text:
        return "", []
    stashed: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        stashed.append(m.group(0))
        return f"\x00SPEC_CODE_{len(stashed) - 1}\x00"

    protected = _CODE_SPAN_RE.sub(_stash, text)
    found: list[str] = []

    def _collect(raw: str) -> None:
        if (q := raw.strip()) and q not in found:
            found.append(q)

    out_lines: list[str] = []
    for line in protected.split("\n"):
        had_cr = line.endswith("\r")
        body = line[:-1] if had_cr else line
        match = _LINE_TRAILING_MARKERS_RE.search(body)
        if match is None:
            out_lines.append(line)
            continue
        matched_seg = match.group(0)
        for m in _SINGLE_STICKER_MARKER_RE.finditer(matched_seg):
            _collect(m.group(1))
        prefix = body[: match.start()].rstrip(" \t")
        if prefix:
            out_lines.append(f"{prefix}\r" if had_cr else prefix)
        # If prefix is empty, the entire line was marker(s) (+ trailing punct): drop it.

    stripped = "\n".join(out_lines)
    for idx, orig in enumerate(stashed):
        stripped = stripped.replace(f"\x00SPEC_CODE_{idx}\x00", orig)
    return re.sub(r"\n{3,}", "\n\n", stripped).strip(), found[: max(0, max_queries)]


def _lexical_score(query: str, content: str) -> float:
    q_cf = query.strip().casefold()
    if not q_cf or not content:
        return 0.0
    c_cf = content.casefold()
    if len(q_cf) >= 2 and q_cf in c_cf:
        return 1.0
    tokens = list(
        dict.fromkeys(
            [
                *_ASCII_TOKEN_RE.findall(q_cf),
                *(
                    run[i : i + 2]
                    for run in _CJK_RUN_RE.findall(q_cf)
                    for i in range(len(run) - 1)
                ),
            ]
        )
    )
    if not tokens:
        return 1.0 if len(q_cf) == 1 and q_cf in c_cf else 0.0
    return sum(1 for t in tokens if t in c_cf) / len(tokens)


def _parse_tagging_json(raw: str | None) -> dict[str, Any] | None:
    if not raw or not raw.strip():
        return None
    cleaned = _JSON_FENCE_RE.sub("", raw.strip()).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_pack_meta(pack_dir: Path) -> tuple[str, dict[str, str]]:
    pack_id, cat_descs = pack_dir.name, {}
    for fname in ("manifest.json", "memes_data.json"):
        data = _load_json(pack_dir / fname)
        if not isinstance(data, Mapping):
            continue
        if fname == "manifest.json":
            for key in ("pack_id", "id", "name"):
                if isinstance(data.get(key), str) and data[key].strip():
                    pack_id = data[key].strip()
                    break
        cats = (
            data.get("categories")
            if isinstance(data.get("categories"), Mapping)
            else data
        )
        if isinstance(cats, Mapping):
            for k, v in cats.items():
                if isinstance(v, str) and v.strip():
                    cat_descs.setdefault(str(k), v.strip())
                elif isinstance(v, Mapping):
                    desc = v.get("description") or v.get("desc")
                    if isinstance(desc, str) and desc.strip():
                        cat_descs.setdefault(str(k), desc.strip())
    return pack_id, cat_descs


def _scan_pack_dir_sync(
    root: Path,
) -> tuple[str, dict[str, str], dict[str, str], list[tuple[Path, str]]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Meme pack directory not found: {root}")
    pack_id, cat_descs = _read_pack_meta(root)
    src_raw = _load_json(root / "source_index.json")
    src_titles: dict[str, str] = {}
    if isinstance(src_raw, Mapping):
        for entry in (
            src_raw.get("images") if isinstance(src_raw.get("images"), list) else ()
        ):
            if isinstance(entry, Mapping):
                raw_lbl = str(entry.get("title") or entry.get("source_name") or "")
                lbl = clean_meme_stem(Path(raw_lbl).stem) if raw_lbl.strip() else ""
                for k in ("path", "filename"):
                    if (kv := str(entry.get(k) or "").strip()) and lbl:
                        src_titles[kv] = lbl
    memes_root = root / "memes" if (root / "memes").is_dir() else root
    files = [
        (
            p,
            p.relative_to(memes_root).parts[0]
            if len(p.relative_to(memes_root).parts) > 1
            else "",
        )
        for p in sorted(memes_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    ]
    return pack_id, cat_descs, src_titles, files


class StickerStore:
    """SQLite-backed sticker storage, VLM tagging, pack import, and recall."""

    def __init__(
        self,
        db: Database,
        config: StickerConfig,
        *,
        captioner: ImageCaptioner | None = None,
        embedding_client: EmbeddingClient | None = None,
        time_fn: Callable[[], float] = time.time,
        timezone_name: str = _DEFAULT_TIMEZONE_NAME,
        timezone_getter: Callable[[], str] | None = None,
    ) -> None:
        self._db = db
        self._config = config
        self._captioner = captioner
        self._embedding_client = embedding_client
        self._time_fn = time_fn
        self._timezone_name = timezone_name
        self._timezone_getter = timezone_getter
        self._reembed_task: asyncio.Task[tuple[int, int]] | None = None
        self._reembed_dirty: bool = False
        self._last_observed_model_tag: str | None = None
        self._prewarm_task: asyncio.Task[int] | None = None
        self._has_pinned_col: bool | None = None
        self._has_auto_collect_log_table: bool | None = None
        self._has_observations_table: bool | None = None
        self._has_rejected_table: bool | None = None
        self._has_image_cache_table: bool | None = None
        self._last_obs_gc_ts: float = 0.0

    async def close(self) -> None:
        """Cancel and await any running background sticker tasks."""
        for attr in ("_reembed_task", "_prewarm_task"):
            task = getattr(self, attr)
            setattr(self, attr, None)
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    def _resolve_target_model_tag(self) -> str | None:
        client = self._embedding_client
        if client is None:
            return None
        resolver = getattr(client, "resolve_target_model_tag", None)
        if callable(resolver):
            tag = resolver(asymmetric=True)
            if isinstance(tag, str) and tag:
                return sticker_embedding_model_tag(tag)
        return self._last_observed_model_tag

    def _resolve_target_dimensions(self) -> int | None:
        client = self._embedding_client
        if client is None:
            return None
        cfg = getattr(client, "_config", None)
        dim = getattr(cfg, "dimensions", None)
        return int(dim) if isinstance(dim, int) and not isinstance(dim, bool) else None

    def start_reembed_task(
        self,
        *,
        batch_size: int = _DEFAULT_REEMBED_BATCH_SIZE,
        max_concurrency: int = _DEFAULT_REEMBED_CONCURRENCY,
        target_model_tag: str | None = None,
    ) -> asyncio.Task[tuple[int, int]] | None:
        """Start a background task to re-embed stale enabled stickers.

        Idempotent: returns the existing task if one is already running.
        """
        if not self._config.enabled or self._embedding_client is None:
            return None
        resolved_tag = target_model_tag or self._resolve_target_model_tag()
        if not resolved_tag:
            return None
        if self._reembed_task is not None and not self._reembed_task.done():
            self._reembed_dirty = True
            return self._reembed_task

        async def _runner() -> tuple[int, int]:
            try:
                return await self.reembed_stale_stickers(
                    batch_size=batch_size,
                    max_concurrency=max_concurrency,
                    target_model_tag=resolved_tag,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Background sticker re-embedding failed.", exc_info=True)
                return (0, 0)

        task = asyncio.create_task(_runner(), name="spectra-sticker-reembed")
        self._reembed_task = task
        return task

    async def reembed_stale_stickers(
        self,
        *,
        batch_size: int = _DEFAULT_REEMBED_BATCH_SIZE,
        max_concurrency: int = _DEFAULT_REEMBED_CONCURRENCY,
        target_model_tag: str | None = None,
    ) -> tuple[int, int]:
        """Re-embed enabled ``stickers`` whose ``embedding_model`` differs.

        HTTP calls run strictly outside any SQLite transaction with bounded
        concurrency (default 2) and batch size (default 10). Write-backs use a
        compare-and-swap (CAS) check against both metadata revision and
        retrieval text so concurrent metadata edits are never clobbered by stale
        vectors. Performs up to 2 passes if new rows become stale during a run.

        Returns:
            Tuple of ``(updated_count, failed_count)``.
        """
        if not self._config.enabled or self._embedding_client is None:
            return (0, 0)
        raw_tag = target_model_tag or self._resolve_target_model_tag()
        resolved_tag = sticker_embedding_model_tag(raw_tag) if raw_tag else None
        if not resolved_tag:
            return (0, 0)

        eff_batch = max(1, int(batch_size))
        eff_conc = max(1, int(max_concurrency))
        target_dim = self._resolve_target_dimensions()

        updated_total = 0
        failed_total = 0
        max_passes = 2
        sem = asyncio.Semaphore(eff_conc)

        async def _process_batch(
            batch: list[tuple[int, str, bool, str | None]],
        ) -> tuple[int, int]:
            async with sem:
                texts = [item[1] for item in batch]
                try:
                    embeddings = await self._embedding_client.embed_texts(  # type: ignore[union-attr]
                        texts,
                        scene="embedding_sticker_reembed",
                        text_type="document",
                        dimensions=target_dim,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "Sticker re-embed batch (%d item(s)) failed; keeping old tags.",
                        len(batch),
                        exc_info=True,
                    )
                    return (0, len(batch))

            to_write: list[tuple[int, str, bool, str | None, EmbeddingResult]] = []
            batch_failed = 0
            for (sticker_id, text, had_no_emb, old_model), emb in zip(
                batch, embeddings, strict=True
            ):
                if emb is None:
                    batch_failed += 1
                    continue
                to_write.append((sticker_id, text, had_no_emb, old_model, emb))

            if not to_write:
                return (0, batch_failed)

            batch_updated = 0
            async with self._db.transaction() as tx:
                for sticker_id, text, had_no_emb, old_model, emb in to_write:
                    latest_row = await tx.fetchone(
                        f"SELECT {_SELECT_COLS} FROM stickers WHERE id = ?",
                        (sticker_id,),
                    )
                    if latest_row is None:
                        continue
                    latest = _row_to_record(latest_row)
                    latest_model = latest_row["embedding_model"]
                    latest_model_cmp = (
                        str(latest_model) if latest_model is not None else None
                    )
                    if (
                        build_sticker_retrieval_text(latest) != text
                        or latest_model_cmp != old_model
                        or (had_no_emb != (latest.embedding is None))
                    ):
                        continue
                    res = await tx.execute(
                        """
                        UPDATE stickers
                        SET embedding = ?, embedding_model = ?
                        WHERE id = ?
                        """,
                        (
                            emb.blob,
                            sticker_embedding_model_tag(emb.model_tag),
                            sticker_id,
                        ),
                    )
                    if res.rowcount == 1:
                        batch_updated += 1
            return (batch_updated, batch_failed)

        with model_call_scope(
            trace_id=f"reembed:sticker:{uuid4().hex[:8]}",
            session_key="reembed:sticker",
        ):
            for pass_idx in range(max_passes):
                self._reembed_dirty = False
                now_ts = int(self._time_fn())
                if pass_idx == 0:
                    rows = await self._db.fetchall(
                        f"""
                        SELECT {_SELECT_COLS}
                        FROM stickers
                        WHERE enabled = 1
                          AND (
                              embedding IS NULL
                              OR embedding_model IS NULL
                              OR embedding_model != ?
                          )
                        ORDER BY id ASC
                        """,
                        (resolved_tag,),
                    )
                else:
                    # Compensation pass triggered by _reembed_dirty only fills rows
                    # still missing a vector (skipping active leases below); never
                    # hijacks another model's in-flight or completed embedding.
                    rows = await self._db.fetchall(
                        f"""
                        SELECT {_SELECT_COLS}
                        FROM stickers
                        WHERE enabled = 1
                          AND embedding IS NULL
                        ORDER BY id ASC
                        """
                    )
                if not rows:
                    break

                batches: list[list[tuple[int, str, bool, str | None]]] = []
                current: list[tuple[int, str, bool, str | None]] = []
                for row in rows:
                    rec = _row_to_record(row)
                    if rec.embedding is None and _is_active_pending_lease(
                        rec.embedding_model, now_ts
                    ):
                        continue
                    retrieval_text = build_sticker_retrieval_text(rec)
                    if not retrieval_text:
                        continue
                    old_model = row["embedding_model"]
                    current.append(
                        (
                            rec.id,
                            retrieval_text,
                            rec.embedding is None,
                            str(old_model) if old_model is not None else None,
                        )
                    )
                    if len(current) >= eff_batch:
                        batches.append(current)
                        current = []
                if current:
                    batches.append(current)
                if not batches:
                    break

                outcomes = await asyncio.gather(*(_process_batch(b) for b in batches))
                pass_updated = sum(upd for upd, _ in outcomes)
                pass_failed = sum(fail for _, fail in outcomes)
                updated_total += pass_updated
                failed_total += pass_failed

                # Only re-check on pass 0 if a concurrent edit or start_reembed_task
                # flagged dirty while we were running; avoids looping or overriding CAS.
                if pass_idx + 1 >= max_passes or not self._reembed_dirty:
                    break

        if updated_total > 0 or failed_total > 0:
            logger.info(
                "Sticker re-embedding completed for tag %r: updated=%d, failed=%d.",
                resolved_tag,
                updated_total,
                failed_total,
            )
        return (updated_total, failed_total)

    async def init(self) -> None:
        """Apply SQLite migrations for the ``stickers`` table."""
        await self._db.migrate("stickers", _MIGRATIONS)
        self._has_pinned_col = True
        self._has_auto_collect_log_table = True
        self._has_observations_table = True
        self._has_rejected_table = True

    def _resolve_timezone(self) -> ZoneInfo:
        if self._timezone_getter is not None:
            try:
                return _resolve_tz(self._timezone_getter())
            except Exception:
                return _resolve_tz(self._timezone_name)
        return _resolve_tz(self._timezone_name)

    async def _has_auto_collect_log(self) -> bool:
        """Return whether ``sticker_auto_collect_log`` exists (read-only safe)."""
        if self._has_auto_collect_log_table is None:
            try:
                row = await self._db.fetchone(
                    "SELECT 1 FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'sticker_auto_collect_log' LIMIT 1"
                )
                self._has_auto_collect_log_table = row is not None
            except Exception:
                self._has_auto_collect_log_table = False
        return bool(self._has_auto_collect_log_table)

    async def _has_sticker_observations(self) -> bool:
        """Return whether ``sticker_observations`` exists (read-only safe)."""
        if self._has_observations_table is None:
            try:
                row = await self._db.fetchone(
                    "SELECT 1 FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'sticker_observations' LIMIT 1"
                )
                self._has_observations_table = row is not None
            except Exception:
                self._has_observations_table = False
        return bool(self._has_observations_table)

    async def _has_sticker_rejected(self) -> bool:
        """Return whether ``sticker_rejected`` exists (read-only safe)."""
        if self._has_rejected_table is None:
            try:
                row = await self._db.fetchone(
                    "SELECT 1 FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'sticker_rejected' LIMIT 1"
                )
                self._has_rejected_table = row is not None
            except Exception:
                self._has_rejected_table = False
        return bool(self._has_rejected_table)

    async def _has_image_cache(self) -> bool:
        """Return whether ``image_cache`` exists (read-only safe)."""
        if self._has_image_cache_table is None:
            try:
                row = await self._db.fetchone(
                    "SELECT 1 FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'image_cache' LIMIT 1"
                )
                self._has_image_cache_table = row is not None
            except Exception:
                self._has_image_cache_table = False
        return bool(self._has_image_cache_table)

    async def count_auto_collected_today(self, *, now: float | None = None) -> int:
        """Count auto-collected stickers logged in the current local calendar day.

        Reads from the append-only ``sticker_auto_collect_log`` table so manual
        deletions or evictions never refund today's quota. On older read-only
        replay databases lacking that table, gracefully falls back to counting
        auto-sourced rows in ``stickers`` (or ``0``) without writing.
        """
        now_ts = float(now if now is not None else self._time_fn())
        day_start, day_end = _local_day_bounds(now_ts, self._resolve_timezone())
        if await self._has_auto_collect_log():
            row = await self._db.fetchone(
                "SELECT COUNT(*) AS cnt FROM sticker_auto_collect_log "
                "WHERE created_at >= ? AND created_at < ?",
                (day_start, day_end),
            )
            return int(row["cnt"] or 0) if row is not None else 0
        try:
            row = await self._db.fetchone(
                "SELECT COUNT(*) AS cnt FROM stickers "
                "WHERE source IN ('auto_tool', 'auto_popular') "
                "AND created_at >= ? AND created_at < ?",
                (day_start, day_end),
            )
            return int(row["cnt"] or 0) if row is not None else 0
        except Exception:
            return 0

    async def _select_cols(self) -> str:
        """Return SELECT columns compatible with older read-only replay DBs."""
        if self._has_pinned_col is None:
            try:
                cols = await self._db.fetchall("PRAGMA table_info(stickers)")
                self._has_pinned_col = any(str(c["name"]) == "pinned" for c in cols)
            except Exception:
                self._has_pinned_col = False
        return _SELECT_COLS if self._has_pinned_col else _SELECT_COLS_LEGACY

    @staticmethod
    def _scopes(group_id: str | None, user_id: str) -> tuple[str, str]:
        return (
            "global",
            f"group:{group_id}" if group_id is not None else f"private:{user_id}",
        )

    async def has_enabled_stickers(self, *, group_id: str | None, user_id: str) -> bool:
        """Return whether at least one enabled sticker is visible in this chat."""
        row = await self._db.fetchone(
            "SELECT 1 AS ok FROM stickers "
            "WHERE enabled = 1 AND scope IN (?, ?) LIMIT 1",
            self._scopes(group_id, user_id),
        )
        return row is not None

    async def get_sticker(self, sticker_id: int) -> StickerRecord | None:
        """Fetch a single sticker by primary key."""
        cols = await self._select_cols()
        row = await self._db.fetchone(
            f"SELECT {cols} FROM stickers WHERE id = ?", (int(sticker_id),)
        )
        return _row_to_record(row) if row is not None else None

    async def get_sticker_by_sha256(
        self, sha256: str, *, scope: str | None = None
    ) -> StickerRecord | None:
        """Fetch a sticker by ``sha256`` (optionally restricted to ``scope``)."""
        digest = normalize_identity_sha256(sha256)
        if digest is None:
            return None
        cols = await self._select_cols()
        if scope and scope.strip():
            row = await self._db.fetchone(
                f"SELECT {cols} FROM stickers WHERE sha256 = ? AND scope = ? LIMIT 1",
                (digest, scope.strip()),
            )
        else:
            row = await self._db.fetchone(
                f"SELECT {cols} FROM stickers WHERE sha256 = ? ORDER BY id ASC LIMIT 1",
                (digest,),
            )
        return _row_to_record(row) if row is not None else None

    async def list_stickers(
        self,
        *,
        scope: str | None = None,
        category: str | None = None,
        source: str | None = None,
        query: str = "",
        include_disabled: bool = True,
    ) -> list[StickerRecord]:
        """List stickers with optional scope, category, source, and text filters."""
        clauses, params = [], []
        if not include_disabled:
            clauses.append("enabled = 1")
        if scope and scope.strip():
            clauses.append("scope = ?")
            params.append(scope.strip())
        if category and category.strip():
            clauses.append("category = ?")
            params.append(category.strip())
        if source and source.strip() and source.strip().lower() != "all":
            clauses.append("source = ?")
            params.append(source.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cols = await self._select_cols()
        rows = await self._db.fetchall(
            f"SELECT {cols} FROM stickers {where} ORDER BY id DESC", params
        )
        records = [_row_to_record(r) for r in rows]
        if q_cf := query.strip().casefold():
            records = [
                r
                for r in records
                if q_cf in r.searchable_text.casefold() or q_cf in r.pack_id.casefold()
            ]
        return records

    async def find_sticker_by_dhash(
        self, dhash: str, *, scope: str | None = None
    ) -> StickerRecord | None:
        """Find the closest static sticker within ``dhash_hamming_threshold``."""
        target = (dhash or "").strip().lower()
        if not target:
            return None
        thr = self._config.dhash_hamming_threshold
        cols = await self._select_cols()
        if scope and scope.strip():
            rows = await self._db.fetchall(
                f"SELECT {cols} FROM stickers "
                "WHERE scope = ? AND is_animated = 0 AND dhash != '' "
                "ORDER BY id ASC",
                (scope.strip(),),
            )
        else:
            rows = await self._db.fetchall(
                f"SELECT {cols} FROM stickers "
                "WHERE is_animated = 0 AND dhash != '' "
                "ORDER BY id ASC"
            )
        best_dist = thr + 1
        best_row: Any = None
        for r in rows:
            dist = _hamming_hex(target, str(r["dhash"] or "").strip().lower())
            if dist <= thr and dist < best_dist:
                best_dist = dist
                best_row = r
                if dist == 0:
                    break
        return _row_to_record(best_row) if best_row is not None else None

    async def _is_dup_dhash(self, dhash: str, *, scope: str) -> bool:
        if not dhash:
            return False
        thr = self._config.dhash_hamming_threshold
        rows = await self._db.fetchall(
            "SELECT dhash FROM stickers "
            "WHERE scope = ? AND is_animated = 0 AND dhash != ''",
            (scope,),
        )
        return any(_hamming_hex(dhash, str(r["dhash"])) <= thr for r in rows)

    async def _embed(self, text: str) -> tuple[bytes | None, str]:
        if self._embedding_client is None or not text.strip():
            return None, ""
        res = await self._embedding_client.embed_one(
            text,
            scene="embedding_sticker",
            text_type="document",
            dimensions=self._resolve_target_dimensions(),
        )
        if res is not None:
            tagged = sticker_embedding_model_tag(res.model_tag)
            if tagged:
                self._last_observed_model_tag = tagged
            return res.blob, tagged
        return None, ""

    async def _try_embed(self, text: str) -> tuple[bytes | None, str]:
        try:
            return await self._embed(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Sticker embedding call failed; leaving embedding pending: %s", exc
            )
            return None, ""

    async def add_sticker_bytes(
        self,
        raw_bytes: bytes,
        *,
        scope: str = "global",
        source: str = "manual",
        pack_id: str = "",
        category: str = "",
        qq_res_id: str = "",
        qq_md5: str = "",
        description: str | None = None,
        emotion_tags: Sequence[str] | None = None,
        usage_scenarios: Sequence[str] | None = None,
        ocr_text: str | None = None,
        hint: str = "",
        use_vlm: bool = True,
        trusted: bool = False,
        enabled: bool = True,
        now: int | None = None,
        group_id: str | None = None,
        daily_limit: int | None = None,
        identity_sha256: str | None = None,
    ) -> tuple[StickerRecord | None, str]:
        """Ingest image bytes with SHA-256 + static dHash dedup, VLM, and embedding."""
        if not raw_bytes:
            return None, "failed"
        is_auto = source in AUTO_STICKER_SOURCES
        eff_daily_limit = (
            max(0, int(daily_limit))
            if daily_limit is not None
            else max(0, int(self._config.auto_collect_daily_limit))
        )
        ts_f = float(now if now is not None else self._time_fn())
        ts = int(ts_f)
        if is_auto and eff_daily_limit > 0:
            used_today = await self.count_auto_collected_today(now=ts_f)
            if used_today >= eff_daily_limit:
                return None, "daily_limit_reached"

        digest = (
            normalize_identity_sha256(identity_sha256)
            or hashlib.sha256(raw_bytes).hexdigest()
        )
        if await self._db.fetchone(
            "SELECT 1 FROM stickers WHERE sha256 = ? AND scope = ?", (digest, scope)
        ):
            if source in MANUAL_STICKER_SOURCES:
                await self.unreject_candidate(digest)
            return None, "skipped"

        try:
            mime, ext, is_anim, dhash = await asyncio.to_thread(
                _inspect_image_sync, raw_bytes
            )
        except Exception as exc:
            logger.warning("Failed to inspect sticker image bytes: %s", exc)
            return None, "failed"

        if not is_anim and await self._is_dup_dhash(dhash, scope=scope):
            if source in MANUAL_STICKER_SOURCES:
                await self.unreject_candidate(digest)
            return None, "skipped"

        desc = (description or "").strip()
        tags = _parse_str_tuple(emotion_tags or ())
        scenarios = _parse_str_tuple(usage_scenarios or ())
        ocr = (ocr_text or "").strip()

        with ExitStack() as scope_stack:
            if not get_current_trace_id():
                scope_stack.enter_context(
                    model_call_scope(
                        trace_id=f"sticker:{uuid4().hex[:8]}",
                        session_key=scope,
                    )
                )
            if use_vlm and not desc and self._captioner is not None:
                base = (
                    self._config.prompts.tagging_prompt.strip()
                    or DEFAULT_STICKER_TAGGING_PROMPT
                )
                prompt = f"{base}\n补充提示：{hint.strip()}" if hint.strip() else base
                parsed = _parse_tagging_json(
                    await self._captioner.analyze_image_bytes(raw_bytes, prompt=prompt)
                )
                if parsed is not None:
                    if not trusted and parsed.get("is_sticker") is False:
                        return None, "rejected"
                    desc = str(parsed.get("description") or "").strip()
                    tags = _parse_str_tuple(parsed.get("emotion_tags"))
                    scenarios = _parse_str_tuple(parsed.get("usage_scenarios"))
                    ocr = str(parsed.get("ocr_text") or "").strip()

            if not desc and hint.strip():
                desc = hint.strip()[:60]

            emb_blob, emb_model = await self._embed(
                _join_retrieval_text(desc, tags, scenarios, ocr)
            )

        file_path = self._config.storage_dir / f"{digest}{ext}"
        inserted_id: int | None = None
        async with self._db.transaction() as tx:
            if is_auto and eff_daily_limit > 0:
                day_start, day_end = _local_day_bounds(ts_f, self._resolve_timezone())
                quota_row = await tx.fetchone(
                    "SELECT COUNT(*) AS cnt FROM sticker_auto_collect_log "
                    "WHERE created_at >= ? AND created_at < ?",
                    (day_start, day_end),
                )
                used_in_tx = int(quota_row["cnt"] or 0) if quota_row is not None else 0
                if used_in_tx >= eff_daily_limit:
                    return None, "daily_limit_reached"

            res = await tx.execute(
                "INSERT OR IGNORE INTO stickers ("
                "sha256, dhash, scope, enabled, pack_id, category, file_path, "
                "mime_type, is_animated, source, qq_res_id, qq_md5, description, "
                "emotion_tags, usage_scenarios, ocr_text, embedding, embedding_model, "
                "use_count, last_used_at, created_at, updated_at"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,0,?,?)",
                (
                    digest,
                    dhash,
                    scope,
                    int(bool(enabled)),
                    pack_id,
                    category,
                    str(file_path),
                    mime,
                    int(is_anim),
                    source,
                    qq_res_id,
                    qq_md5,
                    desc,
                    _dumps_list(tags),
                    _dumps_list(scenarios),
                    ocr,
                    emb_blob,
                    emb_model,
                    ts,
                    ts,
                ),
            )
            if res.rowcount == 0 or res.lastrowid is None:
                return None, "skipped"
            inserted_id = int(res.lastrowid)
            if is_auto:
                log_gid = str(group_id or "").strip()
                if not log_gid and scope.startswith("group:"):
                    log_gid = scope[6:]
                await tx.execute(
                    "INSERT INTO sticker_auto_collect_log "
                    "(sha256, source, group_id, created_at) VALUES (?, ?, ?, ?)",
                    (digest, source, log_gid, ts_f),
                )
            await asyncio.to_thread(_write_file_atomic, file_path, raw_bytes)

        if source in MANUAL_STICKER_SOURCES:
            await self.unreject_candidate(digest)
        return await self.get_sticker(inserted_id), "added"

    async def _apply_sticker_patch_internal(
        self,
        sticker_id: int,
        *,
        patch: Mapping[str, Any],
        expected_revision: str | None = None,
        enabled: bool | None = None,
        reembed_if_missing: bool = False,
    ) -> tuple[StickerRecord | None, str]:
        """Concurrently-safe partial sticker update with CAS vector write-back."""
        sid = int(sticker_id)
        norm: dict[str, Any] = {}
        for key in _EDITABLE_METADATA_KEYS:
            if key not in patch:
                continue
            val = patch[key]
            if val is None:
                continue
            if key in {"description", "category", "ocr_text"}:
                norm[key] = str(val).strip()
            else:
                norm[key] = _parse_str_tuple(val)

        exp_rev = (expected_revision or "").strip() or None
        now_ts = int(self._time_fn())
        retrieval_changed = False
        need_embed = False
        target_retrieval = ""
        lease_tag = ""
        updated: StickerRecord | None = None
        status = "unchanged"

        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                f"SELECT {_SELECT_COLS} FROM stickers WHERE id = ?", (sid,)
            )
            if row is None:
                return None, "not_found"
            cur = _row_to_record(row)
            if (
                exp_rev is not None
                and compute_sticker_metadata_revision(cur) != exp_rev
            ):
                return cur, "conflict"

            new_desc = norm.get("description", cur.description)
            new_cat = norm.get("category", cur.category)
            new_ocr = norm.get("ocr_text", cur.ocr_text)
            new_tags = norm.get("emotion_tags", cur.emotion_tags)
            new_sc = norm.get("usage_scenarios", cur.usage_scenarios)
            new_en = cur.enabled if enabled is None else bool(enabled)

            set_clauses: list[str] = []
            params: list[Any] = []
            if new_desc != cur.description:
                set_clauses.append("description = ?")
                params.append(new_desc)
            if new_tags != cur.emotion_tags:
                set_clauses.append("emotion_tags = ?")
                params.append(_dumps_list(new_tags))
            if new_sc != cur.usage_scenarios:
                set_clauses.append("usage_scenarios = ?")
                params.append(_dumps_list(new_sc))
            if new_ocr != cur.ocr_text:
                set_clauses.append("ocr_text = ?")
                params.append(new_ocr)
            if new_cat != cur.category:
                set_clauses.append("category = ?")
                params.append(new_cat)
            if new_en != cur.enabled:
                set_clauses.append("enabled = ?")
                params.append(int(new_en))

            old_retrieval = build_sticker_retrieval_text(cur)
            new_retrieval = _join_retrieval_text(new_desc, new_tags, new_sc, new_ocr)
            retrieval_changed = new_retrieval != old_retrieval
            has_active_lease = cur.embedding is None and _is_active_pending_lease(
                cur.embedding_model, now_ts
            )

            if not set_clauses:
                updated = cur
                status = "unchanged"
                target_retrieval = old_retrieval
                if (
                    reembed_if_missing
                    and cur.embedding is None
                    and not has_active_lease
                    and bool(target_retrieval)
                    and self._embedding_client is not None
                ):
                    lease_tag = _make_pending_lease_tag(now_ts)
                    await tx.execute(
                        "UPDATE stickers SET embedding_model = ? "
                        "WHERE id = ? AND embedding IS NULL",
                        (lease_tag, sid),
                    )
                    after_row = await tx.fetchone(
                        f"SELECT {_SELECT_COLS} FROM stickers WHERE id = ?", (sid,)
                    )
                    if after_row is not None:
                        updated = _row_to_record(after_row)
                    need_embed = True
            else:
                if retrieval_changed:
                    lease_tag = (
                        _make_pending_lease_tag(now_ts)
                        if (bool(new_retrieval) and self._embedding_client is not None)
                        else ""
                    )
                    set_clauses.append("embedding = NULL")
                    set_clauses.append("embedding_model = ?")
                    params.append(lease_tag)
                    need_embed = bool(lease_tag)
                elif (
                    reembed_if_missing
                    and cur.embedding is None
                    and not has_active_lease
                    and bool(new_retrieval)
                    and self._embedding_client is not None
                ):
                    lease_tag = _make_pending_lease_tag(now_ts)
                    set_clauses.append("embedding_model = ?")
                    params.append(lease_tag)
                    need_embed = True

                set_clauses.append("updated_at = ?")
                params.append(now_ts)
                params.append(sid)
                await tx.execute(
                    f"UPDATE stickers SET {', '.join(set_clauses)} WHERE id = ?",
                    tuple(params),
                )
                after_row = await tx.fetchone(
                    f"SELECT {_SELECT_COLS} FROM stickers WHERE id = ?", (sid,)
                )
                updated = _row_to_record(after_row) if after_row is not None else cur
                status = "applied"
                target_retrieval = build_sticker_retrieval_text(updated)

        if (
            retrieval_changed
            and self._reembed_task is not None
            and not self._reembed_task.done()
        ):
            self._reembed_dirty = True

        if need_embed and lease_tag:
            wrote_vector = False
            try:
                emb_blob, emb_model = await self._try_embed(target_retrieval)
                if emb_blob is not None:
                    committed_candidate: StickerRecord | None = None
                    try:
                        async with self._db.transaction() as tx:
                            latest_row = await tx.fetchone(
                                f"SELECT {_SELECT_COLS} FROM stickers WHERE id = ?",
                                (sid,),
                            )
                            if latest_row is not None:
                                latest = _row_to_record(latest_row)
                                if (
                                    latest.embedding is None
                                    and (latest.embedding_model or "") == lease_tag
                                    and build_sticker_retrieval_text(latest)
                                    == target_retrieval
                                ):
                                    await tx.execute(
                                        "UPDATE stickers SET embedding = ?, "
                                        "embedding_model = ? WHERE id = ?",
                                        (emb_blob, emb_model, sid),
                                    )
                                    refreshed_row = await tx.fetchone(
                                        f"SELECT {_SELECT_COLS} FROM stickers "
                                        "WHERE id = ?",
                                        (sid,),
                                    )
                                    if refreshed_row is not None:
                                        committed_candidate = _row_to_record(
                                            refreshed_row
                                        )
                                else:
                                    committed_candidate = latest
                        if committed_candidate is not None:
                            updated = committed_candidate
                            if (
                                updated.embedding is not None
                                and updated.embedding_model == emb_model
                            ):
                                wrote_vector = True
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning(
                            "Sticker #%d vector CAS write-back failed after metadata "
                            "commit; releasing lease and leaving embedding pending: %s",
                            sid,
                            exc,
                        )
            finally:
                if not wrote_vector:
                    try:
                        await self._db.execute(
                            "UPDATE stickers SET embedding_model = '' "
                            "WHERE id = ? AND embedding IS NULL "
                            "AND embedding_model = ?",
                            (sid, lease_tag),
                        )
                    except Exception:
                        pass
                    try:
                        refreshed = await self.get_sticker(sid)
                        if refreshed is not None:
                            updated = refreshed
                    except Exception:
                        pass

        return updated, status

    async def apply_metadata_patch(
        self,
        sticker_id: int,
        *,
        patch: Mapping[str, Any],
        expected_revision: str | None = None,
    ) -> tuple[StickerRecord | None, str]:
        """Apply a partial metadata patch with optimistic-lock revision & CAS embedding.

        Only updates editable metadata fields explicitly present in ``patch``
        (``description``, ``category``, ``ocr_text``, ``emotion_tags``,
        ``usage_scenarios``) and never overwrites ``enabled``, ``use_count``,
        ``last_used_at``, ``scope``, or ``source``.

        Returns:
            ``(record, status)`` where ``status`` is one of ``"applied"``,
            ``"unchanged"``, ``"conflict"``, or ``"not_found"``.
        """
        return await self._apply_sticker_patch_internal(
            sticker_id,
            patch=patch,
            expected_revision=expected_revision,
            enabled=None,
            reembed_if_missing=False,
        )

    async def update_sticker_with_revision(
        self,
        sticker_id: int,
        *,
        description: str | None = None,
        emotion_tags: Sequence[str] | None = None,
        usage_scenarios: Sequence[str] | None = None,
        ocr_text: str | None = None,
        category: str | None = None,
        enabled: bool | None = None,
        expected_revision: str | None = None,
    ) -> tuple[StickerRecord | None, str]:
        """Update sticker fields with optional optimistic-lock ``expected_revision``."""
        patch: dict[str, Any] = {}
        if description is not None:
            patch["description"] = description
        if emotion_tags is not None:
            patch["emotion_tags"] = emotion_tags
        if usage_scenarios is not None:
            patch["usage_scenarios"] = usage_scenarios
        if ocr_text is not None:
            patch["ocr_text"] = ocr_text
        if category is not None:
            patch["category"] = category

        return await self._apply_sticker_patch_internal(
            sticker_id,
            patch=patch,
            expected_revision=expected_revision,
            enabled=enabled,
            reembed_if_missing=bool(patch),
        )

    async def update_sticker(
        self,
        sticker_id: int,
        *,
        description: str | None = None,
        emotion_tags: Sequence[str] | None = None,
        usage_scenarios: Sequence[str] | None = None,
        ocr_text: str | None = None,
        category: str | None = None,
        enabled: bool | None = None,
    ) -> StickerRecord | None:
        """Update sticker metadata/enabled flag and recompute embedding on edits."""
        updated, status = await self.update_sticker_with_revision(
            sticker_id,
            description=description,
            emotion_tags=emotion_tags,
            usage_scenarios=usage_scenarios,
            ocr_text=ocr_text,
            category=category,
            enabled=enabled,
            expected_revision=None,
        )
        return None if status == "not_found" else updated

    async def _unlink_preview_if_unreferenced(self, sha256: str) -> None:
        if await self._db.fetchone(
            "SELECT 1 FROM stickers WHERE sha256 = ? LIMIT 1", (sha256,)
        ):
            return
        for thumb_path in (
            sticker_preview_path(self._config.storage_dir, sha256),
            _legacy_sticker_preview_path(self._config.storage_dir, sha256),
        ):
            if thumb_path is None:
                continue
            try:
                await asyncio.to_thread(thumb_path.unlink, missing_ok=True)
            except OSError as exc:
                logger.warning(
                    "Failed to unlink sticker preview %s: %s", thumb_path, exc
                )

    async def _unlink_sticker_file_safely(self, raw_file_path: str) -> None:
        if not raw_file_path:
            return
        resolved = await asyncio.to_thread(
            resolve_sticker_file_path, raw_file_path, self._config.storage_dir
        )
        if resolved is None:
            return
        try:
            await asyncio.to_thread(resolved.unlink, missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to unlink sticker file %s: %s", resolved, exc)

    async def delete_sticker(
        self,
        sticker_id: int,
        *,
        remove_file_if_unreferenced: bool = True,
        record_rejection: bool = True,
    ) -> bool:
        """Delete a sticker row and optionally remove its unreferenced disk file."""
        cur = await self.get_sticker(sticker_id)
        if cur is None:
            return False
        res = await self._db.execute(
            "DELETE FROM stickers WHERE id = ?", (int(sticker_id),)
        )
        if res.rowcount == 0:
            return False
        if record_rejection and cur.sha256:
            await self.record_rejected_candidate(
                cur.sha256,
                dhash=cur.dhash,
                reason="user_deleted",
                expires_at=0,
            )
        if remove_file_if_unreferenced:
            sha_referenced = bool(
                cur.sha256
                and await self._db.fetchone(
                    "SELECT 1 FROM stickers WHERE sha256 = ? LIMIT 1", (cur.sha256,)
                )
            )
            if (
                cur.file_path
                and not sha_referenced
                and not await self._db.fetchone(
                    "SELECT 1 FROM stickers WHERE file_path = ? LIMIT 1",
                    (cur.file_path,),
                )
            ):
                await self._unlink_sticker_file_safely(cur.file_path)
            if cur.sha256 and not sha_referenced:
                await self._unlink_preview_if_unreferenced(cur.sha256)
        return True

    async def delete_stickers_batch(
        self,
        sticker_ids: Sequence[int],
        *,
        remove_file_if_unreferenced: bool = True,
        record_rejection: bool = True,
    ) -> list[int]:
        """Delete multiple stickers and clean up unreferenced files & previews."""
        unique_ids = list(dict.fromkeys(int(sid) for sid in sticker_ids))
        if not unique_ids:
            return []
        placeholders = ",".join("?" for _ in unique_ids)
        rows = await self._db.fetchall(
            f"SELECT id, sha256, dhash, file_path "
            f"FROM stickers WHERE id IN ({placeholders})",
            tuple(unique_ids),
        )
        if not rows:
            return []
        found_by_id = {int(r["id"]): r for r in rows}
        deleted_ids = [sid for sid in unique_ids if sid in found_by_id]
        del_placeholders = ",".join("?" for _ in deleted_ids)
        await self._db.execute(
            f"DELETE FROM stickers WHERE id IN ({del_placeholders})",
            tuple(deleted_ids),
        )
        if record_rejection:
            seen_rej: set[str] = set()
            for sid in deleted_ids:
                sha = str(found_by_id[sid]["sha256"] or "").strip()
                if not sha or sha in seen_rej:
                    continue
                seen_rej.add(sha)
                await self.record_rejected_candidate(
                    sha,
                    dhash=str(found_by_id[sid]["dhash"] or ""),
                    reason="user_deleted",
                    expires_at=0,
                )
        if remove_file_if_unreferenced:
            unique_file_pairs = list(
                dict.fromkeys(
                    (
                        str(found_by_id[sid]["file_path"] or ""),
                        str(found_by_id[sid]["sha256"] or ""),
                    )
                    for sid in deleted_ids
                    if found_by_id[sid]["file_path"]
                )
            )
            for fp, sha in unique_file_pairs:
                sha_referenced = bool(
                    sha
                    and await self._db.fetchone(
                        "SELECT 1 FROM stickers WHERE sha256 = ? LIMIT 1", (sha,)
                    )
                )
                if not sha_referenced and not await self._db.fetchone(
                    "SELECT 1 FROM stickers WHERE file_path = ? LIMIT 1", (fp,)
                ):
                    await self._unlink_sticker_file_safely(fp)

            unique_shas = list(
                dict.fromkeys(
                    str(found_by_id[sid]["sha256"] or "")
                    for sid in deleted_ids
                    if found_by_id[sid]["sha256"]
                )
            )
            for sha in unique_shas:
                await self._unlink_preview_if_unreferenced(sha)
        return deleted_ids

    async def set_sticker_pinned(
        self, sticker_id: int, pinned: bool
    ) -> StickerRecord | None:
        """Toggle the eviction-protection ``pinned`` flag on a sticker."""
        cur = await self.get_sticker(sticker_id)
        if cur is None:
            return None
        ts = int(self._time_fn())
        await self._db.execute(
            "UPDATE stickers SET pinned = ?, updated_at = ? WHERE id = ?",
            (int(bool(pinned)), ts, int(sticker_id)),
        )
        return await self.get_sticker(sticker_id)

    async def batch_update_stickers(
        self,
        ids: Sequence[int],
        *,
        pinned: bool | None = None,
        enabled: bool | None = None,
    ) -> tuple[int, list[StickerRecord]]:
        """Atomically update ``pinned`` and/or ``enabled`` for multiple stickers.

        Returns ``(updated_count, updated_records)`` ordered by the input IDs.
        """
        unique_ids = list(
            dict.fromkeys(
                int(sid)
                for sid in ids
                if isinstance(sid, int) and not isinstance(sid, bool) and sid > 0
            )
        )
        if not unique_ids or (pinned is None and enabled is None):
            return 0, []

        set_clauses: list[str] = []
        set_params: list[Any] = []
        if pinned is not None:
            set_clauses.append("pinned = ?")
            set_params.append(int(bool(pinned)))
        if enabled is not None:
            set_clauses.append("enabled = ?")
            set_params.append(int(bool(enabled)))
        set_clauses.append("updated_at = ?")
        set_params.append(int(self._time_fn()))

        cols = await self._select_cols()
        placeholders = ",".join("?" for _ in unique_ids)
        sql_update = (
            f"UPDATE stickers SET {', '.join(set_clauses)} WHERE id IN ({placeholders})"
        )
        sql_select = f"SELECT {cols} FROM stickers WHERE id IN ({placeholders})"

        async with self._db.transaction() as tx:
            res = await tx.execute(sql_update, tuple(set_params) + tuple(unique_ids))
            updated_count = max(0, int(res.rowcount or 0))
            rows = await tx.fetchall(sql_select, tuple(unique_ids))

        by_id = {int(r["id"]): _row_to_record(r) for r in rows}
        ordered = [by_id[sid] for sid in unique_ids if sid in by_id]
        return updated_count, ordered

    async def is_rejected_candidate(
        self,
        sha256: str,
        dhash: str = "",
        *,
        now: int | None = None,
    ) -> bool:
        """Return ``True`` if ``sha256`` or ``dhash`` is actively rejected."""
        digest = (sha256 or "").strip().lower()
        dhash_clean = (dhash or "").strip().lower()
        now_ts = int(now if now is not None else self._time_fn())
        if digest:
            row = await self._db.fetchone(
                "SELECT expires_at FROM sticker_rejected "
                "WHERE sha256 = ? AND (expires_at = 0 OR expires_at > ?)",
                (digest, now_ts),
            )
            if row is not None:
                return True
        if dhash_clean:
            thr = self._config.dhash_hamming_threshold
            rows = await self._db.fetchall(
                "SELECT dhash FROM sticker_rejected "
                "WHERE dhash != '' AND (expires_at = 0 OR expires_at > ?)",
                (now_ts,),
            )
            if any(_hamming_hex(dhash_clean, str(r["dhash"])) <= thr for r in rows):
                return True
        return False

    async def record_rejected_candidate(
        self,
        sha256: str,
        *,
        dhash: str = "",
        reason: str = "rejected",
        expires_at: int = 0,
        now: int | None = None,
    ) -> None:
        """Record a rejected or permanently user-deleted sticker candidate."""
        digest = (sha256 or "").strip().lower()
        if not digest:
            return
        dhash_clean = (dhash or "").strip().lower()
        ts = int(now if now is not None else self._time_fn())
        exp = max(0, int(expires_at))
        await self._db.execute(
            """
            INSERT INTO sticker_rejected (sha256, dhash, reason, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(sha256) DO UPDATE SET
                dhash = CASE
                    WHEN excluded.dhash != '' THEN excluded.dhash
                    ELSE sticker_rejected.dhash
                END,
                reason = CASE
                    WHEN sticker_rejected.expires_at = 0 AND excluded.expires_at != 0
                        THEN sticker_rejected.reason
                    ELSE excluded.reason
                END,
                created_at = excluded.created_at,
                expires_at = CASE
                    WHEN sticker_rejected.expires_at = 0 THEN 0
                    ELSE excluded.expires_at
                END
            """,
            (digest, dhash_clean, str(reason or "rejected")[:120], ts, exp),
        )

    async def unreject_candidate(self, sha256: str) -> bool:
        """Remove a ``sha256`` from ``sticker_rejected`` (e.g. manual re-import)."""
        digest = (sha256 or "").strip().lower()
        if not digest:
            return False
        res = await self._db.execute(
            "DELETE FROM sticker_rejected WHERE sha256 = ?", (digest,)
        )
        return res.rowcount > 0

    async def has_sticker_candidate(
        self,
        sha256: str,
        dhash: str = "",
        *,
        scope: str = "global",
    ) -> bool:
        """Return ``True`` if ``sha256`` or static ``dhash`` exists in ``scope``."""
        digest = (sha256 or "").strip().lower()
        if digest and await self._db.fetchone(
            "SELECT 1 FROM stickers WHERE sha256 = ? AND scope = ? LIMIT 1",
            (digest, scope),
        ):
            return True
        if dhash and await self._is_dup_dhash(dhash.strip().lower(), scope=scope):
            return True
        return False

    async def _maybe_gc_observations(self, now_ts: float) -> int:
        """Lazily prune observations older than 30 days (at most once / 6h)."""
        if getattr(self._db, "read_only", False):
            return 0
        if (
            self._last_obs_gc_ts > 0.0
            and (now_ts - self._last_obs_gc_ts) < _OBS_GC_INTERVAL_SECONDS
        ):
            return 0
        if not await self._has_sticker_observations():
            return 0
        self._last_obs_gc_ts = now_ts
        cutoff = int(now_ts) - _OBS_RETENTION_SECONDS
        res = await self._db.execute(
            "DELETE FROM sticker_observations WHERE last_seen_at < ?",
            (cutoff,),
        )
        return int(res.rowcount or 0)

    async def record_sticker_observation(
        self,
        group_id: str,
        sha256: str,
        speaker_id: str,
        *,
        now: int | None = None,
    ) -> tuple[int, int, bool]:
        """Record a group sticker sighting; return ``(speakers, count, promoted)``."""
        gid = str(group_id or "").strip()
        digest = (sha256 or "").strip().lower()
        uid = str(speaker_id or "").strip()
        if not gid or not digest or not uid:
            return 0, 0, False
        ts_f = float(now if now is not None else self._time_fn())
        ts = int(ts_f)
        async with self._db.transaction() as tx:
            row = await tx.fetchone(
                "SELECT speakers_json, seen_count, promoted_at "
                "FROM sticker_observations WHERE group_id = ? AND sha256 = ?",
                (gid, digest),
            )
            if row is None:
                speakers = [uid]
                seen_count = 1
                promoted = False
                await tx.execute(
                    "INSERT INTO sticker_observations ("
                    "group_id, sha256, speakers_json, seen_count, "
                    "first_seen_at, last_seen_at, promoted_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, NULL)",
                    (gid, digest, _dumps_list(speakers), seen_count, ts, ts),
                )
            else:
                speakers = list(_parse_str_tuple(row["speakers_json"]))
                if uid not in speakers and len(speakers) < _OBS_SPEAKER_CAP:
                    speakers.append(uid)
                seen_count = int(row["seen_count"] or 0) + 1
                promoted = row["promoted_at"] is not None
                await tx.execute(
                    "UPDATE sticker_observations "
                    "SET speakers_json = ?, seen_count = ?, last_seen_at = ? "
                    "WHERE group_id = ? AND sha256 = ?",
                    (_dumps_list(speakers), seen_count, ts, gid, digest),
                )
        await self._maybe_gc_observations(ts_f)
        return len(speakers), seen_count, promoted

    async def get_observation_stats(
        self,
        sha256: str,
        *,
        group_id: str | None = None,
    ) -> tuple[int, int, bool]:
        """Return ``(speaker_count, seen_count, promoted)`` for a sticker hash.

        When ``group_id`` is ``None`` (global scope), aggregates across all
        groups using an independent ``json_each`` subquery so ``SUM(seen_count)``
        is never multiplied by speaker fan-out.
        """
        digest = (sha256 or "").strip().lower()
        if not digest or not await self._has_sticker_observations():
            return 0, 0, False
        gid = str(group_id or "").strip() if group_id is not None else ""
        if gid:
            row = await self._db.fetchone(
                "SELECT speakers_json, seen_count, promoted_at "
                "FROM sticker_observations WHERE group_id = ? AND sha256 = ?",
                (gid, digest),
            )
            if row is None:
                return 0, 0, False
            speakers = _parse_str_tuple(row["speakers_json"])
            return (
                len(speakers),
                int(row["seen_count"] or 0),
                row["promoted_at"] is not None,
            )

        row = await self._db.fetchone(
            """
            SELECT
                COALESCE(SUM(seen_count), 0) AS total_seen,
                MAX(
                    CASE WHEN promoted_at IS NOT NULL THEN 1 ELSE 0 END
                ) AS any_promoted,
                (
                    SELECT COUNT(DISTINCT je.value)
                    FROM sticker_observations o2, json_each(o2.speakers_json) AS je
                    WHERE o2.sha256 = ?
                ) AS distinct_speakers
            FROM sticker_observations
            WHERE sha256 = ?
            """,
            (digest, digest),
        )
        if row is None:
            return 0, 0, False
        return (
            int(row["distinct_speakers"] or 0),
            int(row["total_seen"] or 0),
            bool(row["any_promoted"]),
        )

    async def mark_observation_promoted(
        self,
        group_id: str | None,
        sha256: str,
        *,
        now: int | None = None,
    ) -> None:
        """Mark sticker observation(s) as already evaluated/promoted.

        If ``group_id`` is ``None``, marks all group rows for ``sha256``.
        """
        digest = (sha256 or "").strip().lower()
        if not digest or not await self._has_sticker_observations():
            return
        ts = int(now if now is not None else self._time_fn())
        if group_id is None:
            await self._db.execute(
                "UPDATE sticker_observations SET promoted_at = ? WHERE sha256 = ?",
                (ts, digest),
            )
            return
        gid = str(group_id or "").strip()
        if not gid:
            return
        await self._db.execute(
            "UPDATE sticker_observations SET promoted_at = ? "
            "WHERE group_id = ? AND sha256 = ?",
            (ts, gid, digest),
        )

    async def mark_observation_promoted_all(
        self,
        sha256: str,
        *,
        now: int | None = None,
    ) -> None:
        """Mark all group observation rows for ``sha256`` as promoted."""
        await self.mark_observation_promoted(None, sha256, now=now)

    async def get_observation_counts_for_shas(
        self, shas: Sequence[str]
    ) -> dict[str, dict[str, int]]:
        """Batch-fetch group observation metrics for ``shas`` (zero N+1)."""
        if not shas or not await self._has_sticker_observations():
            return {}
        unique_shas = list(
            dict.fromkeys(
                norm for s in shas if (norm := normalize_identity_sha256(s)) is not None
            )
        )
        if not unique_shas:
            return {}
        result: dict[str, dict[str, int]] = {}
        chunk_size = 400
        for idx in range(0, len(unique_shas), chunk_size):
            chunk = unique_shas[idx : idx + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = await self._db.fetchall(
                f"""
                SELECT
                    o.sha256 AS sha256,
                    COALESCE(SUM(o.seen_count), 0) AS seen_count,
                    COUNT(*) AS group_count,
                    COALESCE(MAX(o.last_seen_at), 0) AS last_seen_at,
                    (
                        SELECT COUNT(DISTINCT je.value)
                        FROM sticker_observations o2, json_each(o2.speakers_json) AS je
                        WHERE o2.sha256 = o.sha256
                    ) AS speaker_count
                FROM sticker_observations o
                WHERE o.sha256 IN ({placeholders})
                GROUP BY o.sha256
                """,
                tuple(chunk),
            )
            for r in rows:
                sha = str(r["sha256"] or "").lower()
                if not sha:
                    continue
                result[sha] = {
                    "seen_count": int(r["seen_count"] or 0),
                    "speaker_count": int(r["speaker_count"] or 0),
                    "group_count": int(r["group_count"] or 0),
                    "last_seen_at": int(r["last_seen_at"] or 0),
                }
        return result

    async def count_hot_observations(self) -> int:
        """Return count of distinct observed sticker hashes (read-only safe)."""
        if not await self._has_sticker_observations():
            return 0
        row = await self._db.fetchone(
            "SELECT COUNT(DISTINCT sha256) AS cnt FROM sticker_observations"
        )
        return int(row["cnt"] or 0) if row is not None else 0

    async def list_hot_observations(
        self,
        *,
        group_id: str | None = None,
        status: str = "all",
        sort: str = "seen",
        limit: int = 100,
        now: int | None = None,
    ) -> tuple[list[dict[str, Any]], int, list[str]]:
        """Aggregate hot group sticker observations with real-time status.

        Read-only safe: returns ``([], 0, [])`` on legacy replay DBs lacking
        ``sticker_observations``.
        """
        if not await self._has_sticker_observations():
            return [], 0, []

        gid = str(group_id or "").strip() if group_id is not None else ""
        status_norm = str(status or "all").strip().lower()
        if status_norm not in {"all", "observing", "collected", "rejected"}:
            status_norm = "all"
        sort_norm = str(sort or "seen").strip().lower()
        if sort_norm not in {"seen", "speakers", "recent"}:
            sort_norm = "seen"
        eff_limit = max(1, min(500, int(limit)))
        now_ts = int(now if now is not None else self._time_fn())

        has_rejected = await self._has_sticker_rejected()
        has_img_cache = await self._has_image_cache()

        group_rows = await self._db.fetchall(
            "SELECT DISTINCT group_id FROM sticker_observations ORDER BY group_id ASC"
        )
        available_groups = [
            str(r["group_id"]) for r in group_rows if str(r["group_id"] or "").strip()
        ]

        params: list[Any] = []
        if gid:
            speaker_subquery = (
                "(SELECT COUNT(DISTINCT je.value) "
                "FROM sticker_observations o2, json_each(o2.speakers_json) AS je "
                "WHERE o2.sha256 = o.sha256 AND o2.group_id = ?)"
            )
            params.append(gid)
            agg_where = "WHERE o.group_id = ?"
            params.append(gid)
        else:
            speaker_subquery = (
                "(SELECT COUNT(DISTINCT je.value) "
                "FROM sticker_observations o2, json_each(o2.speakers_json) AS je "
                "WHERE o2.sha256 = o.sha256)"
            )
            agg_where = ""

        if has_rejected:
            rej_join = (
                "LEFT JOIN sticker_rejected rj "
                "ON rj.sha256 = agg.sha256 "
                "AND (rj.expires_at = 0 OR rj.expires_at > ?)"
            )
            params.append(now_ts)
            rej_cols = "rj.reason AS reject_reason, rj.expires_at AS reject_expires_at"
            status_expr = (
                "CASE "
                "WHEN st.sticker_id IS NOT NULL THEN 'collected' "
                "WHEN rj.sha256 IS NOT NULL THEN 'rejected' "
                "ELSE 'observing' "
                "END"
            )
        else:
            rej_join = ""
            rej_cols = "'' AS reject_reason, 0 AS reject_expires_at"
            status_expr = (
                "CASE "
                "WHEN st.sticker_id IS NOT NULL THEN 'collected' "
                "ELSE 'observing' "
                "END"
            )

        if has_img_cache:
            ic_join = "LEFT JOIN image_cache ic ON ic.sha256 = agg.sha256"
            ic_cols = (
                "COALESCE(ic.caption, '') AS caption, "
                "COALESCE(ic.ocr_text, '') AS ocr_text, "
                "COALESCE(ic.category, '') AS category"
            )
        else:
            ic_join = ""
            ic_cols = "'' AS caption, '' AS ocr_text, '' AS category"

        outer_where = ""
        if status_norm != "all":
            outer_where = "WHERE status = ?"
            params.append(status_norm)

        if sort_norm == "speakers":
            order_by = "speaker_count DESC, seen_count DESC, last_seen_at DESC"
        elif sort_norm == "recent":
            order_by = "last_seen_at DESC, seen_count DESC, speaker_count DESC"
        else:
            order_by = "seen_count DESC, speaker_count DESC, last_seen_at DESC"

        params.append(eff_limit)

        sql = f"""
            WITH agg AS (
                SELECT
                    o.sha256 AS sha256,
                    COALESCE(SUM(o.seen_count), 0) AS seen_count,
                    COUNT(*) AS group_count,
                    COALESCE(MIN(o.first_seen_at), 0) AS first_seen_at,
                    COALESCE(MAX(o.last_seen_at), 0) AS last_seen_at,
                    MAX(o.promoted_at) AS promoted_at,
                    COALESCE(
                        MAX(json_array_length(o.speakers_json)), 0
                    ) AS max_group_speakers,
                    {speaker_subquery} AS speaker_count,
                    json_group_array(
                        json_object(
                            'group_id', o.group_id,
                            'seen_count', o.seen_count,
                            'speaker_count', json_array_length(o.speakers_json),
                            'last_seen_at', o.last_seen_at
                        )
                    ) AS groups_json
                FROM sticker_observations o
                {agg_where}
                GROUP BY o.sha256
            ),
            joined AS (
                SELECT
                    agg.sha256,
                    agg.seen_count,
                    agg.group_count,
                    agg.first_seen_at,
                    agg.last_seen_at,
                    agg.promoted_at,
                    agg.max_group_speakers,
                    agg.speaker_count,
                    agg.groups_json,
                    st.sticker_id AS sticker_id,
                    st.sticker_enabled AS sticker_enabled,
                    {rej_cols},
                    {ic_cols},
                    {status_expr} AS status
                FROM agg
                LEFT JOIN (
                    SELECT
                        sha256,
                        MIN(id) AS sticker_id,
                        MAX(enabled) AS sticker_enabled
                    FROM stickers
                    GROUP BY sha256
                ) st ON st.sha256 = agg.sha256
                {rej_join}
                {ic_join}
            )
            SELECT
                *,
                COUNT(*) OVER() AS total_matched
            FROM joined
            {outer_where}
            ORDER BY {order_by}
            LIMIT ?
        """
        rows = await self._db.fetchall(sql, tuple(params))
        total_count = int(rows[0]["total_matched"] or 0) if rows else 0
        items: list[dict[str, Any]] = []
        for r in rows:
            raw_groups: list[dict[str, Any]] = []
            try:
                parsed_g = json.loads(str(r["groups_json"] or "[]"))
                if isinstance(parsed_g, list):
                    for g in parsed_g:
                        if (
                            isinstance(g, Mapping)
                            and str(g.get("group_id") or "").strip()
                        ):
                            raw_groups.append(
                                {
                                    "group_id": str(g["group_id"]).strip(),
                                    "seen_count": int(g.get("seen_count") or 0),
                                    "speaker_count": int(g.get("speaker_count") or 0),
                                    "last_seen_at": int(g.get("last_seen_at") or 0),
                                }
                            )
            except json.JSONDecodeError:
                raw_groups = []
            raw_groups.sort(
                key=lambda x: (-x["seen_count"], -x["last_seen_at"], x["group_id"])
            )
            sticker_id = int(r["sticker_id"]) if r["sticker_id"] is not None else None
            items.append(
                {
                    "sha256": str(r["sha256"] or "").lower(),
                    "seen_count": int(r["seen_count"] or 0),
                    "speaker_count": int(r["speaker_count"] or 0),
                    "speaker_capped": int(r["max_group_speakers"] or 0)
                    >= _OBS_SPEAKER_CAP,
                    "group_count": int(r["group_count"] or 0),
                    "groups": raw_groups,
                    "first_seen_at": int(r["first_seen_at"] or 0),
                    "last_seen_at": int(r["last_seen_at"] or 0),
                    "promoted_at": int(r["promoted_at"])
                    if r["promoted_at"] is not None
                    else None,
                    "status": str(r["status"] or "observing"),
                    "sticker_id": sticker_id,
                    "sticker_enabled": bool(r["sticker_enabled"])
                    if sticker_id is not None
                    else None,
                    "reject_reason": str(r["reject_reason"] or ""),
                    "reject_expires_at": int(r["reject_expires_at"] or 0),
                    "caption": str(r["caption"] or "").strip(),
                    "ocr_text": str(r["ocr_text"] or "").strip(),
                    "category": str(r["category"] or "").strip().lower(),
                }
            )
        return items, total_count, available_groups

    async def evict_auto_stickers_if_needed(
        self,
        *,
        max_auto: int | None = None,
        grace_days: int | None = None,
        now: int | None = None,
    ) -> list[int]:
        """Deterministically evict low-activity unpinned auto-collected stickers.

        Only counts and evicts ``source IN ('auto_tool', 'auto_popular')`` with
        ``pinned = 0`` that are past ``grace_days``. Never writes evicted items
        to ``sticker_rejected`` so future re-popularity can re-collect them.
        """
        cap = (
            max(1, int(max_auto))
            if max_auto is not None
            else max(1, int(self._config.max_auto_stickers))
        )
        grace = (
            max(0, int(grace_days))
            if grace_days is not None
            else max(0, int(self._config.auto_collect_evict_grace_days))
        )
        now_ts = int(now if now is not None else self._time_fn())
        rows = await self._db.fetchall(
            "SELECT id, use_count, created_at FROM stickers "
            "WHERE source IN ('auto_tool', 'auto_popular') AND pinned = 0"
        )
        if len(rows) <= cap:
            return []
        overflow = len(rows) - cap
        grace_sec = grace * 86400
        eligible: list[tuple[float, int, int, int]] = []
        for r in rows:
            created_at = int(r["created_at"] or 0)
            age_sec = max(0, now_ts - created_at)
            if age_sec < grace_sec:
                continue
            age_days = age_sec / 86400.0
            use_count = int(r["use_count"] or 0)
            score = use_count / (age_days + 7.0)
            eligible.append((score, use_count, created_at, int(r["id"])))
        if not eligible:
            return []
        eligible.sort()
        evict_ids = [item[3] for item in eligible[:overflow]]
        return await self.delete_stickers_batch(
            evict_ids,
            remove_file_if_unreferenced=True,
            record_rejection=False,
        )

    @staticmethod
    def _collect_missing_previews_sync(
        records: Sequence[StickerRecord], storage_dir: Path
    ) -> list[tuple[Path, str, str]]:
        seen_sha: set[str] = set()
        todo: list[tuple[Path, str, str]] = []
        for rec in records:
            if not rec.sha256 or rec.sha256 in seen_sha:
                continue
            seen_sha.add(rec.sha256)
            thumb = sticker_preview_path(storage_dir, rec.sha256)
            if thumb is None or thumb.is_file():
                continue
            src_path = resolve_sticker_file_path(rec.file_path, storage_dir)
            if src_path is None:
                continue
            todo.append((src_path, rec.sha256, rec.mime_type or "image/png"))
        return todo

    async def prewarm_preview_cache(self, *, concurrency: int = 2) -> int:
        """Gently pre-generate missing WebP preview thumbnails in the background."""
        records = await self.list_stickers(include_disabled=True)
        if not records:
            return 0
        storage_dir = self._config.storage_dir
        todo = await asyncio.to_thread(
            self._collect_missing_previews_sync, records, storage_dir
        )
        if not todo:
            return 0

        sem = asyncio.Semaphore(max(1, int(concurrency)))
        generated = 0

        async def _one(src_path: Path, sha: str, mime: str) -> None:
            nonlocal generated
            async with sem:
                res = await asyncio.to_thread(
                    get_or_create_sticker_preview_sync,
                    src_path,
                    storage_dir,
                    sha,
                    mime,
                )
                if res is not None and res[1] == "image/webp":
                    generated += 1

        await asyncio.gather(*(_one(p, s, m) for p, s, m in todo))
        return generated

    def start_prewarm_task(self, *, concurrency: int = 2) -> asyncio.Task[int] | None:
        """Start an idempotent background task to prewarm sticker preview cache."""
        if self._prewarm_task is not None and not self._prewarm_task.done():
            return self._prewarm_task

        async def _runner() -> int:
            try:
                return await self.prewarm_preview_cache(concurrency=concurrency)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "Background sticker preview prewarm failed.", exc_info=True
                )
                return 0

        task = asyncio.create_task(_runner(), name="spectra-sticker-preview-prewarm")
        self._prewarm_task = task
        return task

    async def record_used(
        self, sticker_ids: Sequence[int], *, now: int | None = None
    ) -> None:
        """Increment ``use_count`` and update ``last_used_at`` for sent stickers."""
        ts = int(now if now is not None else self._time_fn())
        for sid in sticker_ids:
            await self._db.execute(
                "UPDATE stickers SET use_count=use_count+1, "
                "last_used_at=?, updated_at=? WHERE id=?",
                (ts, ts, int(sid)),
            )

    async def import_meme_pack(
        self,
        pack_dir: Path,
        *,
        concurrency: int = 4,
        trusted: bool = False,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> StickerSyncResult:
        """Import a ``meme_manager`` directory pack into ``scope='global'``."""
        root = Path(pack_dir)
        pack_id, cat_descs, src_map, files = await asyncio.to_thread(
            _scan_pack_dir_sync, root
        )
        if not files:
            return StickerSyncResult()

        known = {
            str(r["sha256"])
            for r in await self._db.fetchall(
                "SELECT sha256 FROM stickers WHERE scope = 'global'"
            )
        }
        sem = asyncio.Semaphore(max(1, concurrency))
        counts = {"added": 0, "skipped": 0, "rejected": 0, "failed": 0}
        done = 0

        async def _one(fp: Path, cat: str) -> None:
            nonlocal done
            async with sem:
                try:
                    raw = await asyncio.to_thread(fp.read_bytes)
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest in known:
                        counts["skipped"] += 1
                    else:
                        parts = [
                            p
                            for p in (
                                cat,
                                cat_descs.get(cat, ""),
                                clean_meme_stem(fp.stem),
                            )
                            if p
                        ]
                        extra = src_map.get(str(fp.relative_to(root))) or src_map.get(
                            fp.name
                        )
                        if extra and extra not in parts:
                            parts.append(extra)
                        _, status = await self.add_sticker_bytes(
                            raw,
                            scope="global",
                            source="meme_pack",
                            pack_id=pack_id,
                            category=cat,
                            hint=" / ".join(parts),
                            use_vlm=True,
                            trusted=trusted,
                        )
                        counts[status] += 1
                        if status == "added":
                            known.add(digest)
                except Exception as exc:
                    logger.warning("Failed to import meme %s: %s", fp, exc)
                    counts["failed"] += 1
                finally:
                    done += 1
                    if on_progress is not None:
                        on_progress(done, len(files))

        await asyncio.gather(*(_one(p, c) for p, c in files))
        return StickerSyncResult(total=len(files), **counts)

    async def sync_qq_favorites(
        self, adapter: Any, *, self_id: str | None = None
    ) -> StickerSyncResult:
        """Fetch QQ custom favorite stickers from NapCat and ingest into ``global``."""
        items = await adapter.fetch_custom_face_detail(
            count=self._config.sync_qq_favorites_count, self_id=self_id
        )
        if not items:
            return StickerSyncResult()
        counts = {"added": 0, "skipped": 0, "rejected": 0, "failed": 0}
        http_client: httpx.AsyncClient | None = None
        try:
            for item in items:
                url = str(
                    item.get("url") or item.get("file") or item.get("src") or ""
                ).strip()
                if not url:
                    counts["failed"] += 1
                    continue
                try:
                    if self._captioner is not None:
                        raw = await self._captioner.load_image_bytes(url)
                    else:
                        http_client = http_client or httpx.AsyncClient(timeout=15.0)
                        resp = await http_client.get(url)
                        resp.raise_for_status()
                        raw = resp.content
                    res_id = str(
                        item.get("res_id")
                        or item.get("emoji_id")
                        or item.get("id")
                        or ""
                    ).strip()
                    md5 = str(item.get("md5") or item.get("file_md5") or "").strip()
                    _, status = await self.add_sticker_bytes(
                        raw,
                        scope="global",
                        source="qq_favorite",
                        qq_res_id=res_id,
                        qq_md5=md5,
                        use_vlm=True,
                        trusted=True,
                    )
                    counts[status] += 1
                except Exception as exc:
                    logger.warning("Failed to sync QQ favorite (%s): %s", url, exc)
                    counts["failed"] += 1
        finally:
            if http_client is not None:
                await http_client.aclose()
        return StickerSyncResult(total=len(items), **counts)

    async def _load_visible_stickers(
        self, *, group_id: str | None, user_id: str
    ) -> list[StickerRecord]:
        """Load enabled stickers visible in this chat, SHA-deduplicated."""
        cols = await self._select_cols()
        rows = await self._db.fetchall(
            f"SELECT {cols} FROM stickers "
            "WHERE enabled = 1 AND scope IN (?, ?) ORDER BY id ASC",
            self._scopes(group_id, user_id),
        )
        by_sha: dict[str, StickerRecord] = {}
        for row in rows:
            rec = _row_to_record(row)
            prev = by_sha.get(rec.sha256)
            if prev is None or (prev.scope == "global" and rec.scope != "global"):
                by_sha[rec.sha256] = rec
        return list(by_sha.values())

    def _is_in_cooldown(self, rec: StickerRecord, now_ts: int) -> bool:
        cd_sec = self._config.cooldown_seconds
        return (
            cd_sec > 0 and rec.last_used_at > 0 and (now_ts - rec.last_used_at) < cd_sec
        )

    async def search_stickers(
        self,
        query: str,
        *,
        group_id: str | None,
        user_id: str,
        top_k: int | None = None,
        now: int | None = None,
        exclude_cooldown: bool = False,
    ) -> list[StickerSearchHit]:
        """Recall enabled stickers using hybrid scoring and cooldown decay."""
        cleaned = query.strip()
        if not cleaned:
            return []
        visible = await self._load_visible_stickers(group_id=group_id, user_id=user_id)
        if not visible:
            return []

        now_ts = int(now if now is not None else self._time_fn())
        if exclude_cooldown:
            visible = [rec for rec in visible if not self._is_in_cooldown(rec, now_ts)]
            if not visible:
                return []

        q_emb = (
            await self._embedding_client.embed_one(
                cleaned,
                scene="embedding_sticker",
                text_type="query",
                dimensions=self._resolve_target_dimensions(),
            )
            if self._embedding_client is not None
            else None
        )
        q_vec = unpack_vector(q_emb.blob) if q_emb is not None else None
        q_model = (
            sticker_embedding_model_tag(q_emb.model_tag) if q_emb is not None else ""
        )
        min_sim = max(0.01, self._config.min_similarity)
        cd_sec, cd_min = self._config.cooldown_seconds, self._config.cooldown_min_factor

        hits: list[StickerSearchHit] = []
        for rec in visible:
            lex = _lexical_score(cleaned, build_sticker_retrieval_text(rec))
            if (
                q_vec is not None
                and rec.embedding is not None
                and rec.embedding_model == q_model
            ):
                try:
                    vec = cosine_similarity(q_vec, unpack_vector(rec.embedding))
                    raw_score = 0.75 * max(0.0, vec) + 0.25 * lex
                except ValueError:
                    raw_score = lex
            else:
                raw_score = lex
            if raw_score < min_sim:
                continue

            cd_factor = 1.0
            if cd_sec > 0 and rec.last_used_at > 0:
                elapsed = max(0, now_ts - rec.last_used_at)
                if elapsed < cd_sec:
                    cd_factor = cd_min + (1.0 - cd_min) * (elapsed / cd_sec)
            hits.append(
                StickerSearchHit(rec, raw_score * cd_factor, raw_score, cd_factor)
            )

        hits.sort(key=lambda h: (-h.score, -h.raw_score, h.record.id))
        return hits[: max(1, top_k if top_k is not None else self._config.recall_top_k)]

    async def resolve_stickers_for_queries(
        self,
        queries: Sequence[str],
        *,
        group_id: str | None,
        user_id: str,
        jev_client: JevClient | None = None,
        reply_text: str = "",
        recent_messages: Sequence[str] = (),
        max_stickers: int | None = None,
        now: int | None = None,
        debug_out: list[dict[str, Any]] | None = None,
    ) -> list[StickerRecord]:
        """Resolve extracted ``&&query&&`` intents into stickers via adaptive Jev.

        - Hard-excludes stickers still within ``cooldown_seconds``.
        - When ``jev_select_enabled=True`` and ``jev_client is not None``:
          - If available pool size ``<= STICKER_FULL_JEV_THRESHOLD`` (48),
            skips vector search and sends the entire available pool directly to
            a single Jev Choice call.
          - Otherwise runs wide recall (``top_k=recall_top_k``, default 24) and
            passes those candidates to a single Jev Choice call.
          - On Jev degradation / ``none`` / missing ``jev_client``, safely
            returns no sticker instead of blindly picking Top-1.
        - Only when ``jev_select_enabled=False`` does it pick recall Top-1.
        """
        cap = (
            max_stickers
            if max_stickers is not None
            else self._config.max_stickers_per_turn
        )
        if cap <= 0 or not queries:
            return []

        now_ts = int(now if now is not None else self._time_fn())
        visible_pool = await self._load_visible_stickers(
            group_id=group_id, user_id=user_id
        )
        non_cooldown_pool = [
            rec for rec in visible_pool if not self._is_in_cooldown(rec, now_ts)
        ]

        chosen: list[StickerRecord] = []
        seen_shas: set[str] = set()
        wide_top_k = max(1, self._config.recall_top_k)

        for query in queries:
            if len(chosen) >= cap:
                break
            available = [r for r in non_cooldown_pool if r.sha256 not in seen_shas]
            if not available:
                if debug_out is not None:
                    debug_out.append(
                        {
                            "query": query,
                            "mode": "empty",
                            "candidates": [],
                            "selected_id": None,
                        }
                    )
                continue

            if self._config.jev_select_enabled:
                if jev_client is None:
                    if debug_out is not None:
                        debug_out.append(
                            {
                                "query": query,
                                "mode": "jev_unavailable",
                                "candidates": [],
                                "selected_key": "none",
                                "selected_id": None,
                                "degraded": True,
                            }
                        )
                    continue

                if len(available) <= STICKER_FULL_JEV_THRESHOLD:
                    mode = "full_jev"
                    cand_records = available
                    cand_scores: dict[int, float | None] = {
                        r.id: None for r in cand_records
                    }
                else:
                    mode = "recall_jev"
                    hits = [
                        h
                        for h in await self.search_stickers(
                            query,
                            group_id=group_id,
                            user_id=user_id,
                            top_k=wide_top_k,
                            now=now_ts,
                            exclude_cooldown=True,
                        )
                        if h.record.sha256 not in seen_shas
                    ]
                    if not hits:
                        if debug_out is not None:
                            debug_out.append(
                                {
                                    "query": query,
                                    "mode": mode,
                                    "candidates": [],
                                    "selected_key": "none",
                                    "selected_id": None,
                                }
                            )
                        continue
                    cand_records = [h.record for h in hits]
                    cand_scores = {h.record.id: round(h.score, 4) for h in hits}

                jev_debug: dict[str, Any] = {}
                sel = await jev_client.select_sticker(
                    query=query,
                    reply_text=reply_text,
                    candidates=[r.to_jev_candidate() for r in cand_records],
                    recent_messages=recent_messages,
                    instructions=self._config.prompts.jev_select_instructions,
                    none_criteria=self._config.prompts.jev_none_criteria,
                    debug_out=jev_debug if debug_out is not None else None,
                )
                rec = (
                    cand_records[sel.selected_index]
                    if not sel.degraded
                    and sel.selected_index is not None
                    and 0 <= sel.selected_index < len(cand_records)
                    else None
                )
                if debug_out is not None:
                    debug_out.append(
                        {
                            "query": query,
                            "mode": mode,
                            "candidates": [
                                {
                                    "id": r.id,
                                    "description": r.description,
                                    "score": cand_scores.get(r.id),
                                }
                                for r in cand_records
                            ],
                            "selected_key": sel.selected_key,
                            "probability": sel.probability,
                            "degraded": sel.degraded,
                            "selected_id": rec.id if rec is not None else None,
                            "jev": jev_debug,
                        }
                    )
            else:
                hits = [
                    h
                    for h in await self.search_stickers(
                        query,
                        group_id=group_id,
                        user_id=user_id,
                        top_k=wide_top_k,
                        now=now_ts,
                        exclude_cooldown=True,
                    )
                    if h.record.sha256 not in seen_shas
                ]
                if not hits:
                    if debug_out is not None:
                        debug_out.append(
                            {
                                "query": query,
                                "mode": "recall_top1",
                                "candidates": [],
                                "selected_id": None,
                            }
                        )
                    continue
                rec = hits[0].record
                if debug_out is not None:
                    debug_out.append(
                        {
                            "query": query,
                            "mode": "recall_top1",
                            "candidates": [
                                {
                                    "id": h.record.id,
                                    "description": h.record.description,
                                    "score": round(h.score, 4),
                                }
                                for h in hits
                            ],
                            "selected_id": rec.id,
                            "jev": None,
                        }
                    )

            if rec is not None:
                seen_shas.add(rec.sha256)
                chosen.append(rec)
        return chosen


def build_collect_sticker_tool(
    sticker_store: StickerStore,
    *,
    group_id: str | None,
    user_id: str,
    collector: Any = None,
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> ToolSpec:
    """Build the ``collect_sticker`` :class:`ToolSpec` for active sticker collection."""
    from spectra.sticker_collector import build_collect_sticker_tool_impl

    return build_collect_sticker_tool_impl(
        sticker_store,
        group_id=group_id,
        user_id=user_id,
        collector=collector,
        on_result=on_result,
    )
