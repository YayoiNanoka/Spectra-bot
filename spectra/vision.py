"""Vision image captioner with 4x4 animated montage and SQLite cache.

Image preprocessing, constants, and byte-budget encoding directly follow
AstrBot's ``media_utils.py``. Owns the ``image_cache`` SQLite table via
:meth:`spectra.db.Database.migrate`.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import copy
import hashlib
import io
import json
import logging
import math
import os
import re
import ssl
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from urllib.request import url2pathname

import httpx
import openai
from openai import AsyncOpenAI
from PIL import Image, ImageOps, UnidentifiedImageError
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from tenacity.wait import wait_base

from spectra.config import (
    DEFAULT_MONTAGE_PROMPT_NOTE,
    DEFAULT_VISION_CLASSIFY_PROMPT,
    DEFAULT_VISION_MEME_PROMPT,
    DEFAULT_VISION_NSFW_PROMPT,
    DEFAULT_VISION_OTHER_PROMPT,
    DEFAULT_VISION_PROMPT,
    DEFAULT_VISION_STICKER_PROMPT,
    VisionConfig,
)
from spectra.db import Database
from spectra.model_transport import emit_openai_sdk_call, parse_token_usage
from spectra.providers import OpenAICompatProfile, resolve_openai_compat
from spectra.usage import UsageCallback, UsageRecord, emit_usage

logger = logging.getLogger(__name__)

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE image_cache (
        sha256 TEXT PRIMARY KEY,
        caption TEXT NOT NULL,
        updated_at INTEGER NOT NULL
    );
    """,
    """
    ALTER TABLE image_cache ADD COLUMN category TEXT NOT NULL DEFAULT '';
    ALTER TABLE image_cache ADD COLUMN ocr_text TEXT NOT NULL DEFAULT '';
    ALTER TABLE image_cache ADD COLUMN prompt_hash TEXT NOT NULL DEFAULT '';
    """,
)

# Constants matched directly from AstrBot's media_utils.py.
IMAGE_COMPRESS_DEFAULT_MAX_SIZE = 1280
MODEL_IMAGE_MAX_INPUT_BYTES = 64 * 1024 * 1024
MODEL_IMAGE_MAX_BYTES = 512 * 1024
ANIMATED_MONTAGE_GRID = 4
ANIMATED_MONTAGE_FRAME_COUNT = ANIMATED_MONTAGE_GRID * ANIMATED_MONTAGE_GRID

MEDIA_CACHE_MAX_EDGE = 640
MEDIA_CACHE_ANIM_PASSTHROUGH_BYTES = 1024 * 1024
MEDIA_CACHE_MAX_FILES = 500
MEDIA_CACHE_RETENTION_DAYS = 30
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_MEDIA_EXT_TO_MIME: dict[str, str] = {
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def resolve_media_cache_dir(db_path: Path | str | None) -> Path | None:
    """Derive ``<db_dir>/media_cache`` from a SQLite database path."""
    if db_path is None:
        return None
    raw = str(db_path).strip()
    if not raw or raw == ":memory:":
        return None
    return Path(raw).parent / "media_cache"


def find_cached_media_file(
    cache_dir: Path | None,
    sha256: str,
) -> tuple[Path, str] | None:
    """Locate a cached media thumbnail by validated 64-char lowercase SHA-256."""
    if cache_dir is None or not isinstance(sha256, str):
        return None
    if not _SHA256_HEX_RE.fullmatch(sha256):
        return None
    if not cache_dir.is_dir():
        return None
    root = cache_dir.resolve()
    for ext, mime in _MEDIA_EXT_TO_MIME.items():
        candidate = (cache_dir / f"{sha256}{ext}").resolve()
        if candidate.parent != root:
            continue
        if candidate.is_file():
            return candidate, mime
    return None


def prune_media_cache_sync(
    cache_dir: Path,
    *,
    max_files: int = MEDIA_CACHE_MAX_FILES,
    retention_days: int = MEDIA_CACHE_RETENTION_DAYS,
) -> int:
    """Prune expired or excess files from ``cache_dir`` (oldest mtime first)."""
    if not cache_dir.is_dir():
        return 0
    now = time.time()
    cutoff = now - max(0, int(retention_days)) * 86400 if retention_days > 0 else 0.0
    entries: list[tuple[float, Path]] = []
    removed = 0
    for child in cache_dir.iterdir():
        if not child.is_file() or child.suffix.lower() not in _MEDIA_EXT_TO_MIME:
            continue
        try:
            mtime = child.stat().st_mtime
        except OSError:
            continue
        if cutoff > 0 and mtime < cutoff:
            try:
                child.unlink()
                removed += 1
            except OSError:
                pass
            continue
        entries.append((mtime, child))
    cap = max(1, int(max_files))
    if len(entries) > cap:
        entries.sort(key=lambda item: item[0])
        for _, path in entries[: len(entries) - cap]:
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def save_media_cache_sync(
    cache_dir: Path,
    raw_bytes: bytes,
    *,
    sha256: str | None = None,
    max_edge: int = MEDIA_CACHE_MAX_EDGE,
    max_anim_bytes: int = MEDIA_CACHE_ANIM_PASSTHROUGH_BYTES,
    max_files: int = MEDIA_CACHE_MAX_FILES,
    retention_days: int = MEDIA_CACHE_RETENTION_DAYS,
) -> tuple[str, str]:
    """Persist a lightweight thumbnail (or <=1MB animated GIF/WebP) to ``cache_dir``."""
    digest = (sha256 or hashlib.sha256(raw_bytes).hexdigest()).lower()
    if not _SHA256_HEX_RE.fullmatch(digest):
        raise ValueError(f"Invalid SHA-256 digest: {digest!r}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = find_cached_media_file(cache_dir, digest)
    if existing is not None:
        existing_path, existing_mime = existing
        try:
            os.utime(existing_path, None)
        except OSError:
            pass
        return digest, existing_mime

    out_bytes: bytes
    ext: str
    mime_type: str
    with Image.open(io.BytesIO(raw_bytes)) as img:
        n_frames = int(getattr(img, "n_frames", 1))
        fmt = (img.format or "").upper()
        if n_frames > 1 and fmt in {"GIF", "WEBP"} and len(raw_bytes) <= max_anim_bytes:
            out_bytes = raw_bytes
            ext = ".gif" if fmt == "GIF" else ".webp"
            mime_type = "image/gif" if fmt == "GIF" else "image/webp"
        else:
            img.seek(0)
            oriented = ImageOps.exif_transpose(img)
            try:
                has_alpha = (
                    "A" in oriented.getbands() or "transparency" in oriented.info
                )
                prepared = (
                    oriented.convert("RGBA") if has_alpha else oriented.convert("RGB")
                )
                try:
                    prepared.thumbnail(
                        (max(1, int(max_edge)), max(1, int(max_edge))),
                        Image.Resampling.LANCZOS,
                    )
                    prepared.info.clear()
                    with io.BytesIO() as buf:
                        if has_alpha:
                            prepared.save(buf, "PNG", optimize=True)
                            ext = ".png"
                            mime_type = "image/png"
                        else:
                            prepared.save(buf, "JPEG", quality=82, optimize=True)
                            ext = ".jpg"
                            mime_type = "image/jpeg"
                        out_bytes = buf.getvalue()
                finally:
                    if prepared is not oriented:
                        prepared.close()
            finally:
                if oriented is not img:
                    oriented.close()

    target = cache_dir / f"{digest}{ext}"
    tmp_path = cache_dir / f".{digest}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        tmp_path.write_bytes(out_bytes)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    prune_media_cache_sync(
        cache_dir,
        max_files=max_files,
        retention_days=retention_days,
    )
    return digest, mime_type


_MONTAGE_PROMPT_NOTE = DEFAULT_MONTAGE_PROMPT_NOTE
_TRANSIENT_OPENAI_ERRORS = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)


class _ImageTooLargeError(ValueError):
    """Raised when an input image exceeds ``MODEL_IMAGE_MAX_INPUT_BYTES``."""


def _read_local_file_sync(path: Path, max_bytes: int) -> bytes:
    """Read a regular local file with a strict upper bound in a worker thread."""
    if not path.is_file():
        raise FileNotFoundError(f"Local image file does not exist: {path}")
    with path.open("rb") as f:
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise _ImageTooLargeError(
            f"Local image exceeds MODEL_IMAGE_MAX_INPUT_BYTES ({max_bytes})."
        )
    return data


def _even_frame_indices(total_frames: int, max_frames: int) -> list[int]:
    """Pick evenly spaced animation frames, including both endpoints.

    Args:
        total_frames: Number of animation frames, excluding an independent cover.
        max_frames: Maximum number of frames to select.

    Returns:
        Ascending, unique frame indices.
    """
    count = min(max_frames, total_frames)
    if count <= 1:
        return [0]
    return sorted({round(i * (total_frames - 1) / (count - 1)) for i in range(count)})


def _encode_image_frame_bytes(
    image: Image.Image,
    max_size: int | None = None,
) -> tuple[bytes, str]:
    """Encode an owned frame below ``MODEL_IMAGE_MAX_BYTES`` preserving transparency.

    Directly mirrors AstrBot's ``_encode_image_frame_bytes``.

    Args:
        image: Decoded frame owned by the caller; its pixels and metadata may change.
        max_size: Optional longest-edge limit; smaller images are not enlarged.

    Returns:
        Tuple of ``(encoded_bytes, mime_type)`` strictly below
        ``MODEL_IMAGE_MAX_BYTES``.

    Raises:
        ValueError: If the image cannot fit the byte limit even at one pixel.
    """
    ImageOps.exif_transpose(image, in_place=True)
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    icc_profile = image.info.get("icc_profile")
    if image.mode not in {"RGB", "RGBA", "L", "LA", "P", "1", "I", "I;16"}:
        # A source profile is invalid after a color-space conversion such as CMYK.
        icc_profile = None
    prepared = image
    try:
        if has_alpha:
            if image.mode != "RGBA":
                prepared = image.convert("RGBA")
        elif image.mode not in {"RGB", "L", "I", "I;16"}:
            prepared = image.convert("L" if image.mode == "1" else "RGB")
        if max_size is not None:
            prepared.thumbnail(
                (max_size, max_size),
                Image.Resampling.LANCZOS,
                reducing_gap=None if prepared.mode == "I;16" else 2.0,
            )
        if prepared.mode in {"I", "I;16"}:
            # Normalize high-bit-depth pixels instead of clipping them to 255.
            low, high = prepared.getextrema()
            if (
                isinstance(low, int | float)
                and isinstance(high, int | float)
                and high > low
            ):
                with prepared.point(
                    lambda v: (v - low) * (255.0 / (high - low))
                ) as scaled:
                    prepared = scaled.convert("L")
            else:
                prepared = prepared.convert("L")
        # Do not carry EXIF, text chunks, or other unbounded metadata into previews.
        prepared.info.clear()
        save_kwargs: dict[str, Any] = (
            {"icc_profile": icc_profile} if icc_profile else {}
        )
        mime_type = "image/png" if has_alpha else "image/jpeg"
        while True:
            with io.BytesIO() as buffer:
                if has_alpha:
                    prepared.save(buffer, "PNG", **save_kwargs)
                else:
                    prepared.save(
                        buffer, "JPEG", quality=85, optimize=True, **save_kwargs
                    )
                data = buffer.getvalue()
            if len(data) < MODEL_IMAGE_MAX_BYTES:
                return data, mime_type
            if save_kwargs:
                # Oversized profiles must not defeat the byte limit.
                save_kwargs.clear()
                continue
            if prepared.size == (1, 1):
                raise ValueError("Image cannot fit the model input byte limit")
            scale = min(
                0.85,
                math.sqrt((MODEL_IMAGE_MAX_BYTES - 1) / len(data)) * 0.95,
            )
            prepared.thumbnail(
                (
                    max(1, int(prepared.width * scale)),
                    max(1, int(prepared.height * scale)),
                ),
                Image.Resampling.LANCZOS,
            )
    finally:
        if prepared is not image:
            prepared.close()


def _extract_animation_montage_sync(image: Image.Image, max_size: int) -> bytes:
    """Tile evenly spaced animation frames into one white 4x4 JPEG preview.

    Directly mirrors AstrBot's ``_extract_animation_montage_sync``.

    Args:
        image: Opened animation owned by the caller.
        max_size: Longest-edge limit of the montage, without upscaling.

    Returns:
        JPEG bytes strictly below ``MODEL_IMAGE_MAX_BYTES`` with unused cells white.
    """
    total_frames = int(getattr(image, "n_frames", 1))
    # APNG's independent default image is a cover, not an animation frame.
    first_frame = 1 if image.info.get("default_image", False) else 0
    frame_indices = [
        first_frame + index
        for index in _even_frame_indices(
            total_frames - first_frame,
            ANIMATED_MONTAGE_FRAME_COUNT,
        )
    ]
    image.seek(first_frame)
    oriented_first = ImageOps.exif_transpose(image)
    try:
        display_size = oriented_first.size
    finally:
        if oriented_first is not image:
            oriented_first.close()

    # Floor the per-cell scale so the montage never exceeds max_size.
    longest_edge = max(display_size) * ANIMATED_MONTAGE_GRID
    scale = min(1.0, max(max_size, 1) / longest_edge)
    cell_size = (
        max(1, int(display_size[0] * scale)),
        max(1, int(display_size[1] * scale)),
    )
    canvas = Image.new(
        "RGB",
        (
            cell_size[0] * ANIMATED_MONTAGE_GRID,
            cell_size[1] * ANIMATED_MONTAGE_GRID,
        ),
        (255, 255, 255),
    )
    try:
        for out_index, frame_index in enumerate(frame_indices):
            image.seek(frame_index)
            oriented = ImageOps.exif_transpose(image)
            try:
                with oriented.convert("RGBA") as frame:
                    resized = frame
                    try:
                        if frame.size != cell_size:
                            resized = frame.resize(
                                cell_size,
                                Image.Resampling.LANCZOS,
                            )
                        # Alpha shows the white canvas through transparent pixels.
                        canvas.paste(
                            resized,
                            (
                                (out_index % ANIMATED_MONTAGE_GRID) * cell_size[0],
                                (out_index // ANIMATED_MONTAGE_GRID) * cell_size[1],
                            ),
                            resized,
                        )
                    finally:
                        if resized is not frame:
                            resized.close()
            finally:
                if oriented is not image:
                    oriented.close()
        encoded, _ = _encode_image_frame_bytes(canvas)
    finally:
        canvas.close()
    return encoded


def prepare_image_sync(
    source_bytes: bytes,
    max_size: int = IMAGE_COMPRESS_DEFAULT_MAX_SIZE,
) -> tuple[bytes, str, bool]:
    """Decode and prepare raw image bytes for vision model submission.

    Directly mirrors AstrBot's ``_prepare_model_image_sync``. Animated images
    become a white 4x4 JPEG montage; compliant static PNG/JPEG images below
    ``MODEL_IMAGE_MAX_BYTES`` with normal EXIF orientation pass through as-is;
    other static images are oriented, downscaled, and re-encoded strictly below
    ``MODEL_IMAGE_MAX_BYTES``.

    Args:
        source_bytes: Raw image file bytes.
        max_size: Maximum longest edge in pixels for still images and montages.

    Returns:
        Tuple of ``(encoded_bytes, mime_type, is_montage)``.

    Raises:
        PIL.UnidentifiedImageError: If bytes cannot be recognized as an image.
        PIL.Image.DecompressionBombError: If Pillow's built-in bomb limit trips.
        OSError: If decoding fails.
        ValueError: If ``max_size`` is invalid or image cannot fit byte limit.
    """
    if max_size < 1:
        raise ValueError(f"max_size must be >= 1, got {max_size}.")

    with Image.open(io.BytesIO(source_bytes)) as image:
        if getattr(image, "n_frames", 1) > 1:
            return _extract_animation_montage_sync(image, max_size), "image/jpeg", True
        if (
            image.format in {"PNG", "JPEG"}
            and len(source_bytes) < MODEL_IMAGE_MAX_BYTES
            and max(image.size) <= max_size
            and image.getexif().get(274, 1) == 1
        ):
            # Validate even byte-identical passthroughs without decoding twice.
            image.load()
            mime_type = "image/png" if image.format == "PNG" else "image/jpeg"
            return source_bytes, mime_type, False
        encoded_bytes, mime_type = _encode_image_frame_bytes(image, max_size)
        return encoded_bytes, mime_type, False


def _decode_base64_payload(payload: str, max_input_bytes: int) -> bytes:
    """Decode base64 payload with size guard and missing-padding tolerance."""
    compact = "".join(payload.split())
    if (len(compact) * 3) // 4 > max_input_bytes + 3:
        raise _ImageTooLargeError("Base64 image payload exceeds input byte limit.")
    rem = len(compact) % 4
    if rem:
        compact += "=" * (4 - rem)
    try:
        decoded = base64.b64decode(compact)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image payload.") from exc
    if len(decoded) > max_input_bytes:
        raise _ImageTooLargeError("Decoded image exceeds input byte limit.")
    return decoded


def _file_uri_to_path(file_uri: str) -> Path:
    parsed = urlparse(file_uri)
    path = url2pathname(parsed.path or "")
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        path = url2pathname(f"//{parsed.netloc}{parsed.path or ''}")
    elif os.name != "nt" and path.startswith("//"):
        path = "/" + path.lstrip("/")
    return Path(path)


def _is_ssl_error(exc: BaseException) -> bool:
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLError):
            return True
        if "CERTIFICATE_VERIFY_FAILED" in str(cur):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


_CAPTION_CHAR_COUNT_SUFFIX_RE = re.compile(r"[（(]\s*(?:约|共)?\s*\d+\s*字\s*[）)]\s*$")
_VLM_REFUSAL_MARKERS: tuple[str, ...] = (
    "无法协助描述",
    "无法描述此图",
    "无法描述该图",
    "无法处理此图",
    "无法满足该请求",
    "抱歉，我无法",
    "抱歉,我无法",
    "i cannot assist",
    "i can't assist",
    "sorry, i can't",
    "sorry, i cannot",
    "i'm sorry, i can't",
    "i'm sorry, i cannot",
    "cannot describe this image",
    "can't describe this image",
    "unable to describe this image",
)


def _is_vlm_refusal(text: str) -> bool:
    """Return ``True`` when ``text`` looks like a VLM safety refusal message."""
    low = " ".join(text.split()).strip().lower()
    if not low:
        return False
    return any(marker in low for marker in _VLM_REFUSAL_MARKERS)


def _normalize_caption(raw: str) -> str:
    """Collapse whitespace/newlines, strip outer brackets and char-count suffixes."""
    text = " ".join(raw.split()).strip()
    while len(text) >= 2 and (
        (text[0] == "[" and text[-1] == "]") or (text[0] == "【" and text[-1] == "】")
    ):
        text = text[1:-1].strip()
    text = _CAPTION_CHAR_COUNT_SUFFIX_RE.sub("", text).strip()
    return text


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts)
    return ""


ImageCategory = Literal["sticker", "meme", "nsfw", "other"]

_VALID_CATEGORIES: frozenset[str] = frozenset({"sticker", "meme", "nsfw", "other"})
_CATEGORY_ALIASES: dict[str, ImageCategory] = {
    "sticker": "sticker",
    "表情包": "sticker",
    "表情": "sticker",
    "emoji": "sticker",
    "emote": "sticker",
    "斗图": "sticker",
    "反应图": "sticker",
    "meme": "meme",
    "梗图": "meme",
    "搞笑": "meme",
    "沙雕": "meme",
    "comic": "meme",
    "funny": "meme",
    "nsfw": "nsfw",
    "色图": "nsfw",
    "擦边": "nsfw",
    "r18": "nsfw",
    "ecchi": "nsfw",
    "explicit": "nsfw",
    "other": "other",
    "其他": "other",
    "screenshot": "other",
    "photo": "other",
    "normal": "other",
    "general": "other",
}
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


@dataclass(slots=True, frozen=True)
class ImageCaptionResult:
    """Structured 4-category vision analysis result for an inbound image."""

    category: ImageCategory
    summary: str
    ocr_text: str = ""

    def format_tag(self, *, nsfw_mode: str = "sanitized") -> str:
        """Render the context tag injected into inbound message text."""
        summary = _normalize_caption(self.summary)
        ocr = _normalize_caption(self.ocr_text)
        if self.category == "sticker":
            if summary:
                if ocr and ocr not in summary:
                    return f"[表情包: {summary}（配字：{ocr}）]"
                return f"[表情包: {summary}]"
            if ocr:
                return f"[表情包: {ocr}]"
            return "[表情包]"
        if self.category == "meme":
            if summary:
                if ocr and ocr not in summary:
                    return f"[梗图: {summary}（配字：{ocr}）]"
                return f"[梗图: {summary}]"
            if ocr:
                return f"[梗图: {ocr}]"
            return "[梗图]"
        if self.category == "nsfw":
            if nsfw_mode == "placeholder":
                return "[擦边/色图]"
            if summary:
                return f"[擦边/色图: {summary}]"
            return "[擦边/色图]"
        if summary:
            if ocr and ocr not in summary:
                return f"[图片: {summary}（图中文字：{ocr}）]"
            return f"[图片: {summary}]"
        if ocr:
            return f"[图片: {ocr}]"
        return "[图片]"


def _compute_prompt_hash(*parts: str) -> str:
    """Return a stable 16-hex-char fingerprint for effective vision prompts."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


def _normalize_category(raw: Any) -> ImageCategory:
    key = str(raw or "").strip().lower()
    return _CATEGORY_ALIASES.get(key, "other")


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    match = _FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _parse_typed_caption(raw: str) -> ImageCaptionResult | None:
    """Parse VLM JSON response into :class:`ImageCaptionResult`.

    Gracefully degrades plain non-JSON text to ``category="other"``.
    """
    cleaned = _strip_json_fences(raw)
    if not cleaned:
        return None
    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                parsed = None
    if isinstance(parsed, dict):
        category = _normalize_category(parsed.get("category"))
        summary = _normalize_caption(str(parsed.get("summary") or ""))
        ocr_text = _normalize_caption(str(parsed.get("ocr_text") or ""))
        if not summary and not ocr_text and category != "nsfw":
            return None
        return ImageCaptionResult(
            category=category,
            summary=summary,
            ocr_text=ocr_text,
        )
    fallback = _normalize_caption(raw)
    if not fallback:
        return None
    return ImageCaptionResult(category="other", summary=fallback)


class ImageCaptioner:
    """Downloads, preprocesses, caches, and captions images via an OpenAI vision model.

    Args:
        db: Connected :class:`spectra.db.Database` instance.
        config: Vision captioner configuration.
        http_client: Optional externally managed :class:`httpx.AsyncClient`.
        openai_client: Optional externally managed :class:`openai.AsyncOpenAI`.
        retry_wait: Optional tenacity wait strategy override (useful in tests).
    """

    def __init__(
        self,
        db: Database,
        config: VisionConfig,
        http_client: httpx.AsyncClient | None = None,
        openai_client: AsyncOpenAI | None = None,
        *,
        retry_wait: wait_base | None = None,
        media_cache_dir: Path | None = None,
        usage_callback: UsageCallback | None = None,
    ) -> None:
        self._db = db
        self._config = config
        self._usage_callback = usage_callback
        self._media_cache_dir: Path | None = (
            media_cache_dir
            if media_cache_dir is not None
            else resolve_media_cache_dir(db.db_path)
        )
        self._compat: OpenAICompatProfile = resolve_openai_compat(
            base_url=config.base_url,
            model=config.model,
            custom_headers=config.custom_headers,
            extra_body=config.extra_body,
        )
        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._openai_client = openai_client
        self._owns_openai_client = openai_client is None
        self._retry_wait = retry_wait or wait_exponential(
            multiplier=0.5,
            min=0.5,
            max=4.0,
        )
        self._inflight: dict[tuple[str, str], asyncio.Task[str | None]] = {}
        self._typed_inflight: dict[
            tuple[str, str], asyncio.Task[ImageCaptionResult | None]
        ] = {}

    @property
    def compat(self) -> OpenAICompatProfile:
        """Return the resolved gateway compatibility profile."""
        return self._compat

    def set_usage_callback(self, callback: UsageCallback | None) -> None:
        """Attach or replace the model usage telemetry callback."""
        self._usage_callback = callback

    async def init(self) -> None:
        """Apply schema migrations for the ``image_cache`` module."""
        await self._db.migrate("image_cache", _MIGRATIONS)

    async def close(self) -> None:
        """Close owned HTTP and OpenAI clients."""
        if self._owns_http_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
        if self._owns_openai_client and self._openai_client is not None:
            await self._openai_client.close()
            self._openai_client = None

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=self._config.timeout_sec,
                follow_redirects=True,
            )
        return self._http_client

    def _get_openai_client(self) -> AsyncOpenAI:
        if self._openai_client is None:
            self._openai_client = AsyncOpenAI(
                api_key=self._config.api_key,
                base_url=self._compat.base_url or None,
                default_headers=dict(self._compat.default_headers),
                timeout=self._config.timeout_sec,
                max_retries=0,
            )
        return self._openai_client

    async def _stream_download(
        self,
        client: httpx.AsyncClient,
        url: str,
    ) -> bytes:
        max_bytes = MODEL_IMAGE_MAX_INPUT_BYTES
        buf = bytearray()
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            content_length = response.headers.get("content-length")
            if content_length is not None:
                try:
                    if int(content_length) > max_bytes:
                        raise _ImageTooLargeError(
                            f"Remote image Content-Length ({content_length}) "
                            f"exceeds {max_bytes}."
                        )
                except ValueError:
                    pass
            async for chunk in response.aiter_bytes():
                if len(buf) + len(chunk) > max_bytes:
                    raise _ImageTooLargeError(
                        f"Remote image exceeded MODEL_IMAGE_MAX_INPUT_BYTES "
                        f"({max_bytes}) during streaming."
                    )
                buf.extend(chunk)
        return bytes(buf)

    async def _load_source_bytes(self, source: str) -> bytes:
        ref = source.strip()
        if not ref:
            raise ValueError("Empty image source reference.")

        max_bytes = MODEL_IMAGE_MAX_INPUT_BYTES

        if ref.startswith("base64://"):
            return _decode_base64_payload(ref.removeprefix("base64://"), max_bytes)

        if ref.startswith("data:"):
            header, sep, payload = ref.partition(",")
            if not sep:
                raise ValueError("Malformed data URI.")
            parts = header[5:].split(";")
            if not any(part.strip().lower() == "base64" for part in parts[1:]):
                raise ValueError("Only base64-encoded data URIs are supported.")
            return _decode_base64_payload(payload, max_bytes)

        scheme = urlparse(ref).scheme.lower()
        if scheme == "file":
            file_path = _file_uri_to_path(ref)
            return await asyncio.to_thread(_read_local_file_sync, file_path, max_bytes)

        if scheme in ("http", "https"):
            client = self._get_http_client()
            try:
                return await self._stream_download(client, ref)
            except httpx.ConnectError as exc:
                if self._owns_http_client and _is_ssl_error(exc):
                    logger.warning(
                        "SSL verification failed downloading image; "
                        "retrying without TLS verify."
                    )
                    async with httpx.AsyncClient(
                        timeout=self._config.timeout_sec,
                        follow_redirects=True,
                        verify=False,
                    ) as insecure_client:
                        return await self._stream_download(insecure_client, ref)
                raise

        raise ValueError(f"Unsupported image source scheme: {scheme!r}")

    def _legacy_prompt_hash(self) -> str:
        base_prompt = self._config.prompt.strip() or DEFAULT_VISION_PROMPT
        montage_note = (
            self._config.montage_prompt_note.strip() or DEFAULT_MONTAGE_PROMPT_NOTE
        )
        return _compute_prompt_hash("legacy", base_prompt, montage_note)

    def _build_typed_prompt(self, *, is_montage: bool) -> str:
        classify = (
            self._config.classify_prompt.strip() or DEFAULT_VISION_CLASSIFY_PROMPT
        )
        sticker = self._config.sticker_prompt.strip() or DEFAULT_VISION_STICKER_PROMPT
        meme = self._config.meme_prompt.strip() or DEFAULT_VISION_MEME_PROMPT
        nsfw = self._config.nsfw_prompt.strip() or DEFAULT_VISION_NSFW_PROMPT
        other = self._config.other_prompt.strip() or DEFAULT_VISION_OTHER_PROMPT
        assembled = (
            f"{classify}\n\n"
            "分类描述规则：\n"
            f"- sticker：{sticker}\n"
            f"- meme：{meme}\n"
            f"- nsfw：{nsfw}\n"
            f"- other：{other}"
        )
        if is_montage:
            montage_note = (
                self._config.montage_prompt_note.strip() or DEFAULT_MONTAGE_PROMPT_NOTE
            )
            return f"{assembled}\n{montage_note}"
        return assembled

    def _typed_prompt_hash(self) -> str:
        montage_note = (
            self._config.montage_prompt_note.strip() or DEFAULT_MONTAGE_PROMPT_NOTE
        )
        return _compute_prompt_hash(
            "typed",
            self._build_typed_prompt(is_montage=False),
            montage_note,
        )

    async def _get_cached_caption(self, digest: str, prompt_hash: str) -> str | None:
        row = await self._db.fetchone(
            "SELECT caption, prompt_hash FROM image_cache WHERE sha256 = ?",
            (digest,),
        )
        if row is None or str(row["prompt_hash"]) != prompt_hash:
            return None
        return str(row["caption"])

    async def _store_cached_caption(
        self,
        digest: str,
        caption: str,
        prompt_hash: str,
    ) -> None:
        if _is_vlm_refusal(caption):
            logger.info("Skipping image_cache write for VLM refusal caption.")
            return
        await self._db.execute(
            """
            INSERT INTO image_cache (
                sha256, caption, updated_at, category, ocr_text, prompt_hash
            )
            VALUES (?, ?, ?, '', '', ?)
            ON CONFLICT(sha256) DO UPDATE SET
                caption = excluded.caption,
                updated_at = excluded.updated_at,
                category = excluded.category,
                ocr_text = excluded.ocr_text,
                prompt_hash = excluded.prompt_hash
            """,
            (digest, caption, int(time.time()), prompt_hash),
        )

    async def _get_cached_typed_result(
        self,
        digest: str,
        prompt_hash: str,
    ) -> ImageCaptionResult | None:
        row = await self._db.fetchone(
            """
            SELECT caption, category, ocr_text, prompt_hash
            FROM image_cache
            WHERE sha256 = ?
            """,
            (digest,),
        )
        if row is None or str(row["prompt_hash"]) != prompt_hash:
            return None
        raw_cat = str(row["category"])
        if raw_cat not in _VALID_CATEGORIES:
            return None
        return ImageCaptionResult(
            category=raw_cat,  # type: ignore[arg-type]
            summary=str(row["caption"]),
            ocr_text=str(row["ocr_text"]),
        )

    async def _store_cached_typed_result(
        self,
        digest: str,
        result: ImageCaptionResult,
        prompt_hash: str,
    ) -> None:
        if _is_vlm_refusal(result.summary):
            logger.info("Skipping image_cache write for VLM refusal typed summary.")
            return
        await self._db.execute(
            """
            INSERT INTO image_cache (
                sha256, caption, updated_at, category, ocr_text, prompt_hash
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(sha256) DO UPDATE SET
                caption = excluded.caption,
                updated_at = excluded.updated_at,
                category = excluded.category,
                ocr_text = excluded.ocr_text,
                prompt_hash = excluded.prompt_hash
            """,
            (
                digest,
                result.summary,
                int(time.time()),
                result.category,
                result.ocr_text,
                prompt_hash,
            ),
        )

    async def _request_caption(
        self,
        data_url: str,
        prompt: str,
        *,
        scene: str = "vision_inbound",
    ) -> str:
        client = self._get_openai_client()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        kwargs: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "timeout": self._config.timeout_sec,
        }
        req_payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
        }
        req_headers = self._compat.build_request_headers(
            None,
            default_session="spectra:vision",
        )
        if req_headers:
            kwargs["extra_headers"] = req_headers
        extra_body: dict[str, Any] = (
            copy.deepcopy(self._compat.extra_body) if self._compat.extra_body else {}
        )
        reasoning_effort = self._config.reasoning_effort.strip()
        if reasoning_effort:
            if self._compat.reasoning_key == "reasoning":
                extra_body.setdefault("reasoning", {"effort": reasoning_effort})
            else:
                kwargs["reasoning_effort"] = reasoning_effort
                req_payload["reasoning_effort"] = reasoning_effort
        if extra_body:
            kwargs["extra_body"] = extra_body
            for k, v in extra_body.items():
                if k not in ("model", "messages"):
                    req_payload[k] = v

        raw_base = self._compat.base_url or str(getattr(client, "base_url", "") or "")
        secrets = (self._config.api_key,) if self._config.api_key.strip() else ()
        started_wall, started = time.time(), time.monotonic()
        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception_type(_TRANSIENT_OPENAI_ERRORS),
                stop=stop_after_attempt(3),
                wait=self._retry_wait,
                reraise=True,
            ):
                with attempt:
                    response = await client.chat.completions.create(**kwargs)
                    latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
                    usage = parse_token_usage(getattr(response, "usage", None))
                    actual_model = str(
                        getattr(response, "model", None) or self._config.model
                    )
                    await emit_usage(
                        self._usage_callback,
                        UsageRecord(
                            kind="vision",
                            scene=scene,
                            model=actual_model,
                            ok=True,
                            input_tokens=usage.input_tokens,
                            cached_tokens=usage.cached_tokens,
                            output_tokens=usage.output_tokens,
                            reasoning_tokens=usage.reasoning_tokens,
                            latency_ms=latency_ms,
                        ),
                    )
                    output_text, reasoning_text = "", ""
                    if response.choices:
                        msg_obj = getattr(response.choices[0], "message", None)
                        if msg_obj is not None:
                            output_text = _extract_message_text(
                                getattr(msg_obj, "content", None)
                            )
                            for rk in dict.fromkeys(
                                (
                                    self._compat.reasoning_key,
                                    "reasoning_content",
                                    "reasoning",
                                )
                            ):
                                rval = getattr(msg_obj, rk, None)
                                if rval is None and isinstance(
                                    getattr(msg_obj, "model_extra", None), dict
                                ):
                                    rval = msg_obj.model_extra.get(rk)
                                if isinstance(rval, str) and rval:
                                    reasoning_text = rval
                                    break
                    await emit_openai_sdk_call(
                        scene=scene,
                        role_label="vision",
                        base_url=raw_base,
                        model=actual_model,
                        started_at=started_wall,
                        latency_ms=latency_ms,
                        request_payload=req_payload,
                        secrets=secrets,
                        usage=usage,
                        response_obj=response,
                        reasoning_content=reasoning_text,
                        output_text=output_text,
                    )
                    return output_text
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            await emit_usage(
                self._usage_callback,
                UsageRecord(
                    kind="vision",
                    scene=scene,
                    model=self._config.model,
                    ok=False,
                    latency_ms=latency_ms,
                ),
            )
            await emit_openai_sdk_call(
                scene=scene,
                role_label="vision",
                base_url=raw_base,
                model=self._config.model,
                started_at=started_wall,
                latency_ms=latency_ms,
                request_payload=req_payload,
                secrets=secrets,
                error=exc,
            )
            raise
        return ""

    async def _caption_uncached(
        self,
        digest: str,
        raw_bytes: bytes,
        prompt_hash: str,
    ) -> str | None:
        try:
            cached = await self._get_cached_caption(digest, prompt_hash)
            if cached is not None:
                await emit_usage(
                    self._usage_callback,
                    UsageRecord(
                        kind="vision",
                        scene="vision_inbound",
                        model=self._config.model,
                        ok=True,
                        local_cache_hit=True,
                    ),
                )
                return cached

            prepared_bytes, mime_type, is_montage = await asyncio.to_thread(
                prepare_image_sync,
                raw_bytes,
                self._config.max_size,
            )
            encoded = base64.b64encode(prepared_bytes).decode("ascii")
            data_url = f"data:{mime_type};base64,{encoded}"
            base_prompt = self._config.prompt.strip() or DEFAULT_VISION_PROMPT
            montage_note = (
                self._config.montage_prompt_note.strip() or DEFAULT_MONTAGE_PROMPT_NOTE
            )
            prompt = f"{base_prompt}\n{montage_note}" if is_montage else base_prompt
            raw_caption = await self._request_caption(data_url, prompt)
            caption = _normalize_caption(raw_caption)
            if not caption:
                return None
            await self._store_cached_caption(digest, caption, prompt_hash)
            return caption
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            openai.OpenAIError,
            OSError,
            ValueError,
        ) as exc:
            logger.warning("Failed to caption image (%s): %s", type(exc).__name__, exc)
            return None
        except Exception as exc:
            logger.warning("Unexpected error captioning image: %s", exc)
            return None

    async def _analyze_typed_uncached(
        self,
        digest: str,
        raw_bytes: bytes,
        prompt_hash: str,
    ) -> ImageCaptionResult | None:
        try:
            cached = await self._get_cached_typed_result(digest, prompt_hash)
            if cached is not None:
                await emit_usage(
                    self._usage_callback,
                    UsageRecord(
                        kind="vision",
                        scene="vision_inbound",
                        model=self._config.model,
                        ok=True,
                        local_cache_hit=True,
                    ),
                )
                return cached

            prepared_bytes, mime_type, is_montage = await asyncio.to_thread(
                prepare_image_sync,
                raw_bytes,
                self._config.max_size,
            )
            encoded = base64.b64encode(prepared_bytes).decode("ascii")
            data_url = f"data:{mime_type};base64,{encoded}"
            prompt = self._build_typed_prompt(is_montage=is_montage)
            raw_text = await self._request_caption(data_url, prompt)
            result = _parse_typed_caption(raw_text)
            if result is None:
                return None
            await self._store_cached_typed_result(digest, result, prompt_hash)
            return result
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            openai.OpenAIError,
            OSError,
            ValueError,
        ) as exc:
            logger.warning(
                "Failed to analyze inbound image (%s): %s", type(exc).__name__, exc
            )
            return None
        except Exception as exc:
            logger.warning("Unexpected error analyzing inbound image: %s", exc)
            return None

    async def load_image_bytes(self, source: str) -> bytes:
        """Load raw image bytes from URL, data URI, ``base64://``, or ``file://``.

        Works even when ``config.enabled`` is ``False``.
        """
        return await self._load_source_bytes(source)

    async def analyze_image_bytes(
        self,
        raw_bytes: bytes,
        *,
        prompt: str,
        include_montage_note: bool = True,
        scene: str = "vision_sticker",
    ) -> str | None:
        """Run the vision model on raw image bytes with a custom prompt.

        Prepares the image (generating a 4x4 JPEG montage for animated inputs),
        optionally appends ``montage_prompt_note``, and returns the raw
        ``.strip()``ped model output without bracket normalization (preserving
        JSON responses).
        """
        if not self._config.enabled or not self._config.api_key.strip():
            return None
        if not raw_bytes:
            return None
        try:
            prepared_bytes, mime_type, is_montage = await asyncio.to_thread(
                prepare_image_sync,
                raw_bytes,
                self._config.max_size,
            )
            encoded = base64.b64encode(prepared_bytes).decode("ascii")
            data_url = f"data:{mime_type};base64,{encoded}"
            base_prompt = prompt.strip()
            if is_montage and include_montage_note:
                montage_note = (
                    self._config.montage_prompt_note.strip()
                    or DEFAULT_MONTAGE_PROMPT_NOTE
                )
                full_prompt = (
                    f"{base_prompt}\n{montage_note}" if base_prompt else montage_note
                )
            else:
                full_prompt = base_prompt
            raw_text = await self._request_caption(data_url, full_prompt, scene=scene)
            stripped = raw_text.strip()
            return stripped or None
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            openai.OpenAIError,
            OSError,
            ValueError,
        ) as exc:
            logger.warning("Failed to analyze image (%s): %s", type(exc).__name__, exc)
            return None
        except Exception as exc:
            logger.warning("Unexpected error analyzing image: %s", exc)
            return None

    async def cache_media_bytes(
        self,
        raw_bytes: bytes,
        *,
        sha256: str | None = None,
    ) -> tuple[str, str] | None:
        """Best-effort persist a local thumbnail into ``media_cache``."""
        if not raw_bytes or self._media_cache_dir is None:
            return None
        try:
            return await asyncio.to_thread(
                save_media_cache_sync,
                self._media_cache_dir,
                raw_bytes,
                sha256=sha256,
            )
        except Exception as exc:
            logger.warning(
                "Failed to persist media thumbnail cache (%s): %s",
                type(exc).__name__,
                exc,
            )
            return None

    async def _caption_loaded_bytes(self, digest: str, raw_bytes: bytes) -> str | None:
        if not self._config.enabled or not self._config.api_key.strip():
            return None
        prompt_hash = self._legacy_prompt_hash()
        cached = await self._get_cached_caption(digest, prompt_hash)
        if cached is not None:
            await emit_usage(
                self._usage_callback,
                UsageRecord(
                    kind="vision",
                    scene="vision_inbound",
                    model=self._config.model,
                    ok=True,
                    local_cache_hit=True,
                ),
            )
            return cached

        inflight_key = (digest, prompt_hash)
        task = self._inflight.get(inflight_key)
        if task is None:
            task = asyncio.create_task(
                self._caption_uncached(digest, raw_bytes, prompt_hash)
            )
            self._inflight[inflight_key] = task

            def _cleanup(
                finished: asyncio.Task[str | None],
                key: tuple[str, str] = inflight_key,
            ) -> None:
                if self._inflight.get(key) is finished:
                    self._inflight.pop(key, None)

            task.add_done_callback(_cleanup)

        return await task

    async def _analyze_loaded_bytes(
        self,
        digest: str,
        raw_bytes: bytes,
    ) -> ImageCaptionResult | None:
        if not self._config.enabled or not self._config.api_key.strip():
            return None
        if not self._config.enable_typed_classification:
            cap = await self._caption_loaded_bytes(digest, raw_bytes)
            if not cap:
                return None
            return ImageCaptionResult(category="other", summary=cap)

        prompt_hash = self._typed_prompt_hash()
        cached = await self._get_cached_typed_result(digest, prompt_hash)
        if cached is not None:
            await emit_usage(
                self._usage_callback,
                UsageRecord(
                    kind="vision",
                    scene="vision_inbound",
                    model=self._config.model,
                    ok=True,
                    local_cache_hit=True,
                ),
            )
            return cached

        inflight_key = (digest, prompt_hash)
        task = self._typed_inflight.get(inflight_key)
        if task is None:
            task = asyncio.create_task(
                self._analyze_typed_uncached(digest, raw_bytes, prompt_hash)
            )
            self._typed_inflight[inflight_key] = task

            def _cleanup(
                finished: asyncio.Task[ImageCaptionResult | None],
                key: tuple[str, str] = inflight_key,
            ) -> None:
                if self._typed_inflight.get(key) is finished:
                    self._typed_inflight.pop(key, None)

            task.add_done_callback(_cleanup)

        return await task

    async def caption_with_media(self, source: str) -> tuple[str | None, str, str]:
        """Download once, persist local media cache, and caption if enabled."""
        try:
            raw_bytes = await self._load_source_bytes(source)
        except Exception as exc:
            logger.warning(
                "Failed to load image source (%s): %s", type(exc).__name__, exc
            )
            return None, "", ""
        if not raw_bytes:
            return None, "", ""

        digest = hashlib.sha256(raw_bytes).hexdigest()
        cached_media = await self.cache_media_bytes(raw_bytes, sha256=digest)
        media_sha = cached_media[0] if cached_media is not None else ""
        media_mime = cached_media[1] if cached_media is not None else ""
        cap = await self._caption_loaded_bytes(digest, raw_bytes)
        return cap, media_sha, media_mime

    async def analyze_inbound_image_with_media(
        self,
        source: str,
    ) -> tuple[ImageCaptionResult | None, str, str]:
        """Download once, persist local media cache, and run typed analysis."""
        try:
            raw_bytes = await self._load_source_bytes(source)
        except Exception as exc:
            logger.warning(
                "Failed to load image source (%s): %s", type(exc).__name__, exc
            )
            return None, "", ""
        if not raw_bytes:
            return None, "", ""

        digest = hashlib.sha256(raw_bytes).hexdigest()
        cached_media = await self.cache_media_bytes(raw_bytes, sha256=digest)
        media_sha = cached_media[0] if cached_media is not None else ""
        media_mime = cached_media[1] if cached_media is not None else ""
        res = await self._analyze_loaded_bytes(digest, raw_bytes)
        return res, media_sha, media_mime

    async def caption(self, source: str) -> str | None:
        """Caption an image from a URL, data URI, ``base64://``, or ``file://`` URI.

        Returns cached captions from SQLite on SHA-256 hits and deduplicates
        concurrent in-flight requests for identical image hashes.

        Args:
            source: Image reference string.

        Returns:
            Normalized caption text, or ``None`` if vision is disabled,
            unconfigured, or captioning fails.
        """
        if not self._config.enabled or not self._config.api_key.strip():
            return None

        cap, _, _ = await self.caption_with_media(source)
        return cap

    async def analyze_inbound_image(self, source: str) -> ImageCaptionResult | None:
        """Analyze an inbound image into ``sticker`` / ``meme`` / ``nsfw`` / ``other``.

        When ``enable_typed_classification`` is disabled, delegates to
        :meth:`caption` and wraps the result as ``category="other"``.
        """
        if not self._config.enabled or not self._config.api_key.strip():
            return None

        res, _, _ = await self.analyze_inbound_image_with_media(source)
        return res
