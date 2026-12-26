"""Schema-driven Config WebUI HTTP server backed by Quart and Hypercorn."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import importlib.metadata
import importlib.resources
import inspect
import ipaddress
import json
import logging
import math
import os
import re
import shutil
import socket
import sqlite3
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from html import escape as html_escape
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self
from urllib.parse import urljoin, urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx
from brotli_asgi import BrotliMiddleware
from hypercorn.asyncio import serve as hypercorn_serve
from hypercorn.config import Config as HypercornConfig
from hypercorn.config import Sockets
from hypercorn.logging import Logger as HypercornLogger
from pydantic import ValidationError
from quart import Quart, Response, g, jsonify, request

from spectra.affinity import make_affinity_snapshot
from spectra.character_detective import CharacterDetective, DetectiveRequest
from spectra.character_kb import (
    CharacterKB,
    CharacterRecord,
    normalize_wd_tag,
)
from spectra.config import (
    HOT_RELOAD_FIELDS_BY_SECTION,
    AppConfig,
    LLMConfig,
    ModelPresetConfig,
    VisionConfig,
    WebUIConfig,
    config_change_requires_restart,
    load_config,
    normalize_dry_run_session_key,
    normalize_preset_id,
    normalize_preset_session_key,
    save_config,
)
from spectra.db import Database, build_readonly_sqlite_uri
from spectra.diary import (
    DailyDiaryRecord,
    DiaryManager,
    DiaryStore,
    SessionDiaryRecord,
    diary_date_for_dt,
)
from spectra.embedding import EmbeddingClient
from spectra.kb import VALID_BASES, KnowledgeBase
from spectra.llm import LLMClient, ToolSpec
from spectra.log_system import RingBufferLogHandler, read_log_file_tail, redact_secrets
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.model_calls import ModelCallStore
from spectra.model_transport import (
    ModelCallObserver,
    get_current_trace_id,
    model_call_scope,
    register_global_model_call_observer,
    unregister_global_model_call_observer,
)
from spectra.napcat_webui import (
    NapCatQRRefreshStuckError,
    NapCatWebUIClient,
    NapCatWebUIError,
)
from spectra.personas import (
    SYSTEM_DEFAULT_PERSONA_ID,
    PersonaExistsError,
    PersonaNotFoundError,
    PersonaStore,
    detect_begin_dialogs_prefix_count,
)
from spectra.prompts import PromptLoader
from spectra.qrcode_gen import render_qr_png
from spectra.reply_refs import MAX_IMPORT_ITEMS, ReplyRefStore, validate_ref_id
from spectra.sessions import SessionStore
from spectra.sticker_agent import (
    MAX_REFERENCED_IDS,
    MAX_USER_MESSAGE_LEN,
    StickerAgentError,
    StickerAgentStore,
    StickerCopilotAgent,
)
from spectra.sticker_ai_editor import (
    StickerAIApplyRequest,
    StickerAIEditor,
    StickerAIEditorError,
    StickerAIPreviewRequest,
)
from spectra.stickers import (
    PREVIEW_VERSION,
    StickerRecord,
    StickerStore,
    _inspect_image_sync,
    build_sticker_retrieval_text,
    compute_sticker_metadata_revision,
    get_or_create_sticker_preview_ex_sync,
    normalize_identity_sha256,
    resolve_sticker_file_path,
    sticker_preview_path,
)
from spectra.topics import TopicStore
from spectra.trace import TracePayloadStore, read_recent_traces
from spectra.usage import (
    VALID_USAGE_AGENTS,
    VALID_USAGE_KINDS,
    VALID_USAGE_WINDOWS,
    UsageStore,
    normalize_usage_session_key,
    resolve_usage_agent,
)
from spectra.vision import (
    ImageCaptioner,
    find_cached_media_file,
    resolve_media_cache_dir,
)
from spectra.wd_tagger import WdTaggerEngine

if TYPE_CHECKING:
    from spectra.napcat import NapCatAdapter
    from spectra.owner_channel import OwnerChannel

logger = logging.getLogger(__name__)

MAX_CONFIG_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB
SECRET_MASK = "••••••••"
_PACKAGE_VERSION_FALLBACK = "0.1.0"
_SAFE_RASTER_IMAGE_MIMES: frozenset[str] = frozenset(
    {"image/png", "image/jpeg", "image/webp", "image/gif"}
)
_AVATAR_MAX_BYTES = 512 * 1024  # 512 KiB
_AVATAR_MAX_REDIRECTS = 3
_SANDBOX_MEDIA_CSP = "default-src 'none'; sandbox"
_INDEX_HTML_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' blob: data:; "
    "connect-src 'self'; "
    "font-src 'self' data:; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)
_FORBIDDEN_HOST_CHARS = frozenset("/\\@?#")
_LOOPBACK_HOSTNAMES: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_SENSITIVE_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "x-auth-token",
        "x-access-token",
        "cookie",
        "set-cookie",
    }
)
_RAW_SECRET_JSON_RE = re.compile(
    r'("[^"]*(?:_key|_token|_secret|_password|authorization|cookie|x-api-key)[^"]*"'
    r'\s*:\s*")([^"]+)(")',
    re.IGNORECASE,
)

_STATIC_ASSETS: dict[str, tuple[str, str]] = {
    "webui.html": ("webui.html", "text/html; charset=utf-8"),
    "webui.css": ("webui.css", "text/css; charset=utf-8"),
    "webui.js": ("webui.js", "text/javascript; charset=utf-8"),
}
_COMPRESSION_EXCLUDED_HANDLERS: list[str] = [
    r"^/api/stickers/\d+/image$",
    r"^/api/sticker-agent/sessions/[^/]+/chat$",
    r"^/api/media/",
    r"^/api/avatar/",
    r"^/api/napcat/qrcode/image$",
]
_ETAG_TOKEN_RE = re.compile(r'\*|(?:W/)?"[^"]*"')
_STATIC_IMMUTABLE_CACHE_CONTROL = "public, max-age=31536000, immutable"
_STATIC_REVALIDATE_CACHE_CONTROL = "public, max-age=0, must-revalidate"
STICKER_AGENT_SSE_HEARTBEAT_SEC: float = 10.0
STICKER_AGENT_TURN_TIMEOUT_SEC: float = 300.0


@dataclass(frozen=True, slots=True)
class _StaticAssetEntry:
    data: bytes
    content_type: str
    version_hash: str
    etag: str


class _DedupeVaryASGI:
    """Deduplicate comma-separated ``Vary`` tokens added by downstream middleware."""

    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def _wrapped_send(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                raw_headers = message.get("headers")
                if raw_headers:
                    vary_tokens: list[str] = []
                    seen_lower: set[str] = set()
                    other_headers: list[tuple[bytes, bytes]] = []
                    has_vary = False
                    for k, v in raw_headers:
                        if k.lower() == b"vary":
                            has_vary = True
                            for part in v.decode("latin-1").split(","):
                                token = part.strip()
                                low = token.lower()
                                if token and low not in seen_lower:
                                    seen_lower.add(low)
                                    vary_tokens.append(token)
                        else:
                            other_headers.append((k, v))
                    if has_vary:
                        other_headers.append(
                            (b"vary", ", ".join(vary_tokens).encode("latin-1"))
                        )
                        message = {**message, "headers": other_headers}
            await send(message)

        await self.app(scope, receive, _wrapped_send)


class _CoalesceBodyASGI:
    """Coalesce Quart's trailing empty body chunk so ASGI compression sees full bodies.

    Quart emits ``(body, more_body=True)`` followed by ``(b"", more_body=False)``
    even for small, empty, and ``304 Not Modified`` responses. Coalescing that
    two-frame pair into a single ``more_body=False`` frame lets ``BrotliMiddleware``
    honor ``minimum_size``, skip ``304``/small responses, and emit exact
    ``Content-Length`` headers without buffering genuine multi-chunk streams.
    """

    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        start_msg: dict[str, Any] | None = None
        pending_body: bytes | None = None
        passthrough = False

        async def _wrapped_send(message: dict[str, Any]) -> None:
            nonlocal start_msg, pending_body, passthrough
            if passthrough:
                await send(message)
                return
            msg_type = message.get("type")
            if msg_type == "http.response.start":
                raw_headers = message.get("headers") or ()
                is_sse = any(
                    k.lower() == b"content-type" and b"text/event-stream" in v.lower()
                    for k, v in raw_headers
                )
                if is_sse:
                    passthrough = True
                    await send(message)
                    return
                start_msg = message
                return
            if msg_type == "http.response.body":
                body = message.get("body", b"")
                more_body = bool(message.get("more_body", False))
                if pending_body is None:
                    if not more_body:
                        passthrough = True
                        if start_msg is not None:
                            await send(start_msg)
                        await send(message)
                    else:
                        pending_body = body
                elif not more_body and not body:
                    passthrough = True
                    if start_msg is not None:
                        await send(start_msg)
                    await send(
                        {
                            "type": "http.response.body",
                            "body": pending_body,
                            "more_body": False,
                        }
                    )
                else:
                    passthrough = True
                    if start_msg is not None:
                        await send(start_msg)
                    await send(
                        {
                            "type": "http.response.body",
                            "body": pending_body,
                            "more_body": True,
                        }
                    )
                    await send(message)
                return
            await send(message)

        await self.app(scope, receive, _wrapped_send)
        if not passthrough and start_msg is not None:
            await send(start_msg)
            if pending_body is not None:
                await send(
                    {
                        "type": "http.response.body",
                        "body": pending_body,
                        "more_body": False,
                    }
                )


_STATIC_ASSET_CACHE: dict[str, _StaticAssetEntry] = {}
_CACHED_SCHEMA_PAYLOAD: tuple[bytes, str] | None = None
_CACHED_DEFAULTS_PAYLOAD: tuple[bytes, str] | None = None
_AVATAR_CACHE_MAX_SIZE = 256
_CHAR_KB_VALID_STATUSES: frozenset[str] = frozenset(
    {"active", "pending_review", "disabled"}
)
_CHAR_KB_VALID_SOURCES: frozenset[str] = frozenset({"manual", "detective_auto", "seed"})
_SHA256_LOWER_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_CHAR_KB_TRAIT_TEXT_KEYS: tuple[str, ...] = (
    "hair",
    "eyes",
    "ears_or_horns",
    "headwear",
    "outfit",
    "distinguishing",
)
_CHAR_KB_TRAIT_LIST_KEYS: tuple[str, ...] = ("must_match", "anti_confusion")


def _normalize_str_list_field(
    raw: Any,
    *,
    field_name: str,
    normalize_tag: bool = False,
) -> tuple[list[str] | None, str | None]:
    if raw is None:
        return [], None
    if isinstance(raw, str):
        items_raw = re.split(r"[,，、\n\r]+", raw)
    elif isinstance(raw, list | tuple):
        items_raw = list(raw)
    else:
        return None, f"字段 {field_name} 必须为字符串数组。"
    seen: set[str] = set()
    out: list[str] = []
    for item in items_raw:
        if not isinstance(item, str):
            return None, f"字段 {field_name} 的每一项都必须为字符串。"
        cleaned = normalize_wd_tag(item) if normalize_tag else item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out, None


def _validate_character_kb_payload(
    payload: dict[str, Any],
    *,
    existing: CharacterRecord | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    if "name" in payload:
        raw_name = payload.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            return None, "角色名称 name 必须为非空字符串。"
        name = raw_name.strip()
    elif existing is not None:
        name = existing.name
    else:
        return None, "角色名称 name 不能为空。"

    char_id: str | None = None
    if existing is not None:
        char_id = existing.id
    elif "id" in payload and payload.get("id") is not None:
        raw_id = payload.get("id")
        if not isinstance(raw_id, str):
            return None, "字段 id 必须为字符串。"
        char_id = raw_id.strip() or None

    raw_status = payload.get("status", existing.status if existing else "active")
    if not isinstance(raw_status, str):
        return None, "字段 status 必须为字符串。"
    status = raw_status.strip().lower()
    if status not in _CHAR_KB_VALID_STATUSES:
        return (
            None,
            "无效的 status，必须是 active、pending_review 或 disabled。",
        )

    raw_source = payload.get("source", existing.source if existing else "manual")
    if not isinstance(raw_source, str):
        return None, "字段 source 必须为字符串。"
    source = raw_source.strip().lower()
    if source not in _CHAR_KB_VALID_SOURCES:
        return (
            None,
            "无效的 source，必须是 manual、detective_auto 或 seed。",
        )

    sample_sha256_provided = "sample_sha256" in payload
    raw_sha = payload.get("sample_sha256", existing.sample_sha256 if existing else "")
    if raw_sha is None:
        sample_sha256 = ""
    elif not isinstance(raw_sha, str):
        return None, "字段 sample_sha256 必须为字符串。"
    else:
        sample_sha256 = raw_sha.strip()
        if sample_sha256 and not _SHA256_LOWER_HEX_RE.fullmatch(sample_sha256):
            return (
                None,
                "字段 sample_sha256 必须为空或 64 位小写十六进制 SHA-256。",
            )

    raw_work = payload.get("work", existing.work if existing else "")
    if raw_work is None:
        work = ""
    elif not isinstance(raw_work, str):
        return None, "字段 work 必须为字符串。"
    else:
        work = raw_work.strip()

    raw_wd_tag = payload.get("wd_tag", existing.wd_tag if existing else "")
    if raw_wd_tag is None:
        wd_tag = ""
    elif not isinstance(raw_wd_tag, str):
        return None, "字段 wd_tag 必须为字符串。"
    else:
        wd_tag = normalize_wd_tag(raw_wd_tag)

    raw_lore = payload.get(
        "lore_and_memes", existing.lore_and_memes if existing else ""
    )
    if raw_lore is None:
        lore_and_memes = ""
    elif not isinstance(raw_lore, str):
        return None, "字段 lore_and_memes 必须为字符串。"
    else:
        lore_and_memes = raw_lore.strip()

    if "aliases" in payload:
        aliases, err = _normalize_str_list_field(
            payload.get("aliases"), field_name="aliases"
        )
        if err is not None:
            return None, err
    else:
        aliases = list(existing.aliases) if existing else []

    if "core_wd_tags" in payload:
        core_wd_tags, err = _normalize_str_list_field(
            payload.get("core_wd_tags"),
            field_name="core_wd_tags",
            normalize_tag=True,
        )
        if err is not None:
            return None, err
    else:
        core_wd_tags = list(existing.core_wd_tags) if existing else []

    if "traits" in payload:
        raw_traits = payload.get("traits")
        if raw_traits is None:
            traits: dict[str, Any] = {}
        elif not isinstance(raw_traits, dict):
            return None, "字段 traits 必须为 JSON 对象。"
        else:
            traits = {}
            for key in _CHAR_KB_TRAIT_TEXT_KEYS:
                val = raw_traits.get(key)
                if val is None:
                    continue
                if not isinstance(val, str):
                    return None, f"traits.{key} 必须为字符串。"
                cleaned = val.strip()
                if cleaned:
                    traits[key] = cleaned
            for key in _CHAR_KB_TRAIT_LIST_KEYS:
                if key not in raw_traits:
                    continue
                items, err = _normalize_str_list_field(
                    raw_traits.get(key), field_name=f"traits.{key}"
                )
                if err is not None:
                    return None, err
                if items:
                    traits[key] = items
    else:
        traits = dict(existing.traits) if existing else {}

    return (
        {
            "char_id": char_id,
            "name": name,
            "aliases": aliases or [],
            "work": work,
            "wd_tag": wd_tag,
            "core_wd_tags": core_wd_tags or [],
            "traits": traits,
            "lore_and_memes": lore_and_memes,
            "source": source,
            "sample_sha256": sample_sha256,
            "sample_sha256_provided": sample_sha256_provided,
            "status": status,
        },
        None,
    )


_AVATAR_PALETTE: tuple[tuple[str, str], ...] = (
    ("#3B82F6", "#EFF6FF"),
    ("#10B981", "#ECFDF5"),
    ("#F59E0B", "#FFFBEB"),
    ("#EC4899", "#FDF2F8"),
    ("#8B5CF6", "#F5F3FF"),
    ("#06B6D4", "#ECFEFF"),
    ("#EF4444", "#FEF2F2"),
    ("#6366F1", "#EEF2FF"),
)


def _parse_chat_session_key(
    session_key: str,
) -> tuple[str, str | None, str | None] | None:
    """Validate and split ``group:<id>`` or ``private:<id>``."""
    raw = session_key.strip()
    if raw.startswith("group:"):
        gid = raw[6:].strip()
        return ("group", gid, None) if gid else None
    if raw.startswith("private:"):
        uid = raw[8:].strip()
        return ("private", None, uid) if uid else None
    return None


def _parse_topic_participants(raw: Any) -> list[str]:
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    return list(dict.fromkeys(s for item in parsed if (s := str(item).strip())))


async def _query_chat_topics(
    msg_store: MessageStore,
    session_key: str,
    topic_ids: Sequence[int],
) -> list[dict[str, Any]]:
    """Return active and message-referenced topics for a group session."""
    sk = session_key.strip()
    if not sk.startswith("group:"):
        return []
    db = getattr(msg_store, "_db", None)
    if db is None:
        return []
    unique_ids = sorted({int(tid) for tid in topic_ids if isinstance(tid, int)})
    if unique_ids:
        placeholders = ",".join("?" for _ in unique_ids)
        sql = (
            "SELECT id, title, summary, status, msg_count, bot_reply_count, "
            "participants_json, end_reason, last_active_at "
            "FROM topics WHERE session_key = ? "
            f"AND (status = 'active' OR id IN ({placeholders})) "
            "ORDER BY CASE WHEN status = 'active' THEN 0 ELSE 1 END, "
            "last_active_at DESC, id DESC"
        )
        params: tuple[Any, ...] = (sk, *unique_ids)
    else:
        sql = (
            "SELECT id, title, summary, status, msg_count, bot_reply_count, "
            "participants_json, end_reason, last_active_at "
            "FROM topics WHERE session_key = ? AND status = 'active' "
            "ORDER BY last_active_at DESC, id DESC"
        )
        params = (sk,)
    try:
        rows = await db.fetchall(sql, params)
    except sqlite3.OperationalError:
        return []
    return [
        {
            "id": int(r["id"]),
            "title": str(r["title"]),
            "summary": str(r["summary"]),
            "status": str(r["status"]),
            "msg_count": int(r["msg_count"]),
            "bot_reply_count": int(r["bot_reply_count"]),
            "participants": _parse_topic_participants(r["participants_json"]),
            "end_reason": (
                str(r["end_reason"]) if r["end_reason"] is not None else None
            ),
            "last_active_at": int(r["last_active_at"]),
        }
        for r in rows
    ]


async def _query_topic_by_msg_id(
    msg_store: MessageStore,
    group_id: str,
    range_min: int,
    range_max: int,
) -> dict[str, int]:
    """Return ``{str(msg_id): topic_id}`` for group messages in ``[min, max]``."""
    db = getattr(msg_store, "_db", None)
    if db is None or range_max <= 0 or range_min > range_max:
        return {}
    try:
        rows = await db.fetchall(
            "SELECT id, topic_id FROM messages "
            "WHERE group_id = ? AND id >= ? AND id <= ? AND topic_id IS NOT NULL",
            (group_id, int(range_min), int(range_max)),
        )
    except sqlite3.OperationalError:
        return {}
    return {str(int(r["id"])): int(r["topic_id"]) for r in rows}


def _build_fallback_avatar_svg(kind: str, target_id: str) -> bytes:
    """Generate a lightweight deterministic SVG initials avatar."""
    digest = hashlib.sha256(f"{kind}:{target_id}".encode()).digest()
    bg, fg = _AVATAR_PALETTE[digest[0] % len(_AVATAR_PALETTE)]
    cleaned = target_id.strip()
    label = cleaned[-2:] if cleaned.isdigit() else cleaned[:2].upper()
    if not label:
        label = "G" if kind == "group" else "U"
    safe_label = html_escape(label)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" '
        'viewBox="0 0 100 100">'
        f'<rect width="100" height="100" rx="18" fill="{bg}"/>'
        f'<text x="50" y="57" text-anchor="middle" fill="{fg}" '
        'font-family="system-ui,-apple-system,sans-serif" font-size="36" '
        f'font-weight="600">{safe_label}</text></svg>'
    )
    return svg.encode("utf-8")


def _get_package_version() -> str:
    """Return the installed ``spectra-bot`` package version."""
    try:
        return importlib.metadata.version("spectra-bot")
    except importlib.metadata.PackageNotFoundError:
        return _PACKAGE_VERSION_FALLBACK


def _is_loopback_host(host: str) -> bool:
    """Return ``True`` if ``host`` refers strictly to a loopback interface."""
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _format_bind_address(host: str, port: int) -> str:
    """Format ``host`` and ``port`` into a Hypercorn bind string."""
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if ":" in cleaned:
        return f"[{cleaned}]:{port}"
    return f"{cleaned}:{port}"


def _format_http_url(host: str, port: int) -> str:
    """Format a bound ``(host, port)`` pair as an HTTP URL."""
    return f"http://{_format_bind_address(host, port)}"


def _compute_short_hash(data: bytes) -> str:
    """Return a 12-char lowercase SHA-256 hex digest for cache fingerprinting."""
    return hashlib.sha256(data).hexdigest()[:12]


def _if_none_match_matches(header_value: str | None, etag: str) -> bool:
    """Return True when an RFC 9110 ``If-None-Match`` header matches ``etag``.

    Uses weak comparison per RFC 9110 §13.1.2: supports ``*``, comma-separated
    entity-tag lists, and ``W/`` weak ETag prefixes.
    """
    if not header_value:
        return False
    target = etag.strip()
    if target.startswith("W/"):
        target = target[2:].strip()
    if not target:
        return False
    for token in _ETAG_TOKEN_RE.findall(header_value):
        cleaned = token.strip()
        if cleaned == "*":
            return True
        if cleaned.startswith("W/"):
            cleaned = cleaned[2:].strip()
        if cleaned == target:
            return True
    return False


def _get_static_asset_entry(filename: str) -> _StaticAssetEntry | None:
    """Load and cache an allowlisted static asset with its SHA-256 fingerprint."""
    cached = _STATIC_ASSET_CACHE.get(filename)
    if cached is not None:
        return cached
    asset = _STATIC_ASSETS.get(filename)
    if asset is None:
        return None
    resource_name, content_type = asset
    resource = importlib.resources.files("spectra.static").joinpath(resource_name)
    data = resource.read_bytes()
    if filename == "webui.html":
        css_entry = _get_static_asset_entry("webui.css")
        js_entry = _get_static_asset_entry("webui.js")
        html_text = data.decode("utf-8")
        if css_entry is not None:
            html_text = html_text.replace(
                'href="/static/webui.css"',
                f'href="/static/webui.css?v={css_entry.version_hash}"',
                1,
            )
        if js_entry is not None:
            html_text = html_text.replace(
                'src="/static/webui.js"',
                f'src="/static/webui.js?v={js_entry.version_hash}"',
                1,
            )
        data = html_text.encode("utf-8")
    version_hash = _compute_short_hash(data)
    entry = _StaticAssetEntry(
        data=data,
        content_type=content_type,
        version_hash=version_hash,
        etag=f'"{version_hash}"',
    )
    _STATIC_ASSET_CACHE[filename] = entry
    return entry


def _load_static_asset(filename: str) -> tuple[bytes, str] | None:
    """Load an allowlisted static asset from ``spectra.static`` resources."""
    entry = _get_static_asset_entry(filename)
    if entry is None:
        return None
    return entry.data, entry.content_type


def _get_cached_schema_payload() -> tuple[bytes, str]:
    """Return process-cached JSON bytes and strong ETag for ``/api/config/schema``."""
    global _CACHED_SCHEMA_PAYLOAD
    if _CACHED_SCHEMA_PAYLOAD is None:
        payload = json.dumps(
            AppConfig.model_json_schema(),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        _CACHED_SCHEMA_PAYLOAD = (payload, f'"{_compute_short_hash(payload)}"')
    return _CACHED_SCHEMA_PAYLOAD


def _get_cached_defaults_payload() -> tuple[bytes, str]:
    """Return process-cached JSON bytes and strong ETag for ``/api/config/defaults``."""
    global _CACHED_DEFAULTS_PAYLOAD
    if _CACHED_DEFAULTS_PAYLOAD is None:
        payload = json.dumps(
            AppConfig().model_dump(mode="json"),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        _CACHED_DEFAULTS_PAYLOAD = (payload, f'"{_compute_short_hash(payload)}"')
    return _CACHED_DEFAULTS_PAYLOAD


def _is_config_file_corrupted(config_path: Path) -> bool:
    """Return True when an existing config file on disk fails parsing or validation."""
    try:
        if not config_path.exists():
            return False
        if not config_path.is_file():
            return True
        if config_path.stat().st_size > MAX_CONFIG_BODY_BYTES:
            return True
        raw_text = config_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
        AppConfig.model_validate(parsed)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, ValidationError):
        return True
    except OSError:
        return False
    return False


def _extract_request_token() -> str:
    """Extract a bearer or custom header token from the active Quart request."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header:
        scheme, _, value = auth_header.partition(" ")
        if scheme.lower() == "bearer":
            return value.strip()
    return request.headers.get("X-Spectra-Token", "").strip()


def _reject_json_constant(token: str) -> Any:
    """Reject non-RFC-8259 JSON constants (``NaN``, ``Infinity``, ``-Infinity``)."""
    raise ValueError(f"不允许使用非标准 JSON 常量 {token!r}。")


def _serialize_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    """Serialize Pydantic validation errors without echoing raw input secrets."""
    errors: list[dict[str, Any]] = []
    for err in exc.errors(include_url=False):
        loc = [
            part if isinstance(part, (str, int)) else str(part)
            for part in err.get("loc", ())
        ]
        errors.append(
            {
                "loc": loc,
                "msg": str(err.get("msg", "数值无效")),
                "type": str(err.get("type", "value_error")),
            }
        )
    return errors


def _is_secret_key_name(key: str) -> bool:
    low = key.lower()
    return low == "api_key" or low.endswith(("_token", "_secret", "_key", "_password"))


def _is_secret_keys_list_name(key: str) -> bool:
    return key.lower().endswith("_keys")


def _is_sensitive_header_name(header_name: str) -> bool:
    low = header_name.strip().lower()
    if low in _SENSITIVE_HEADER_NAMES:
        return True
    return any(
        tok in low for tok in ("token", "secret", "api-key", "apikey", "auth", "cookie")
    )


def _resolve_schema_node(
    node: dict[str, Any] | None, defs: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(node, dict):
        return {}
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        target = defs.get(ref.removeprefix("#/$defs/"))
        if isinstance(target, dict):
            merged = dict(target)
            for k, v in node.items():
                if k != "$ref":
                    merged[k] = v
            return merged
    any_of = node.get("anyOf")
    if isinstance(any_of, list):
        for option in any_of:
            if isinstance(option, dict) and option.get("type") != "null":
                resolved = _resolve_schema_node(option, defs)
                if resolved:
                    merged = dict(resolved)
                    for k, v in node.items():
                        if k != "anyOf":
                            merged[k] = v
                    return merged
    return node


def _mask_node(
    value: Any,
    schema_node: dict[str, Any] | None,
    defs: dict[str, Any],
    key_name: str = "",
) -> Any:
    resolved = _resolve_schema_node(schema_node, defs)
    is_x_secret = resolved.get("x_secret") is True

    if isinstance(value, dict):
        if key_name == "custom_headers":
            return {
                hk: (
                    SECRET_MASK
                    if _is_sensitive_header_name(str(hk))
                    and isinstance(hv, str)
                    and hv != ""
                    else hv
                )
                for hk, hv in value.items()
            }
        props = resolved.get("properties")
        prop_map = props if isinstance(props, dict) else {}
        return {
            k: _mask_node(v, prop_map.get(k), defs, str(k)) for k, v in value.items()
        }

    if isinstance(value, list):
        if is_x_secret or _is_secret_keys_list_name(key_name):
            return [
                SECRET_MASK if isinstance(item, str) and item != "" else item
                for item in value
            ]
        item_schema = resolved.get("items")
        return [_mask_node(item, item_schema, defs) for item in value]

    if isinstance(value, str):
        if (is_x_secret or _is_secret_key_name(key_name)) and value != "":
            return SECRET_MASK
        return value

    return value


def mask_config_secrets(
    data: Any,
    schema: dict[str, Any] | None = None,
) -> Any:
    """Recursively mask non-empty secret values in ``data`` with ``SECRET_MASK``."""
    resolved_schema = schema if schema is not None else AppConfig.model_json_schema()
    defs = resolved_schema.get("$defs")
    defs_map = defs if isinstance(defs, dict) else {}
    return _mask_node(data, resolved_schema, defs_map)


def _restore_node(
    incoming: Any,
    existing: Any,
    schema_node: dict[str, Any] | None,
    defs: dict[str, Any],
    key_name: str = "",
) -> Any:
    resolved = _resolve_schema_node(schema_node, defs)
    is_x_secret = resolved.get("x_secret") is True

    if isinstance(incoming, dict):
        existing_map = existing if isinstance(existing, dict) else {}
        if key_name == "custom_headers":
            existing_ci = {
                str(ek).strip().lower(): ev
                for ek, ev in existing_map.items()
                if isinstance(ev, str)
            }
            out_headers: dict[Any, Any] = {}
            for hk, hv in incoming.items():
                if _is_sensitive_header_name(str(hk)) and hv == SECRET_MASK:
                    if isinstance(existing_map.get(hk), str):
                        out_headers[hk] = existing_map[hk]
                    else:
                        out_headers[hk] = existing_ci.get(str(hk).strip().lower(), "")
                else:
                    out_headers[hk] = hv
            return out_headers
        props = resolved.get("properties")
        prop_map = props if isinstance(props, dict) else {}
        return {
            k: _restore_node(v, existing_map.get(k), prop_map.get(k), defs, str(k))
            for k, v in incoming.items()
        }

    if isinstance(incoming, list):
        existing_list = existing if isinstance(existing, list) else []
        if is_x_secret or _is_secret_keys_list_name(key_name):
            out_list: list[Any] = []
            for idx, item in enumerate(incoming):
                if item == SECRET_MASK:
                    if idx < len(existing_list) and isinstance(existing_list[idx], str):
                        out_list.append(existing_list[idx])
                    else:
                        out_list.append("")
                else:
                    out_list.append(item)
            return out_list
        item_schema = resolved.get("items")
        return [
            _restore_node(
                item,
                existing_list[idx] if idx < len(existing_list) else None,
                item_schema,
                defs,
            )
            for idx, item in enumerate(incoming)
        ]

    if isinstance(incoming, str):
        if (is_x_secret or _is_secret_key_name(key_name)) and incoming == SECRET_MASK:
            return existing if isinstance(existing, str) else ""
        return incoming

    return incoming


def restore_masked_secrets(
    incoming: Any,
    existing: Any,
    schema: dict[str, Any] | None = None,
) -> Any:
    """Restore unchanged ``SECRET_MASK`` sentinel values from ``existing`` config."""
    resolved_schema = schema if schema is not None else AppConfig.model_json_schema()
    defs = resolved_schema.get("$defs")
    defs_map = defs if isinstance(defs, dict) else {}
    return _restore_node(incoming, existing, resolved_schema, defs_map)


def _redact_raw_config_text(raw_text: str) -> str:
    """Best-effort redaction of secrets inside unparseable raw JSON text."""
    masked = _RAW_SECRET_JSON_RE.sub(rf"\1{SECRET_MASK}\3", raw_text)
    return redact_secrets(masked)


def _apply_hot_fields_to_baseline(baseline: AppConfig, updated: AppConfig) -> AppConfig:
    """Return a copy of ``baseline`` with all hot-reloadable fields updated."""
    next_base = baseline.model_copy(deep=True)
    for section, fields in HOT_RELOAD_FIELDS_BY_SECTION.items():
        base_sec = getattr(next_base, section, None)
        upd_sec = getattr(updated, section, None)
        if base_sec is None or upd_sec is None:
            continue
        for field_name in fields:
            val = getattr(upd_sec, field_name)
            if isinstance(val, list):
                val = list(val)
            elif isinstance(val, dict):
                val = dict(val)
            setattr(base_sec, field_name, val)
    return next_base


def _is_allowed_avatar_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    low = hostname.strip().lower().rstrip(".")
    return low == "qlogo.cn" or low.endswith(".qlogo.cn")


def _read_config_file_state(config_path: Path) -> tuple[int, dict[str, Any]]:
    """Read and validate ``config_path`` from disk for ``GET /api/config``."""
    if not config_path.exists():
        return (
            200,
            {
                "exists": False,
                "valid": True,
                "config": mask_config_secrets(AppConfig().model_dump(mode="json")),
                "errors": [],
            },
        )

    if not config_path.is_file():
        return (
            422,
            {
                "exists": True,
                "valid": False,
                "error_type": "invalid_path",
                "detail": f"配置路径不是常规文件：{config_path}",
                "raw_text": "",
                "raw_config": None,
                "errors": [
                    {
                        "loc": [],
                        "msg": "配置路径不是常规文件。",
                        "type": "io_error",
                    }
                ],
            },
        )

    file_size = config_path.stat().st_size
    if file_size > MAX_CONFIG_BODY_BYTES:
        return (
            422,
            {
                "exists": True,
                "valid": False,
                "error_type": "file_too_large",
                "detail": (
                    f"配置文件超出最大支持大小（{MAX_CONFIG_BODY_BYTES} 字节）。"
                ),
                "raw_text": "",
                "raw_config": None,
                "errors": [
                    {
                        "loc": [],
                        "msg": "配置文件超出大小限制。",
                        "type": "value_error",
                    }
                ],
            },
        )

    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return (
            422,
            {
                "exists": True,
                "valid": False,
                "error_type": "unicode_decode_error",
                "detail": f"配置文件不是有效的 UTF-8 编码：{exc}",
                "raw_text": "",
                "raw_config": None,
                "errors": [
                    {
                        "loc": [],
                        "msg": f"无效的 UTF-8 编码：{exc}",
                        "type": "unicode_decode",
                    }
                ],
            },
        )

    try:
        parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        return (
            422,
            {
                "exists": True,
                "valid": False,
                "error_type": "json_decode_error",
                "detail": (
                    f"JSON 语法无效（第 {exc.lineno} 行，第 {exc.colno} 列）：{exc.msg}"
                ),
                "raw_text": _redact_raw_config_text(raw_text),
                "raw_config": None,
                "errors": [
                    {
                        "loc": [],
                        "msg": (
                            f"第 {exc.lineno} 行第 {exc.colno} 列存在 JSON 语法错误："
                            f"{exc.msg}"
                        ),
                        "type": "json_invalid",
                    }
                ],
            },
        )
    except ValueError as exc:
        return (
            422,
            {
                "exists": True,
                "valid": False,
                "error_type": "json_decode_error",
                "detail": f"JSON 数值无效：{exc}",
                "raw_text": _redact_raw_config_text(raw_text),
                "raw_config": None,
                "errors": [
                    {
                        "loc": [],
                        "msg": f"JSON 数值无效：{exc}",
                        "type": "json_invalid",
                    }
                ],
            },
        )

    try:
        cfg = AppConfig.model_validate(parsed)
    except ValidationError as exc:
        masked_raw = mask_config_secrets(parsed) if isinstance(parsed, dict) else None
        safe_raw_text = (
            json.dumps(masked_raw, ensure_ascii=False, indent=2)
            if masked_raw is not None
            else _redact_raw_config_text(raw_text)
        )
        return (
            422,
            {
                "exists": True,
                "valid": False,
                "error_type": "validation_error",
                "detail": "配置文件未通过 Schema 校验。",
                "raw_text": safe_raw_text,
                "raw_config": masked_raw,
                "errors": _serialize_validation_errors(exc),
            },
        )

    return (
        200,
        {
            "exists": True,
            "valid": True,
            "config": mask_config_secrets(cfg.model_dump(mode="json")),
            "errors": [],
        },
    )


class _WebUIHypercornLogger(HypercornLogger):
    """Minimal Hypercorn logger that signals when the server starts listening."""

    def __init__(self, config: HypercornConfig) -> None:
        super().__init__(config)
        self._on_listening: Callable[[], None] | None = getattr(
            config, "_on_listening", None
        )

    async def info(self, message: str, *args: Any, **kwargs: Any) -> None:
        if message.startswith("Running on ") and self._on_listening is not None:
            self._on_listening()


class _BoundHypercornConfig(HypercornConfig):
    """Hypercorn config subclass capturing actual bound sockets for introspection."""

    def __init__(
        self,
        *,
        on_sockets_bound: Callable[[Sockets], None],
        on_listening: Callable[[], None],
    ) -> None:
        super().__init__()
        self._on_sockets_bound = on_sockets_bound
        self._on_listening = on_listening
        self.logger_class = _WebUIHypercornLogger

    def create_sockets(self) -> Sockets:
        sockets = super().create_sockets()
        self._on_sockets_bound(sockets)
        return sockets


def _resolve_relative_path(raw_path: Path, base_dir: Path) -> Path:
    """Resolve ``raw_path`` against ``base_dir`` when it is relative."""
    return raw_path if raw_path.is_absolute() else (base_dir / raw_path)


_SEALED_REPLAY_STATUSES: frozenset[str] = frozenset(
    {"completed", "failed", "cancelled"}
)


def _load_replay_group_names(
    meta: dict[str, Any],
    eval_dir: Path,
) -> dict[str, str]:
    """Extract read-only group_id -> group_name mapping for a replay run.

    Priority:
    1. ``meta["groups"]`` (supports both ``[{group_id, group_name}, ...]`` and
       ``{group_id: group_name}``).
    2. Fallback to ``datasets/<dataset_id>/dataset.db`` ``dataset_groups`` table.
    """
    groups: dict[str, str] = {}
    raw_groups = meta.get("groups")
    if isinstance(raw_groups, dict):
        for k, v in raw_groups.items():
            gid = str(k or "").strip()
            gname = str(v or "").strip()
            if gid and gname:
                groups[gid] = gname
    elif isinstance(raw_groups, list):
        for item in raw_groups:
            if isinstance(item, dict):
                gid = str(item.get("group_id") or "").strip()
                gname = str(item.get("group_name") or "").strip()
                if gid and gname:
                    groups[gid] = gname

    dataset_id = str(meta.get("dataset_id") or "").strip()
    if dataset_id:
        from spectra.eval_replay import resolve_eval_subdir

        try:
            ds_dir = resolve_eval_subdir(eval_dir, "datasets", dataset_id)
        except ValueError:
            ds_dir = None
        if ds_dir is not None:
            ds_db = ds_dir / "dataset.db"
            if ds_db.is_file():
                conn: sqlite3.Connection | None = None
                try:
                    uri = build_readonly_sqlite_uri(ds_db, immutable=True)
                    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
                    rows = conn.execute(
                        "SELECT group_id, group_name FROM dataset_groups"
                    ).fetchall()
                    for row in rows:
                        gid = str(row[0] or "").strip()
                        gname = str(row[1] or "").strip()
                        if gid and gname and not groups.get(gid):
                            groups[gid] = gname
                except sqlite3.Error:
                    pass
                finally:
                    if conn is not None:
                        conn.close()
    return groups


def _replay_file_fingerprint(
    replay_db_path: Path,
    meta_path: Path,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(ino, mtime_ns, size)`` for ``replay.db`` and ``meta.json``."""
    db_st = replay_db_path.stat()
    meta_st = meta_path.stat()
    return (
        db_st.st_ino,
        db_st.st_mtime_ns,
        db_st.st_size,
        meta_st.st_ino,
        meta_st.st_mtime_ns,
        meta_st.st_size,
    )


@dataclass(slots=True)
class ReplayRunHandle:
    """Isolated read-only store bundle for a single offline replay run."""

    run_id: str
    run_dir: Path
    replay_db_path: Path
    meta: dict[str, Any]
    immutable: bool
    file_fingerprint: tuple[int, int, int, int, int, int]
    db: Database
    message_store: MessageStore
    session_store: SessionStore
    topic_store: TopicStore
    trace_payload_store: TracePayloadStore
    model_call_store: ModelCallStore
    memory_store: MemoryStore
    kb_store: KnowledgeBase
    diary_store: DiaryStore
    sticker_store: StickerStore
    group_names: dict[str, str]
    dataset_media_cache_dir: Path | None
    _active_refs: int = 0
    _pending_close: bool = False
    _closed: bool = False
    _closed_event: asyncio.Event = field(default_factory=asyncio.Event)

    async def close(self) -> None:
        """Idempotently close all underlying SQLite connections for this handle."""
        if self._closed:
            self._closed_event.set()
            return
        self._closed = True
        try:
            self.model_call_store.close()
            await self.db.close()
        finally:
            self._closed_event.set()


class ReplayRunRegistry:
    """Bounded LRU registry of read-only :class:`ReplayRunHandle` instances."""

    def __init__(self, *, max_open: int = 4) -> None:
        self._max_open = max(1, int(max_open))
        self._lock = asyncio.Lock()
        self._handles: OrderedDict[str, ReplayRunHandle] = OrderedDict()
        self._draining: dict[str, list[ReplayRunHandle]] = {}

    @property
    def max_open(self) -> int:
        return self._max_open

    @property
    def open_run_ids(self) -> list[str]:
        return list(self._handles.keys())

    async def _checkout(
        self,
        run_id: str,
        *,
        eval_dir: Path,
        app_config: AppConfig,
        hold_ref: bool,
    ) -> ReplayRunHandle:
        from spectra.eval_replay import (
            inspect_run,
            resolve_eval_subdir,
            validate_eval_id,
        )

        safe_id = validate_eval_id(run_id)
        run_dir = resolve_eval_subdir(eval_dir, "runs", safe_id)
        meta_path = run_dir / "meta.json"
        replay_db_path = run_dir / "replay.db"
        if (
            not run_dir.is_dir()
            or not meta_path.is_file()
            or not replay_db_path.is_file()
        ):
            raise FileNotFoundError(f"Replay run not found: {safe_id}")

        try:
            current_fp = await asyncio.to_thread(
                _replay_file_fingerprint, replay_db_path, meta_path
            )
        except OSError as exc:
            raise FileNotFoundError(f"Replay run not found: {safe_id}") from exc

        to_close: list[ReplayRunHandle] = []
        async with self._lock:
            existing = self._handles.get(safe_id)
            if existing is not None:
                if (
                    existing.replay_db_path == replay_db_path
                    and existing.file_fingerprint == current_fp
                ):
                    if hold_ref:
                        existing._active_refs += 1
                    self._handles.move_to_end(safe_id)
                    return existing
                # File fingerprint changed (status transition, meta update, or
                # CLI --overwrite replacing inode): rotate handle safely.
                self._handles.pop(safe_id, None)
                existing._pending_close = True
                if existing._active_refs == 0:
                    to_close.append(existing)
                else:
                    self._draining.setdefault(safe_id, []).append(existing)

            meta = await asyncio.to_thread(inspect_run, safe_id, eval_dir=eval_dir)
            status = str(meta.get("status") or "").strip().lower()
            immutable = status in _SEALED_REPLAY_STATUSES

            group_names = await asyncio.to_thread(
                _load_replay_group_names, meta, eval_dir
            )
            dataset_media_cache_dir: Path | None = None
            dataset_id = str(meta.get("dataset_id") or "").strip()
            if dataset_id:
                try:
                    ds_dir = resolve_eval_subdir(eval_dir, "datasets", dataset_id)
                    candidate = ds_dir / "media_cache"
                    if candidate.is_dir():
                        dataset_media_cache_dir = candidate
                except ValueError:
                    dataset_media_cache_dir = None

            db = Database(replay_db_path, read_only=True, immutable=immutable)
            await db.connect()
            try:
                msg_store = MessageStore(db)
                sess_store = SessionStore(db, msg_store, app_config.session)
                topic_store = TopicStore(db)
                tp_store = TracePayloadStore(db)
                mc_store = await asyncio.to_thread(
                    ModelCallStore,
                    replay_db_path,
                    read_only=True,
                    immutable=immutable,
                )
                mem_store = MemoryStore(db, app_config.memory)
                kb_store = KnowledgeBase(db, app_config.kb)
                diary_store = DiaryStore(db, app_config)
                sticker_store = StickerStore(
                    db,
                    app_config.stickers,
                    timezone_name=app_config.session.timezone,
                )
            except BaseException:
                await db.close()
                raise

            handle = ReplayRunHandle(
                run_id=safe_id,
                run_dir=run_dir,
                replay_db_path=replay_db_path,
                meta=meta,
                immutable=immutable,
                file_fingerprint=current_fp,
                db=db,
                message_store=msg_store,
                session_store=sess_store,
                topic_store=topic_store,
                trace_payload_store=tp_store,
                model_call_store=mc_store,
                memory_store=mem_store,
                kb_store=kb_store,
                diary_store=diary_store,
                sticker_store=sticker_store,
                group_names=group_names,
                dataset_media_cache_dir=dataset_media_cache_dir,
                _active_refs=1 if hold_ref else 0,
            )
            self._handles[safe_id] = handle
            self._handles.move_to_end(safe_id)
            while len(self._handles) > self._max_open:
                ev_id, evicted = self._handles.popitem(last=False)
                evicted._pending_close = True
                if evicted._active_refs == 0:
                    to_close.append(evicted)
                else:
                    self._draining.setdefault(ev_id, []).append(evicted)

        for old in to_close:
            await old.close()
        return handle

    async def _release(self, handle: ReplayRunHandle) -> None:
        should_close = False
        async with self._lock:
            handle._active_refs = max(0, handle._active_refs - 1)
            if (
                handle._pending_close
                and handle._active_refs == 0
                and not handle._closed
            ):
                should_close = True
        if should_close:
            await handle.close()
            async with self._lock:
                bucket = self._draining.get(handle.run_id)
                if bucket is not None:
                    self._draining[handle.run_id] = [
                        h for h in bucket if h is not handle
                    ]
                    if not self._draining[handle.run_id]:
                        self._draining.pop(handle.run_id, None)

    @asynccontextmanager
    async def acquire(
        self,
        run_id: str,
        *,
        eval_dir: Path,
        app_config: AppConfig,
    ) -> AsyncIterator[ReplayRunHandle]:
        """Borrow a reference-counted read-only handle safe against LRU eviction."""
        handle = await self._checkout(
            run_id,
            eval_dir=eval_dir,
            app_config=app_config,
            hold_ref=True,
        )
        try:
            yield handle
        finally:
            await self._release(handle)

    async def get(
        self,
        run_id: str,
        *,
        eval_dir: Path,
        app_config: AppConfig,
    ) -> ReplayRunHandle:
        """Return a cached or newly opened read-only handle for ``run_id``."""
        return await self._checkout(
            run_id,
            eval_dir=eval_dir,
            app_config=app_config,
            hold_ref=False,
        )

    async def evict(self, run_id: str) -> None:
        """Remove ``run_id`` from the cache and wait until all handles are closed."""
        to_close: list[ReplayRunHandle] = []
        to_wait: list[ReplayRunHandle] = []
        async with self._lock:
            handle = self._handles.pop(run_id, None)
            if handle is not None:
                handle._pending_close = True
                if handle._active_refs == 0:
                    to_close.append(handle)
                else:
                    self._draining.setdefault(run_id, []).append(handle)
            for draining in self._draining.get(run_id, ()):
                to_wait.append(draining)
        for h in to_close:
            await h.close()
        for h in to_wait:
            await h._closed_event.wait()

    async def close_all(self) -> None:
        """Evict and close every open replay handle, waiting for active borrows."""
        to_close: list[ReplayRunHandle] = []
        to_wait: list[ReplayRunHandle] = []
        async with self._lock:
            handles = list(self._handles.values())
            self._handles.clear()
            for handle in handles:
                handle._pending_close = True
                if handle._active_refs == 0:
                    to_close.append(handle)
                else:
                    self._draining.setdefault(handle.run_id, []).append(handle)
            for bucket in self._draining.values():
                to_wait.extend(bucket)
        for handle in to_close:
            await handle.close()
        for handle in to_wait:
            await handle._closed_event.wait()


def _load_persona_storage_paths(config_path: Path) -> tuple[Path, Path]:
    """Resolve SQLite DB path and prompts directory for standalone WebUI mode."""
    base_dir = config_path.parent
    defaults = AppConfig()
    db_path = defaults.db.path
    prompts_dir = defaults.session.prompts_dir

    if config_path.exists() and config_path.is_file():
        try:
            cfg = load_config(config_path)
            db_path = cfg.db.path
            prompts_dir = cfg.session.prompts_dir
        except (
            ValidationError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            OSError,
        ):
            try:
                raw = json.loads(
                    config_path.read_text(encoding="utf-8"),
                    parse_constant=_reject_json_constant,
                )
                if isinstance(raw, dict):
                    db_raw = raw.get("db")
                    if isinstance(db_raw, dict) and isinstance(db_raw.get("path"), str):
                        if db_raw["path"].strip():
                            db_path = Path(db_raw["path"])
                    sess_raw = raw.get("session")
                    if isinstance(sess_raw, dict) and isinstance(
                        sess_raw.get("prompts_dir"), str
                    ):
                        if sess_raw["prompts_dir"].strip():
                            prompts_dir = Path(sess_raw["prompts_dir"])
            except (
                UnicodeDecodeError,
                json.JSONDecodeError,
                ValueError,
                OSError,
            ):
                pass

    return (
        _resolve_relative_path(db_path, base_dir),
        _resolve_relative_path(prompts_dir, base_dir),
    )


def _read_default_persona_id(config_path: Path) -> str:
    """Read ``session.default_persona_id`` from ``config_path`` with safe fallback."""
    if not config_path.exists() or not config_path.is_file():
        return SYSTEM_DEFAULT_PERSONA_ID
    try:
        cfg = load_config(config_path)
        return cfg.session.default_persona_id.strip() or SYSTEM_DEFAULT_PERSONA_ID
    except (ValidationError, UnicodeDecodeError, json.JSONDecodeError, OSError):
        try:
            raw = json.loads(
                config_path.read_text(encoding="utf-8"),
                parse_constant=_reject_json_constant,
            )
            if isinstance(raw, dict):
                sess_raw = raw.get("session")
                if isinstance(sess_raw, dict):
                    val = sess_raw.get("default_persona_id")
                    if isinstance(val, str) and val.strip():
                        return val.strip()
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OSError):
            pass
    return SYSTEM_DEFAULT_PERSONA_ID


def _load_standalone_app_config(config_path: Path) -> AppConfig:
    """Load :class:`AppConfig` for standalone WebUI helpers with safe fallback."""
    if config_path.exists() and config_path.is_file():
        try:
            return load_config(config_path)
        except (ValidationError, UnicodeDecodeError, json.JSONDecodeError, OSError):
            pass
    return AppConfig()


def _sticker_image_version(rec: StickerRecord) -> str:
    """Return a versioned cache-busting content fingerprint for a sticker image."""
    digest = (rec.sha256 or "").strip()
    token = digest[:12] if digest else str(rec.updated_at or rec.id)
    return f"{PREVIEW_VERSION}-{token}"


def _scan_media_cache_shas_sync(cache_dir: Path | None) -> set[str]:
    """Scan ``media_cache`` once via ``os.scandir`` for 64-hex stems."""
    if cache_dir is None or not cache_dir.is_dir():
        return set()
    shas: set[str] = set()
    try:
        with os.scandir(cache_dir) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                stem = Path(entry.name).stem.lower()
                if normalize_identity_sha256(stem) is not None:
                    shas.add(stem)
    except OSError:
        return shas
    return shas


def _serialize_sticker(
    rec: StickerRecord,
    *,
    obs_counts: Mapping[str, Mapping[str, int]] | None = None,
) -> dict[str, Any]:
    """Serialize a :class:`StickerRecord` into the WebUI API JSON payload."""
    obs = obs_counts.get(rec.sha256.lower()) if obs_counts is not None else None
    return {
        "id": rec.id,
        "sha256": rec.sha256,
        "image_v": _sticker_image_version(rec),
        "scope": rec.scope,
        "enabled": rec.enabled,
        "pack_id": rec.pack_id,
        "category": rec.category,
        "mime_type": rec.mime_type,
        "is_animated": rec.is_animated,
        "source": rec.source,
        "pinned": rec.pinned,
        "description": rec.description,
        "emotion_tags": list(rec.emotion_tags),
        "usage_scenarios": list(rec.usage_scenarios),
        "ocr_text": rec.ocr_text,
        "has_embedding": rec.embedding is not None,
        "embedding_model": rec.embedding_model,
        "use_count": rec.use_count,
        "last_used_at": rec.last_used_at,
        "created_at": rec.created_at,
        "updated_at": rec.updated_at,
        "revision": compute_sticker_metadata_revision(rec),
        "group_seen_count": int(obs.get("seen_count", 0)) if obs else 0,
        "group_speaker_count": int(obs.get("speaker_count", 0)) if obs else 0,
    }


def _resolve_sticker_file_path(
    file_path: Path, fallback_dir: Path | None
) -> Path | None:
    """Resolve sticker file path strictly within ``fallback_dir`` when set."""
    return resolve_sticker_file_path(file_path, fallback_dir)


def _read_sticker_bytes(file_path: Path, fallback_dir: Path | None) -> bytes | None:
    """Read raw sticker image bytes strictly within ``fallback_dir`` when set."""
    resolved = _resolve_sticker_file_path(file_path, fallback_dir)
    if resolved is None:
        return None
    try:
        return resolved.read_bytes()
    except OSError:
        return None


def _resolve_pack_dir(
    raw_pack_dir: str,
    config_path: Path,
    allowed_roots: Sequence[Path],
) -> tuple[Path | None, bool]:
    """Resolve ``raw_pack_dir`` and enforce ``allowed_roots`` directory boundary.

    Returns ``(resolved_dir, allowed)`` where ``allowed=False`` means the path
    points outside ``allowed_roots`` (caller should return 403 without leaking
    directory existence).
    """
    raw = Path(raw_pack_dir.strip())
    resolved_roots = [root.resolve() for root in allowed_roots]

    def _within_allowed(path: Path) -> bool:
        return any(path.is_relative_to(root) for root in resolved_roots)

    if raw.is_absolute():
        candidate = raw.resolve()
        if not _within_allowed(candidate):
            return None, False
        return (candidate if candidate.is_dir() else None), True

    rel_candidate = (config_path.parent / raw).resolve()
    if _within_allowed(rel_candidate):
        if rel_candidate.is_dir():
            return rel_candidate, True
        return None, True
    return None, False


_DIARY_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _parse_iso_timestamp_to_epoch(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _percentile_ms(sorted_vals: Sequence[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 1)
    idx = (len(sorted_vals) - 1) * pct
    lo = int(idx)
    hi = min(len(sorted_vals) - 1, lo + 1)
    val = sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)
    return round(val, 1)


def _summarize_latency_bucket(
    latencies: list[float], count: int, error_count: int
) -> dict[str, Any]:
    sorted_vals = sorted(latencies)
    return {
        "count": count,
        "error_count": error_count,
        "error_rate": round(error_count / count, 4) if count > 0 else None,
        "avg_ms": round(sum(sorted_vals) / len(sorted_vals), 1)
        if sorted_vals
        else None,
        "p50_ms": _percentile_ms(sorted_vals, 0.5),
        "p95_ms": _percentile_ms(sorted_vals, 0.95),
    }


def _compute_latency_health_sync(
    db_path: Path | str | None,
    *,
    from_ts: int | None,
    to_ts: int | None,
    session: str = "all",
    agent: str = "all",
) -> tuple[dict[str, Any], frozenset[str], frozenset[int]]:
    empty_overall = {
        "count": 0,
        "error_count": 0,
        "error_rate": None,
        "avg_ms": None,
        "p50_ms": None,
        "p95_ms": None,
    }
    empty_result: dict[str, Any] = {
        "sample_count": 0,
        "earliest_ts": None,
        "window_clipped": False,
        "overall": empty_overall,
        "by_agent": [],
        "by_model": [],
    }
    if db_path is None:
        return empty_result, frozenset(), frozenset()
    raw_path = str(db_path).strip()
    if not raw_path or raw_path == ":memory:":
        return empty_result, frozenset(), frozenset()
    resolved_db = Path(raw_path)
    if not resolved_db.is_file():
        return empty_result, frozenset(), frozenset()

    uri = build_readonly_sqlite_uri(resolved_db, immutable=False)
    conn: sqlite3.Connection | None = None
    earliest_ts: float | None = None
    rows: list[sqlite3.Row] = []
    sticker_reply_db_ids: set[int] = set()
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        has_mc = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_calls'"
        ).fetchone()
        if has_mc is not None:
            min_row = conn.execute(
                "SELECT MIN(started_at) AS min_ts FROM model_calls"
            ).fetchone()
            if min_row is not None and min_row["min_ts"] is not None:
                earliest_ts = float(min_row["min_ts"])
            clauses: list[str] = []
            params: list[Any] = []
            if from_ts is not None:
                clauses.append("started_at >= ?")
                params.append(float(from_ts))
            if to_ts is not None:
                clauses.append("started_at <= ?")
                params.append(float(to_ts))
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                "SELECT trace_id, session_key, scene, model, status, latency_ms "
                f"FROM model_calls {where_sql}",
                params,
            ).fetchall()

        has_msgs = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='messages'"
        ).fetchone()
        if has_msgs is not None:
            msg_cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "media_json" in msg_cols:
                msg_clauses = [
                    "role = 'assistant'",
                    "media_json LIKE '%sticker%'",
                ]
                msg_params: list[Any] = []
                if from_ts is not None:
                    msg_clauses.append("created_at >= ?")
                    msg_params.append(float(from_ts) - 60.0)
                if to_ts is not None:
                    msg_clauses.append("created_at <= ?")
                    msg_params.append(float(to_ts) + 60.0)
                msg_rows = conn.execute(
                    "SELECT id, media_json FROM messages "
                    f"WHERE {' AND '.join(msg_clauses)}",
                    msg_params,
                ).fetchall()
                for mr in msg_rows:
                    try:
                        media_list = json.loads(str(mr["media_json"] or "[]"))
                    except json.JSONDecodeError:
                        continue
                    if isinstance(media_list, list) and any(
                        isinstance(m, dict)
                        and (
                            str(m.get("kind") or "").strip().lower() == "sticker"
                            or str(m.get("category") or "").strip().lower() == "sticker"
                        )
                        for m in media_list
                    ):
                        sticker_reply_db_ids.add(int(mr["id"]))
    except sqlite3.Error:
        return empty_result, frozenset(), frozenset(sticker_reply_db_ids)
    finally:
        if conn is not None:
            conn.close()

    window_clipped = bool(
        from_ts is not None and earliest_ts is not None and float(from_ts) < earliest_ts
    )
    overall_lats: list[float] = []
    overall_count = 0
    overall_err = 0
    agent_acc: dict[str, tuple[list[float], int, int]] = {}
    model_acc: dict[str, tuple[list[float], int, int]] = {}
    critic_trace_ids: set[str] = set()

    for row in rows:
        rsk = normalize_usage_session_key(row["session_key"])
        if session == "__global__":
            if rsk != "":
                continue
        elif session != "all":
            if rsk != session:
                continue

        scene_str = str(row["scene"] or "").strip()
        if scene_str.lower() == "critic_gate":
            tid = str(row["trace_id"] or "").strip()
            if tid:
                critic_trace_ids.add(tid)

        ra = resolve_usage_agent(scene_str, "")
        if agent != "all" and ra != agent:
            continue

        is_err = str(row["status"] or "").strip().lower() != "ok"
        raw_lat = row["latency_ms"]
        lat_val: float | None = None
        if isinstance(raw_lat, (int, float)) and not isinstance(raw_lat, bool):
            fv = float(raw_lat)
            if math.isfinite(fv) and fv >= 0.0:
                lat_val = fv

        overall_count += 1
        if is_err:
            overall_err += 1
        if lat_val is not None:
            overall_lats.append(lat_val)

        ag_lats, ag_cnt, ag_err = agent_acc.get(ra, ([], 0, 0))
        if lat_val is not None:
            ag_lats.append(lat_val)
        agent_acc[ra] = (ag_lats, ag_cnt + 1, ag_err + (1 if is_err else 0))

        model_name = str(row["model"] or "").strip() or "unknown"
        m_lats, m_cnt, m_err = model_acc.get(model_name, ([], 0, 0))
        if lat_val is not None:
            m_lats.append(lat_val)
        model_acc[model_name] = (m_lats, m_cnt + 1, m_err + (1 if is_err else 0))

    by_agent = sorted(
        [
            {"agent": ag, **_summarize_latency_bucket(lats, cnt, err)}
            for ag, (lats, cnt, err) in agent_acc.items()
        ],
        key=lambda x: (-x["count"], x["agent"]),
    )
    by_model = sorted(
        [
            {"model": mod, **_summarize_latency_bucket(lats, cnt, err)}
            for mod, (lats, cnt, err) in model_acc.items()
        ],
        key=lambda x: (-x["count"], x["model"]),
    )
    return (
        {
            "sample_count": overall_count,
            "earliest_ts": int(earliest_ts) if earliest_ts is not None else None,
            "window_clipped": window_clipped,
            "overall": _summarize_latency_bucket(
                overall_lats, overall_count, overall_err
            ),
            "by_agent": by_agent,
            "by_model": by_model,
        },
        frozenset(critic_trace_ids),
        frozenset(sticker_reply_db_ids),
    )


def _compute_usage_funnel_sync(
    trace_path: Path,
    *,
    from_ts: int | None,
    to_ts: int | None,
    session: str = "all",
    critic_trace_ids: frozenset[str] = frozenset(),
    sticker_reply_db_ids: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    director_evaluated = 0
    director_replied = 0
    speaker_generated = 0
    speaker_no_reply = 0
    critic_triggered = 0
    critic_passed = 0
    critic_dropped = 0
    delivered = 0
    sticker_delivered = 0
    is_private_filter = session.startswith("private:")

    if trace_path.is_file():
        try:
            with trace_path.open("r", encoding="utf-8", errors="replace") as fp:
                for raw_line in fp:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    ts = _parse_iso_timestamp_to_epoch(rec.get("timestamp"))
                    if ts is None:
                        continue
                    if from_ts is not None and ts < float(from_ts):
                        continue
                    if to_ts is not None and ts > float(to_ts):
                        continue

                    rsk = normalize_usage_session_key(rec.get("session_key"))
                    if session == "__global__":
                        if rsk != "":
                            continue
                    elif session != "all":
                        if rsk != session:
                            continue

                    source = str(rec.get("source") or "").strip().lower()
                    reason = str(rec.get("reason") or "").strip().lower()
                    skip_reason = str(rec.get("skip_reason") or "").strip().lower()
                    should_reply = bool(rec.get("should_reply"))
                    reply_sent = bool(rec.get("reply_sent"))
                    dry_run = bool(rec.get("dry_run"))
                    reply_chars = rec.get("reply_chars")
                    trace_id = str(rec.get("trace_id") or "").strip()

                    raw_verdict = rec.get("critic_verdict")
                    if raw_verdict is None and isinstance(rec.get("critic_gate"), dict):
                        raw_verdict = rec["critic_gate"].get("verdict")
                    critic_verdict = str(raw_verdict or "").strip().upper()

                    is_director = (
                        source == "director"
                        or reason.startswith("director_")
                        or skip_reason.startswith("director_")
                    )
                    # Keep group/all funnel strictly monotonic on Director pipeline;
                    # only count non-Director traces when filtering a private session.
                    if not is_private_filter and not is_director:
                        continue

                    if is_director:
                        director_evaluated += 1
                        if should_reply:
                            director_replied += 1

                    is_no_reply = (
                        reason == "speaker_no_reply"
                        or skip_reason == "speaker_no_reply"
                    )
                    is_critic_drop = (
                        reason == "cancelled_critic"
                        or skip_reason == "cancelled_critic"
                        or critic_verdict == "DROP"
                    )
                    is_critic_pass = (not is_critic_drop) and (
                        critic_verdict == "PASS"
                        or (bool(trace_id) and trace_id in critic_trace_ids)
                    )
                    is_delivered = reply_sent or (
                        dry_run
                        and should_reply
                        and not rec.get("error")
                        and not is_no_reply
                        and not is_critic_drop
                        and not skip_reason.startswith("cancelled_")
                        and not reason.startswith("cancelled_")
                    )

                    if is_no_reply:
                        speaker_no_reply += 1
                    elif (
                        is_delivered
                        or is_critic_drop
                        or (
                            isinstance(reply_chars, int)
                            and not isinstance(reply_chars, bool)
                            and reply_chars > 0
                        )
                    ):
                        speaker_generated += 1

                    if is_critic_drop:
                        critic_dropped += 1
                        critic_triggered += 1
                    elif is_critic_pass:
                        critic_passed += 1
                        critic_triggered += 1

                    if is_delivered:
                        delivered += 1
                        raw_reply_db_id = rec.get("reply_db_id")
                        reply_db_id = (
                            int(raw_reply_db_id)
                            if isinstance(raw_reply_db_id, int)
                            and not isinstance(raw_reply_db_id, bool)
                            else None
                        )
                        stickers_sent = rec.get("stickers_sent")
                        tool_calls = rec.get("tool_calls")
                        sticker_count = rec.get("sticker_count")
                        has_sticker = (
                            (
                                reply_db_id is not None
                                and reply_db_id in sticker_reply_db_ids
                            )
                            or bool(
                                rec.get("sticker_delivered") or rec.get("sticker_sent")
                            )
                            or (
                                isinstance(stickers_sent, list)
                                and len(stickers_sent) > 0
                            )
                            or (
                                isinstance(sticker_count, int)
                                and not isinstance(sticker_count, bool)
                                and sticker_count > 0
                            )
                            or (
                                isinstance(tool_calls, list)
                                and any(
                                    str(t).strip().lower()
                                    in {"send_sticker", "sticker"}
                                    for t in tool_calls
                                )
                            )
                        )
                        if has_sticker:
                            sticker_delivered += 1
        except OSError:
            pass

    return {
        "director_evaluated": director_evaluated,
        "director_replied": director_replied,
        "speaker_generated": speaker_generated,
        "speaker_no_reply": speaker_no_reply,
        "critic_triggered": critic_triggered,
        "critic_passed": critic_passed,
        "critic_dropped": critic_dropped,
        "delivered": delivered,
        "sticker_delivered": sticker_delivered,
        "reply_rate": round(director_replied / director_evaluated, 4)
        if director_evaluated > 0
        else None,
        "critic_drop_rate": round(critic_dropped / critic_triggered, 4)
        if critic_triggered > 0
        else None,
        "sticker_rate": round(sticker_delivered / delivered, 4)
        if delivered > 0
        else None,
    }


def _is_valid_diary_date(raw: str) -> bool:
    """Return whether ``raw`` is a valid ``YYYY-MM-DD`` calendar date."""
    if not _DIARY_DATE_RE.match(raw):
        return False
    try:
        date.fromisoformat(raw)
    except ValueError:
        return False
    return True


def _serialize_daily_summary(rec: DailyDiaryRecord) -> dict[str, Any]:
    """Serialize summary metadata for a :class:`DailyDiaryRecord`."""
    return {
        "diary_date": rec.diary_date,
        "title": rec.title,
        "mood": rec.mood,
        "tier": rec.tier,
        "session_count": rec.session_count,
        "brief_pushed_at": rec.brief_pushed_at,
        "signature_text": rec.signature_text,
        "created_at": rec.created_at,
        "updated_at": rec.updated_at,
    }


def _serialize_daily_detail(rec: DailyDiaryRecord) -> dict[str, Any]:
    """Serialize full fields for a :class:`DailyDiaryRecord`."""
    return {
        **_serialize_daily_summary(rec),
        "public_diary": rec.public_diary,
        "private_diary": rec.private_diary,
        "owner_brief": rec.owner_brief,
    }


def _serialize_session_diary(rec: SessionDiaryRecord) -> dict[str, Any]:
    """Serialize a :class:`SessionDiaryRecord` for the WebUI diary view."""
    return {
        "id": rec.id,
        "diary_date": rec.diary_date,
        "session_key": rec.session_key,
        "group_id": rec.group_id,
        "user_id": rec.user_id,
        "is_private": rec.group_id is None,
        "user_msg_count": rec.user_msg_count,
        "bot_msg_count": rec.bot_msg_count,
        "worth_score": rec.worth_score,
        "weight": rec.weight,
        "mood": rec.mood,
        "summary": rec.summary,
        "highlights": list(rec.highlights),
        "unspoken_thought": rec.unspoken_thought,
        "owner_watch_item": rec.owner_watch_item,
        "created_at": rec.created_at,
    }


def _parse_forwarded_host(raw: str) -> str | None:
    """Parse and validate the first ``X-Forwarded-Host`` entry as ``host[:port]``."""
    first = raw.split(",", 1)[0].strip()
    if not first or any(ch.isspace() or ch in _FORBIDDEN_HOST_CHARS for ch in first):
        return None
    try:
        parsed = urlsplit(f"http://{first}")
        _ = parsed.port
    except ValueError:
        return None
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
        or parsed.netloc.lower() != first.lower()
    ):
        return None
    return first.lower()


def _effective_request_scheme_and_host(
    req: Any,
    *,
    trust_proxy_headers: bool = False,
) -> tuple[str, str]:
    """Return effective ``(scheme, host)`` for same-origin CSRF verification.

    When ``trust_proxy_headers`` is ``False``, forwarded proxy headers are
    ignored completely. When ``True``, ``X-Forwarded-Proto`` (strictly ``http``
    or ``https``) and ``X-Forwarded-Host`` (validated single ``host[:port]``)
    override ``req.scheme`` / ``req.host``, falling back safely on malformed
    values.
    """
    req_scheme = (getattr(req, "scheme", None) or "http").strip().lower()
    req_host = (getattr(req, "host", None) or "").strip().lower()
    if not trust_proxy_headers:
        return req_scheme, req_host

    headers = getattr(req, "headers", None)
    if headers is None:
        return req_scheme, req_host

    raw_proto = headers.get("X-Forwarded-Proto", "")
    if raw_proto:
        first_proto = raw_proto.split(",", 1)[0].strip().lower()
        if first_proto in {"http", "https"}:
            req_scheme = first_proto

    raw_host = headers.get("X-Forwarded-Host", "")
    if raw_host:
        parsed_host = _parse_forwarded_host(raw_host)
        if parsed_host is not None:
            req_host = parsed_host

    return req_scheme, req_host


def create_webui_app(
    webui_config: WebUIConfig,
    *,
    config_path: Path | str = Path("config.json"),
    bot_running: bool = False,
    max_body_bytes: int = MAX_CONFIG_BODY_BYTES,
    persona_store: PersonaStore | None = None,
    reply_ref_store: ReplyRefStore | None = None,
    sticker_store: StickerStore | None = None,
    diary_store: DiaryStore | None = None,
    diary_manager: DiaryManager | None = None,
    memory_store: MemoryStore | None = None,
    message_store: MessageStore | None = None,
    session_store: SessionStore | None = None,
    trace_payload_store: TracePayloadStore | None = None,
    model_call_store: ModelCallStore | None = None,
    usage_store: UsageStore | None = None,
    character_kb: CharacterKB | None = None,
    kb_store: KnowledgeBase | None = None,
    wd_tagger: WdTaggerEngine | None = None,
    character_detective: CharacterDetective | None = None,
    uptime_provider: Callable[[], tuple[float | None, float | None]] | None = None,
    adapter: NapCatAdapter | None = None,
    napcat_webui: NapCatWebUIClient | None = None,
    owner_channel: OwnerChannel | None = None,
    log_buffer: RingBufferLogHandler | None = None,
    media_cache_dir: Path | None = None,
    eval_dir: Path | str | None = None,
    on_config_saved: Callable[[AppConfig], Awaitable[None]] | None = None,
    bind_host: str | None = None,
    allowed_import_roots: Sequence[Path | str] | None = None,
    llm_client: LLMClient | None = None,
    llm_client_getter: Callable[[], LLMClient | None] | None = None,
    captioner_getter: Callable[[], ImageCaptioner | None] | None = None,
) -> Quart:
    """Build the Quart ASGI application for the Spectra-bot Config WebUI.

    Args:
        webui_config: Validated :class:`spectra.config.WebUIConfig`.
        config_path: Filesystem path to the target ``config.json`` file.
        bot_running: Whether the WebUI is running alongside an active bot.
        max_body_bytes: Maximum accepted JSON request body size in bytes.
        persona_store: Optional shared :class:`spectra.personas.PersonaStore`.
            When omitted, an owned standalone SQLite :class:`Database` and
            :class:`PersonaStore` are lazily initialized and closed cleanly on
            shutdown.
        sticker_store: Optional shared :class:`spectra.stickers.StickerStore`.
        adapter: Optional live :class:`spectra.napcat.NapCatAdapter` for QQ sync.

    Returns:
        Configured :class:`quart.Quart` ASGI application.
    """
    resolved_config_path = Path(config_path)
    explicit_eval_dir = Path(eval_dir) if eval_dir is not None else None
    replay_registry = ReplayRunRegistry(max_open=4)
    effective_bind_host = webui_config.host if bind_host is None else bind_host
    expected_token = webui_config.auth_token.strip()
    auth_required = bool(expected_token)
    trust_proxy_headers = bool(webui_config.trust_proxy_headers)
    extra_import_roots = [Path(p) for p in (allowed_import_roots or ())]
    try:
        runtime_baseline_cfg: AppConfig | None = load_config(resolved_config_path)
    except (ValidationError, UnicodeDecodeError, json.JSONDecodeError, OSError):
        runtime_baseline_cfg = None
    write_lock = asyncio.Lock()
    store_lock = asyncio.Lock()
    owned_db: Database | None = None
    owned_persona_store: PersonaStore | None = None
    owned_reply_ref_store: ReplyRefStore | None = None
    owned_captioner: ImageCaptioner | None = None
    owned_embedding_client: EmbeddingClient | None = None
    owned_sticker_store: StickerStore | None = None
    owned_sticker_agent_store: StickerAgentStore | None = None
    sticker_agent_session_locks: dict[str, asyncio.Lock] = {}
    owned_diary_store: DiaryStore | None = None
    owned_memory_store: MemoryStore | None = None
    owned_message_store: MessageStore | None = None
    owned_session_store: SessionStore | None = None
    owned_trace_payload_store: TracePayloadStore | None = None
    owned_model_call_store: ModelCallStore | None = None
    owned_model_call_observer_token: int | None = None
    owned_mc_init_task: asyncio.Task[ModelCallStore] | None = None
    app_closing = False
    owned_usage_store: UsageStore | None = None
    owned_character_kb: CharacterKB | None = None
    owned_kb_store: KnowledgeBase | None = None
    owned_avatar_client: httpx.AsyncClient | None = None
    owned_napcat_webui: NapCatWebUIClient | None = None
    owned_napcat_webui_sig: tuple[str, str, float] | None = None
    avatar_cache: OrderedDict[tuple[str, str], tuple[bytes, str]] = OrderedDict()
    installed_usage_callbacks: list[tuple[Any, Any]] = []
    import_task: asyncio.Task[None] | None = None
    prewarm_task: asyncio.Task[int] | None = None
    import_job: dict[str, Any] = {
        "running": False,
        "done": 0,
        "total": 0,
        "pack_dir": "",
        "result": None,
        "error": "",
    }
    version = _get_package_version()

    app = Quart(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = max_body_bytes
    app.config["JSON_SORT_KEYS"] = False
    app.config["replay_registry"] = replay_registry
    app.asgi_app = _DedupeVaryASGI(
        BrotliMiddleware(
            _CoalesceBodyASGI(app.asgi_app),
            quality=4,
            minimum_size=512,
            gzip_fallback=True,
            excluded_handlers=_COMPRESSION_EXCLUDED_HANDLERS,
        )
    )

    async def _resolve_eval_dir() -> Path:
        if explicit_eval_dir is not None:
            return explicit_eval_dir
        for st in (
            message_store,
            session_store,
            memory_store,
            trace_payload_store,
            owned_message_store,
            owned_memory_store,
        ):
            st_db = getattr(st, "_db", None)
            st_path = getattr(st_db, "db_path", None)
            if isinstance(st_path, Path) and str(st_path) != ":memory:":
                return st_path.parent / "eval"
        if owned_db is not None and str(owned_db.db_path) != ":memory:":
            return owned_db.db_path.parent / "eval"
        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        db_path = _resolve_relative_path(cfg.db.path, resolved_config_path.parent)
        return db_path.parent / "eval"

    async def _resolve_replay_handle(
        *,
        cfg: AppConfig | None = None,
    ) -> tuple[ReplayRunHandle | None, tuple[Response, int] | None]:
        raw_run_id = request.args.get("run_id", "").strip()
        if not raw_run_id:
            return None, None
        from spectra.eval_replay import validate_eval_id

        try:
            safe_id = validate_eval_id(raw_run_id)
        except ValueError:
            return None, _json_err(400, "Bad Request", f"无效的 run_id：{raw_run_id}")
        target_eval_dir = await _resolve_eval_dir()
        resolved_cfg = (
            cfg
            if cfg is not None
            else await asyncio.to_thread(
                _load_standalone_app_config,
                resolved_config_path,
            )
        )
        try:
            handle = await replay_registry._checkout(
                safe_id,
                eval_dir=target_eval_dir,
                app_config=resolved_cfg,
                hold_ref=True,
            )
        except ValueError as exc:
            return None, _json_err(400, "Bad Request", str(exc))
        except FileNotFoundError:
            return None, _json_err(404, "Not Found", f"未找到回放记录：{safe_id}")
        acquired: list[ReplayRunHandle] | None = getattr(
            g, "_acquired_replay_handles", None
        )
        if acquired is None:
            acquired = []
            g._acquired_replay_handles = acquired
        acquired.append(handle)
        return handle, None

    @app.teardown_request
    async def _release_request_replay_handles(
        _exc: BaseException | None,
    ) -> None:
        acquired: list[ReplayRunHandle] | None = getattr(
            g, "_acquired_replay_handles", None
        )
        if not acquired:
            return
        g._acquired_replay_handles = []
        for handle in acquired:
            await replay_registry._release(handle)

    async def _ensure_owned_db(db_path: Path) -> Database:
        nonlocal owned_db
        if owned_db is not None:
            return owned_db
        db = Database(db_path)
        await db.connect()
        owned_db = db
        return db

    async def _get_persona_store() -> PersonaStore:
        nonlocal owned_persona_store
        if persona_store is not None:
            return persona_store
        if owned_persona_store is not None:
            return owned_persona_store
        async with store_lock:
            if owned_persona_store is not None:
                return owned_persona_store
            db_path, prompts_dir = await asyncio.to_thread(
                _load_persona_storage_paths,
                resolved_config_path,
            )
            db = await _ensure_owned_db(db_path)
            store = PersonaStore(db, prompts_dir=prompts_dir)
            await store.init()
            owned_persona_store = store
            return store

    async def _get_reply_ref_store() -> ReplyRefStore:
        nonlocal owned_reply_ref_store, owned_embedding_client
        if reply_ref_store is not None:
            return reply_ref_store
        if owned_reply_ref_store is not None:
            return owned_reply_ref_store
        u_store = await _get_usage_store()
        await _get_model_call_store()
        async with store_lock:
            if owned_reply_ref_store is not None:
                return owned_reply_ref_store
            shared_db: Database | None = None
            for candidate in (
                persona_store,
                sticker_store,
                diary_store,
                memory_store,
                message_store,
                session_store,
                trace_payload_store,
                kb_store,
            ):
                cand_db = getattr(candidate, "_db", None)
                if isinstance(cand_db, Database):
                    shared_db = cand_db
                    break
            cfg = await asyncio.to_thread(
                _load_standalone_app_config,
                resolved_config_path,
            )
            if shared_db is not None:
                db = shared_db
            else:
                db_path = _resolve_relative_path(
                    cfg.db.path, resolved_config_path.parent
                )
                db = await _ensure_owned_db(db_path)
            emb_client: EmbeddingClient | None = owned_embedding_client
            if emb_client is None:
                for candidate in (memory_store, kb_store, sticker_store):
                    cand_emb = getattr(candidate, "_embedding_client", None)
                    if cand_emb is not None:
                        emb_client = cand_emb
                        break
            if emb_client is None and cfg.embedding.is_configured:
                owned_embedding_client = EmbeddingClient(
                    cfg.embedding, usage_callback=u_store.record_safe
                )
                emb_client = owned_embedding_client
            store = ReplyRefStore(db, embedding_client=emb_client)
            await store.init()
            owned_reply_ref_store = store
            return store

    async def _get_sticker_store() -> StickerStore:
        nonlocal owned_captioner, owned_embedding_client, owned_sticker_store
        if sticker_store is not None:
            return sticker_store
        if owned_sticker_store is not None:
            return owned_sticker_store
        u_store = await _get_usage_store()
        await _get_model_call_store()
        async with store_lock:
            if owned_sticker_store is not None:
                return owned_sticker_store
            cfg = await asyncio.to_thread(
                _load_standalone_app_config,
                resolved_config_path,
            )
            base_dir = resolved_config_path.parent
            db_path = _resolve_relative_path(cfg.db.path, base_dir)
            storage_dir = _resolve_relative_path(cfg.stickers.storage_dir, base_dir)
            sticker_cfg = cfg.stickers.model_copy(update={"storage_dir": storage_dir})
            db = await _ensure_owned_db(db_path)
            captioner: ImageCaptioner | None = None
            embedding_client: EmbeddingClient | None = None
            created_emb = False
            try:
                if cfg.vision.enabled:
                    captioner = ImageCaptioner(
                        db, cfg.vision, usage_callback=u_store.record_safe
                    )
                    await captioner.init()
                if owned_embedding_client is not None:
                    embedding_client = owned_embedding_client
                else:
                    embedding_client = EmbeddingClient(
                        cfg.embedding, usage_callback=u_store.record_safe
                    )
                    created_emb = True
                store = StickerStore(
                    db,
                    sticker_cfg,
                    captioner=captioner,
                    embedding_client=embedding_client,
                    timezone_name=cfg.session.timezone,
                )
                await store.init()
                store.start_prewarm_task()
            except BaseException:
                if captioner is not None:
                    await captioner.close()
                if created_emb and embedding_client is not None:
                    await embedding_client.close()
                raise
            owned_captioner = captioner
            if created_emb:
                owned_embedding_client = embedding_client
            owned_sticker_store = store
            return store

    async def _get_sticker_agent_store() -> StickerAgentStore:
        nonlocal owned_sticker_agent_store
        if owned_sticker_agent_store is not None:
            return owned_sticker_agent_store
        s_store = await _get_sticker_store()
        async with store_lock:
            if owned_sticker_agent_store is not None:
                return owned_sticker_agent_store
            db = getattr(s_store, "_db", None)
            if db is None:
                cfg = await asyncio.to_thread(
                    _load_standalone_app_config,
                    resolved_config_path,
                )
                db_path = _resolve_relative_path(
                    cfg.db.path, resolved_config_path.parent
                )
                db = await _ensure_owned_db(db_path)
            agent_store = StickerAgentStore(db)
            await agent_store.init()
            owned_sticker_agent_store = agent_store
            return agent_store

    async def _get_diary_store() -> DiaryStore:
        nonlocal owned_diary_store
        if diary_store is not None:
            return diary_store
        if owned_diary_store is not None:
            return owned_diary_store
        async with store_lock:
            if owned_diary_store is not None:
                return owned_diary_store
            cfg = await asyncio.to_thread(
                _load_standalone_app_config,
                resolved_config_path,
            )
            db_path = _resolve_relative_path(cfg.db.path, resolved_config_path.parent)
            db = await _ensure_owned_db(db_path)
            store = DiaryStore(db, cfg)
            await store.init()
            owned_diary_store = store
            return store

    async def _get_memory_store() -> MemoryStore:
        nonlocal owned_memory_store
        if memory_store is not None:
            return memory_store
        if owned_memory_store is not None:
            return owned_memory_store
        async with store_lock:
            if owned_memory_store is not None:
                return owned_memory_store
            cfg = await asyncio.to_thread(
                _load_standalone_app_config,
                resolved_config_path,
            )
            db_path = _resolve_relative_path(cfg.db.path, resolved_config_path.parent)
            db = await _ensure_owned_db(db_path)
            store = MemoryStore(db, cfg.memory)
            await store.init()
            owned_memory_store = store
            return store

    async def _get_message_store() -> MessageStore:
        nonlocal owned_message_store
        if message_store is not None:
            return message_store
        if owned_message_store is not None:
            return owned_message_store
        async with store_lock:
            if owned_message_store is not None:
                return owned_message_store
            cfg = await asyncio.to_thread(
                _load_standalone_app_config,
                resolved_config_path,
            )
            db_path = _resolve_relative_path(cfg.db.path, resolved_config_path.parent)
            db = await _ensure_owned_db(db_path)
            store = MessageStore(db)
            await store.init()
            owned_message_store = store
            return store

    async def _get_session_store() -> SessionStore:
        nonlocal owned_session_store
        if session_store is not None:
            return session_store
        if owned_session_store is not None:
            return owned_session_store
        msg_store = await _get_message_store()
        async with store_lock:
            if owned_session_store is not None:
                return owned_session_store
            cfg = await asyncio.to_thread(
                _load_standalone_app_config,
                resolved_config_path,
            )
            db_path = _resolve_relative_path(cfg.db.path, resolved_config_path.parent)
            db = getattr(msg_store, "_db", None) or await _ensure_owned_db(db_path)
            store = SessionStore(db, msg_store, cfg.session)
            await store.init()
            owned_session_store = store
            return store

    async def _resolve_media_cache_dir() -> Path | None:
        if media_cache_dir is not None:
            return media_cache_dir
        for st in (
            message_store,
            session_store,
            character_kb,
            sticker_store,
            owned_message_store,
            owned_character_kb,
            owned_sticker_store,
        ):
            st_db = getattr(st, "_db", None)
            st_path = getattr(st_db, "db_path", None)
            resolved = resolve_media_cache_dir(st_path)
            if resolved is not None:
                return resolved
        if owned_db is not None:
            resolved = resolve_media_cache_dir(owned_db.db_path)
            if resolved is not None:
                return resolved
        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        db_path = _resolve_relative_path(cfg.db.path, resolved_config_path.parent)
        return resolve_media_cache_dir(db_path)

    async def _get_trace_payload_store() -> TracePayloadStore:
        nonlocal owned_trace_payload_store
        if trace_payload_store is not None:
            return trace_payload_store
        if owned_trace_payload_store is not None:
            return owned_trace_payload_store
        async with store_lock:
            if owned_trace_payload_store is not None:
                return owned_trace_payload_store
            cfg = await asyncio.to_thread(
                _load_standalone_app_config,
                resolved_config_path,
            )
            db_path = _resolve_relative_path(cfg.db.path, resolved_config_path.parent)
            db = await _ensure_owned_db(db_path)
            store = TracePayloadStore(db)
            await store.init()
            owned_trace_payload_store = store
            return store

    def _call_sink_for_store(
        mc_store: ModelCallStore | None,
    ) -> ModelCallObserver | None:
        """Return per-scope sink; dispatch-time dedup prevents double recording."""
        return mc_store.record if mc_store is not None else None

    def _scoped_model_call(
        mc_store: ModelCallStore | None,
        *,
        trace_id: str,
        session_key: str,
        persona_id: str | None = None,
    ) -> Any:
        """Preserve any parent trace_id/session_key while attaching mc_store sink."""
        sink = _call_sink_for_store(mc_store)
        extra: dict[str, Any] = {}
        if persona_id is not None:
            extra["persona_id"] = persona_id
        if get_current_trace_id():
            return model_call_scope(sink=sink, **extra)
        return model_call_scope(
            trace_id=trace_id,
            session_key=session_key,
            sink=sink,
            **extra,
        )

    async def _get_model_call_store() -> ModelCallStore:
        nonlocal owned_model_call_store, owned_model_call_observer_token
        nonlocal owned_mc_init_task
        if model_call_store is not None:
            return model_call_store
        if owned_model_call_store is not None:
            return owned_model_call_store
        async with store_lock:
            if owned_model_call_store is not None:
                return owned_model_call_store
            shared_db_path = next(
                (
                    d.db_path
                    for c in (
                        trace_payload_store,
                        message_store,
                        session_store,
                        usage_store,
                    )
                    if (d := getattr(c, "_db", None)) is not None
                    and getattr(d, "db_path", None)
                ),
                None,
            )
            if shared_db_path is None:
                cfg = await asyncio.to_thread(
                    _load_standalone_app_config, resolved_config_path
                )
                shared_db_path = _resolve_relative_path(
                    cfg.db.path, resolved_config_path.parent
                )
            task = owned_mc_init_task
            if task is None or (
                task.done() and (task.cancelled() or task.exception() is not None)
            ):
                task = asyncio.create_task(
                    asyncio.to_thread(ModelCallStore, shared_db_path),
                    name="spectra-webui-mc-store-init",
                )
                owned_mc_init_task = task
            store = await asyncio.shield(task)
            if app_closing:
                if owned_mc_init_task is task:
                    owned_mc_init_task = None
                store.close()
                raise asyncio.CancelledError("WebUI shutting down")
            owned_mc_init_task = None
            owned_model_call_store = store
            owned_model_call_observer_token = register_global_model_call_observer(
                store.record, only_if_empty=True
            )
            return owned_model_call_store

    async def _get_usage_store() -> UsageStore:
        nonlocal owned_usage_store
        if usage_store is not None:
            return usage_store
        if owned_usage_store is not None:
            return owned_usage_store
        async with store_lock:
            if owned_usage_store is not None:
                return owned_usage_store
            shared_db: Database | None = None
            for candidate in (
                persona_store,
                sticker_store,
                diary_store,
                memory_store,
                message_store,
                session_store,
                trace_payload_store,
            ):
                cand_db = getattr(candidate, "_db", None)
                if isinstance(cand_db, Database):
                    shared_db = cand_db
                    break
            if shared_db is not None:
                db = shared_db
            else:
                cfg = await asyncio.to_thread(
                    _load_standalone_app_config,
                    resolved_config_path,
                )
                db_path = _resolve_relative_path(
                    cfg.db.path,
                    resolved_config_path.parent,
                )
                db = await _ensure_owned_db(db_path)
            store = UsageStore(db)
            await store.init()
            owned_usage_store = store
            return store

    async def _get_character_kb() -> CharacterKB:
        nonlocal owned_character_kb
        if character_kb is not None:
            return character_kb
        if owned_character_kb is not None:
            return owned_character_kb
        async with store_lock:
            if owned_character_kb is not None:
                return owned_character_kb
            shared_db: Database | None = None
            for candidate in (
                persona_store,
                sticker_store,
                diary_store,
                memory_store,
                message_store,
                session_store,
                trace_payload_store,
                usage_store,
            ):
                cand_db = getattr(candidate, "_db", None)
                if isinstance(cand_db, Database):
                    shared_db = cand_db
                    break
            if shared_db is not None:
                db = shared_db
            else:
                cfg = await asyncio.to_thread(
                    _load_standalone_app_config,
                    resolved_config_path,
                )
                db_path = _resolve_relative_path(
                    cfg.db.path,
                    resolved_config_path.parent,
                )
                db = await _ensure_owned_db(db_path)
            kb = CharacterKB(db)
            await kb.init()
            owned_character_kb = kb
            return kb

    async def _get_kb_store() -> KnowledgeBase:
        nonlocal owned_kb_store
        if kb_store is not None:
            return kb_store
        if owned_kb_store is not None:
            return owned_kb_store
        await _get_model_call_store()
        async with store_lock:
            if owned_kb_store is not None:
                return owned_kb_store
            shared_db: Database | None = None
            for candidate in (
                persona_store,
                sticker_store,
                diary_store,
                memory_store,
                message_store,
                session_store,
                trace_payload_store,
                usage_store,
                character_kb,
            ):
                cand_db = getattr(candidate, "_db", None)
                if isinstance(cand_db, Database):
                    shared_db = cand_db
                    break
            cfg = await asyncio.to_thread(
                _load_standalone_app_config,
                resolved_config_path,
            )
            if shared_db is not None:
                db = shared_db
            else:
                db_path = _resolve_relative_path(
                    cfg.db.path,
                    resolved_config_path.parent,
                )
                db = await _ensure_owned_db(db_path)
            emb_client = (
                getattr(memory_store, "_embedding_client", None)
                or owned_embedding_client
            )
            store = KnowledgeBase(db, cfg.kb, embedding_client=emb_client)
            await store.init()
            owned_kb_store = store
            return store

    def _get_uptime_info() -> tuple[float | None, float | None]:
        if uptime_provider is None:
            return None, None
        try:
            started_at, uptime_sec = uptime_provider()
        except Exception:
            logger.warning("Failed to query bot uptime.", exc_info=True)
            return None, None
        rounded = (
            round(max(0.0, float(uptime_sec)), 1) if uptime_sec is not None else None
        )
        return started_at, rounded

    def _get_muted_groups_summary() -> list[dict[str, Any]]:
        if adapter is None or not hasattr(adapter, "get_muted_groups_summary"):
            return []
        try:
            return list(adapter.get_muted_groups_summary())
        except Exception:
            logger.warning("Failed to query muted groups summary.", exc_info=True)
            return []

    def _get_muted_groups_map() -> dict[str, dict[str, Any]]:
        mute_map: dict[str, dict[str, Any]] = {}
        for item in _get_muted_groups_summary():
            if not isinstance(item, Mapping):
                continue
            gid = str(item.get("group_id") or "").strip()
            if not gid:
                continue
            mute_map[gid] = {
                "kind": item.get("kind"),
                "muted_until": item.get("muted_until"),
                "remaining_sec": item.get("remaining_sec"),
                "source": str(item.get("source") or "event"),
                "operator_name": str(item.get("operator_name") or ""),
            }
        return mute_map

    def _get_avatar_client() -> httpx.AsyncClient:
        nonlocal owned_avatar_client
        if owned_avatar_client is None:
            owned_avatar_client = httpx.AsyncClient(
                timeout=3.0,
                follow_redirects=False,
            )
        return owned_avatar_client

    async def _get_napcat_webui_client(
        cfg: AppConfig | None = None,
    ) -> NapCatWebUIClient:
        nonlocal owned_napcat_webui, owned_napcat_webui_sig
        resolved_cfg = (
            cfg
            if cfg is not None
            else await asyncio.to_thread(
                _load_standalone_app_config,
                resolved_config_path,
            )
        )
        sig = (
            resolved_cfg.napcat.webui_url.strip().rstrip("/"),
            resolved_cfg.napcat.webui_token,
            float(resolved_cfg.napcat.webui_timeout_sec),
        )
        if napcat_webui is not None:
            current_sig = getattr(napcat_webui, "config_signature", None)
            update_fn = getattr(napcat_webui, "update_config", None)
            if callable(update_fn) and current_sig != sig:
                await update_fn(resolved_cfg.napcat)
            return napcat_webui
        old_client: NapCatWebUIClient | None = None
        async with store_lock:
            if owned_napcat_webui is not None and owned_napcat_webui_sig == sig:
                return owned_napcat_webui
            old_client = owned_napcat_webui
            owned_napcat_webui = NapCatWebUIClient(resolved_cfg.napcat)
            owned_napcat_webui_sig = sig
            current = owned_napcat_webui
        if old_client is not None:
            await old_client.close()
        return current

    def _get_adapter_connection_status(cfg: AppConfig) -> dict[str, Any]:
        if adapter is not None:
            return adapter.get_connection_status()
        return {
            "ws_connected": False,
            "qq_online": None,
            "self_id": None,
            "last_heartbeat_at": None,
            "heartbeat_age_sec": None,
            "last_lifecycle_event": "",
            "reconnect_attempts": 0,
            "last_reconnect_at": None,
            "last_error": "",
            "auto_reconnect_enabled": bool(cfg.napcat.auto_reconnect),
        }

    async def _close_owned_resources() -> None:
        nonlocal owned_db, owned_persona_store, owned_reply_ref_store, owned_captioner
        nonlocal owned_embedding_client, owned_sticker_store, owned_diary_store
        nonlocal owned_sticker_agent_store
        nonlocal owned_memory_store, owned_message_store, owned_session_store
        nonlocal owned_trace_payload_store, owned_usage_store, owned_avatar_client
        nonlocal owned_model_call_store, owned_model_call_observer_token
        nonlocal owned_mc_init_task, owned_character_kb, owned_kb_store, app_closing
        app_closing = True
        nonlocal import_task, prewarm_task, owned_napcat_webui, owned_napcat_webui_sig
        task = import_task
        import_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        pw_task = prewarm_task
        prewarm_task = None
        if pw_task is not None and not pw_task.done():
            pw_task.cancel()
            await asyncio.gather(pw_task, return_exceptions=True)
        mc_init_task = owned_mc_init_task
        owned_mc_init_task = None
        if mc_init_task is not None:
            try:
                orphan_store = await mc_init_task
            except BaseException:
                orphan_store = None
            if orphan_store is not None and orphan_store is not owned_model_call_store:
                orphan_store.close()
        async with store_lock:
            captioner = owned_captioner
            embedding_client = owned_embedding_client
            avatar_client = owned_avatar_client
            nc_webui = owned_napcat_webui
            s_store = owned_sticker_store
            rr_store = owned_reply_ref_store
            db = owned_db
            owned_captioner = None
            owned_embedding_client = None
            owned_avatar_client = None
            owned_napcat_webui = None
            owned_napcat_webui_sig = None
            owned_sticker_store = None
            owned_sticker_agent_store = None
            owned_diary_store = None
            owned_memory_store = None
            owned_message_store = None
            owned_session_store = None
            owned_trace_payload_store = None
            mc_store = owned_model_call_store
            owned_model_call_store = None
            mc_observer_token = owned_model_call_observer_token
            owned_model_call_observer_token = None
            owned_usage_store = None
            owned_character_kb = None
            owned_kb_store = None
            owned_persona_store = None
            owned_reply_ref_store = None
            owned_db = None
            avatar_cache.clear()
        for ext_client, installed_cb in installed_usage_callbacks:
            if getattr(ext_client, "_usage_callback", None) is installed_cb:
                setter = getattr(ext_client, "set_usage_callback", None)
                if callable(setter):
                    setter(None)
        installed_usage_callbacks.clear()
        await replay_registry.close_all()
        if s_store is not None:
            await s_store.close()
        if rr_store is not None:
            await rr_store.close()
        unregister_global_model_call_observer(mc_observer_token)
        if mc_store is not None:
            mc_store.close()
        if nc_webui is not None:
            await nc_webui.close()
        if avatar_client is not None:
            await avatar_client.aclose()
        if captioner is not None:
            await captioner.close()
        if embedding_client is not None:
            await embedding_client.close()
        if db is not None:
            await db.close()

    app.config["_close_owned_persona_store"] = _close_owned_resources

    @app.before_serving
    async def _startup_background_tasks() -> None:
        nonlocal prewarm_task
        if model_call_store is None:
            try:
                await _get_model_call_store()
            except Exception:
                logger.warning(
                    "Failed to initialize standalone ModelCallStore at startup.",
                    exc_info=True,
                )
        if sticker_store is not None and (prewarm_task is None or prewarm_task.done()):

            async def _run_prewarm() -> int:
                try:
                    return await sticker_store.prewarm_preview_cache(concurrency=2)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "WebUI sticker preview prewarm failed.", exc_info=True
                    )
                    return 0

            prewarm_task = asyncio.create_task(
                _run_prewarm(), name="spectra-webui-sticker-prewarm"
            )

    @app.after_serving
    async def _shutdown_owned_resources() -> None:
        await _close_owned_resources()

    def _unauthorized_response() -> tuple[Response, int]:
        resp = jsonify(
            {
                "error": "Unauthorized",
                "detail": "需要提供有效的身份验证令牌。",
            }
        )
        resp.headers["WWW-Authenticate"] = "Bearer"
        return resp, 401

    def _is_authenticated() -> bool:
        if not auth_required:
            return True
        provided = _extract_request_token()
        return bool(
            provided
            and hmac.compare_digest(
                provided.encode("utf-8"),
                expected_token.encode("utf-8"),
            )
        )

    def _check_auth() -> tuple[Response, int] | None:
        if not _is_authenticated():
            return _unauthorized_response()
        return None

    @app.before_request
    async def _guard_loopback_dns_rebinding() -> tuple[Response, int] | None:
        if auth_required or not _is_loopback_host(effective_bind_host):
            return None
        raw_host = (request.host or "").strip()
        try:
            parsed_host = urlsplit(f"http://{raw_host}")
        except ValueError:
            parsed_host = None
        hostname = (
            parsed_host.hostname
            if parsed_host is not None
            and parsed_host.username is None
            and parsed_host.password is None
            else None
        )
        if not hostname or hostname.lower() not in _LOOPBACK_HOSTNAMES:
            return (
                jsonify(
                    {
                        "error": "Forbidden",
                        "detail": "回环免认证模式仅允许通过本机地址访问。",
                    }
                ),
                403,
            )
        return None

    @app.before_request
    async def _guard_replay_read_only_writes() -> tuple[Response, int] | None:
        if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
            return None
        path = request.path or ""
        if not path.startswith("/api/") or path.startswith("/api/eval/"):
            return None
        if not _is_authenticated():
            return None
        if request.args.get("run_id", "").strip():
            return _json_err(403, "Forbidden", "回放只读模式禁止修改数据。")
        if request.is_json:
            body = await request.get_json(silent=True)
            if isinstance(body, dict) and str(body.get("run_id") or "").strip():
                return _json_err(403, "Forbidden", "回放只读模式禁止修改数据。")
        return None

    def _forbidden_cross_origin() -> tuple[Response, int]:
        return (
            jsonify(
                {
                    "error": "Forbidden",
                    "detail": "不允许跨源请求。",
                }
            ),
            403,
        )

    def _check_same_origin() -> tuple[Response, int] | None:
        sec_fetch_site = request.headers.get("Sec-Fetch-Site", "").strip().lower()
        if sec_fetch_site and sec_fetch_site not in {"same-origin", "none"}:
            return _forbidden_cross_origin()
        req_scheme, req_host = _effective_request_scheme_and_host(
            request,
            trust_proxy_headers=trust_proxy_headers,
        )
        origin = request.headers.get("Origin", "").strip()
        if origin:
            parsed = urlsplit(origin)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.netloc
                or parsed.scheme.lower() != req_scheme
                or parsed.netloc.lower() != req_host
            ):
                return _forbidden_cross_origin()
            return None
        referer = request.headers.get("Referer", "").strip()
        if referer:
            parsed_ref = urlsplit(referer)
            if (
                parsed_ref.scheme not in {"http", "https"}
                or not parsed_ref.netloc
                or parsed_ref.scheme.lower() != req_scheme
                or parsed_ref.netloc.lower() != req_host
            ):
                return _forbidden_cross_origin()
        return None

    async def _parse_json_object() -> tuple[
        dict[str, Any] | None, Response | None, int
    ]:
        if not request.is_json:
            return (
                None,
                jsonify(
                    {
                        "error": "Unsupported Media Type",
                        "detail": "请求的 Content-Type 必须为 application/json。",
                    }
                ),
                415,
            )

        content_length = request.content_length
        if content_length is not None and content_length > max_body_bytes:
            return (
                None,
                jsonify(
                    {
                        "error": "Payload Too Large",
                        "detail": f"请求体超出最大允许大小（{max_body_bytes} 字节）。",
                    }
                ),
                413,
            )

        raw_bytes = await request.get_data(cache=False, as_text=False)
        if len(raw_bytes) > max_body_bytes:
            return (
                None,
                jsonify(
                    {
                        "error": "Payload Too Large",
                        "detail": f"请求体超出最大允许大小（{max_body_bytes} 字节）。",
                    }
                ),
                413,
            )

        try:
            payload = json.loads(
                raw_bytes.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            return (
                None,
                jsonify(
                    {
                        "error": "Invalid JSON",
                        "detail": f"请求体无法解析为有效 JSON：{exc}",
                    }
                ),
                400,
            )

        if not isinstance(payload, dict):
            return (
                None,
                jsonify(
                    {
                        "valid": False,
                        "saved": False,
                        "detail": "请求体必须是合法的 JSON 对象（{ ... }）。",
                        "errors": [
                            {
                                "loc": [],
                                "msg": "根配置必须是合法的 JSON 对象（{ ... }）。",
                                "type": "model_type",
                            }
                        ],
                    }
                ),
                422,
            )

        return payload, None, 200

    @app.after_request
    async def _apply_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        elif request.path == "/":
            response.headers.setdefault("Cache-Control", "no-cache")
        else:
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.errorhandler(413)
    async def _handle_payload_too_large(_: Exception) -> tuple[Response, int]:
        return (
            jsonify(
                {
                    "error": "Payload Too Large",
                    "detail": f"请求体超出最大允许大小（{max_body_bytes} 字节）。",
                }
            ),
            413,
        )

    @app.get("/")
    async def _serve_index() -> Response:
        entry = _get_static_asset_entry("webui.html")
        assert entry is not None
        headers = {
            "Content-Security-Policy": _INDEX_HTML_CSP,
            "Cache-Control": "no-cache",
            "ETag": entry.etag,
            "Vary": "Accept-Encoding",
        }
        if _if_none_match_matches(request.headers.get("If-None-Match"), entry.etag):
            return Response(b"", status=304, headers=headers)
        return Response(
            entry.data,
            status=200,
            mimetype=entry.content_type,
            headers=headers,
        )

    @app.get("/static/<path:filename>")
    async def _serve_static(filename: str) -> Response | tuple[Response, int]:
        entry = _get_static_asset_entry(filename)
        if entry is None:
            return jsonify({"error": "Not Found"}), 404
        version_param = request.args.get("v", "")
        cache_control = (
            _STATIC_IMMUTABLE_CACHE_CONTROL
            if version_param == entry.version_hash
            else _STATIC_REVALIDATE_CACHE_CONTROL
        )
        headers = {
            "Cache-Control": cache_control,
            "ETag": entry.etag,
            "Vary": "Accept-Encoding",
        }
        if _if_none_match_matches(request.headers.get("If-None-Match"), entry.etag):
            return Response(b"", status=304, headers=headers)
        return Response(
            entry.data,
            status=200,
            mimetype=entry.content_type,
            headers=headers,
        )

    @app.get("/api/meta")
    async def _get_meta() -> Response:
        if auth_required and not _is_authenticated():
            return jsonify(
                {
                    "auth_required": True,
                    "authenticated": False,
                }
            )
        config_corrupted = await asyncio.to_thread(
            _is_config_file_corrupted,
            resolved_config_path,
        )
        return jsonify(
            {
                "version": version,
                "config_path": str(resolved_config_path),
                "auth_required": auth_required,
                "authenticated": True,
                "bot_running": bot_running,
                "config_corrupted": config_corrupted,
            }
        )

    @app.get("/api/config/schema")
    async def _get_schema() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, etag = _get_cached_schema_payload()
        headers = {
            "Cache-Control": "private, no-cache",
            "ETag": etag,
            "Vary": "Accept-Encoding",
        }
        if _if_none_match_matches(request.headers.get("If-None-Match"), etag):
            return Response(b"", status=304, headers=headers)
        return Response(
            payload,
            status=200,
            mimetype="application/json",
            headers=headers,
        )

    @app.get("/api/config/defaults")
    async def _get_defaults() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, etag = _get_cached_defaults_payload()
        headers = {
            "Cache-Control": "private, no-cache",
            "ETag": etag,
            "Vary": "Accept-Encoding",
        }
        if _if_none_match_matches(request.headers.get("If-None-Match"), etag):
            return Response(b"", status=304, headers=headers)
        return Response(
            payload,
            status=200,
            mimetype="application/json",
            headers=headers,
        )

    @app.get("/api/config")
    async def _get_config() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        try:
            status_code, body = await asyncio.to_thread(
                _read_config_file_state,
                resolved_config_path,
            )
        except OSError as exc:
            logger.warning("Failed to read configuration file: %s", exc)
            return (
                jsonify(
                    {
                        "error": "Read Error",
                        "detail": f"无法读取配置文件：{exc}",
                    }
                ),
                500,
            )
        return jsonify(body), status_code

    def _load_existing_config_dict_sync() -> dict[str, Any]:
        try:
            return load_config(resolved_config_path).model_dump(mode="json")
        except (ValidationError, UnicodeDecodeError, json.JSONDecodeError, OSError):
            pass
        try:
            raw_obj = json.loads(
                resolved_config_path.read_text(encoding="utf-8"),
                parse_constant=_reject_json_constant,
            )
            return raw_obj if isinstance(raw_obj, dict) else {}
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OSError):
            return {}

    @app.post("/api/config/validate")
    async def _validate_config() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        existing_dict = await asyncio.to_thread(_load_existing_config_dict_sync)
        restored_payload = restore_masked_secrets(payload, existing_dict)
        try:
            cfg = AppConfig.model_validate(restored_payload)
        except ValidationError as exc:
            return (
                jsonify(
                    {
                        "valid": False,
                        "errors": _serialize_validation_errors(exc),
                    }
                ),
                422,
            )
        return (
            jsonify(
                {
                    "valid": True,
                    "normalized": mask_config_secrets(cfg.model_dump(mode="json")),
                }
            ),
            200,
        )

    @app.put("/api/config")
    async def _put_config() -> Response | tuple[Response, int]:
        nonlocal runtime_baseline_cfg
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        async with write_lock:
            existing_dict = await asyncio.to_thread(_load_existing_config_dict_sync)
            restored_payload = restore_masked_secrets(payload, existing_dict)
            try:
                cfg = AppConfig.model_validate(restored_payload)
            except ValidationError as exc:
                return (
                    jsonify(
                        {
                            "saved": False,
                            "errors": _serialize_validation_errors(exc),
                        }
                    ),
                    422,
                )

            try:
                await asyncio.to_thread(save_config, cfg, resolved_config_path)
            except OSError as exc:
                logger.warning("Failed to save configuration file: %s", exc)
                return (
                    jsonify(
                        {
                            "saved": False,
                            "error": "Write Error",
                            "detail": f"无法保存配置文件：{exc}",
                        }
                    ),
                    500,
                )

            restart_required = (
                True
                if runtime_baseline_cfg is None
                else config_change_requires_restart(runtime_baseline_cfg, cfg)
            )
            hot_reloaded = False
            if on_config_saved is not None:
                try:
                    await on_config_saved(cfg)
                except Exception:
                    logger.warning(
                        "Failed to hot-reload configuration after saving.",
                        exc_info=True,
                    )
                    hot_reloaded = False
                    restart_required = True
                else:
                    if runtime_baseline_cfg is not None:
                        runtime_baseline_cfg = _apply_hot_fields_to_baseline(
                            runtime_baseline_cfg, cfg
                        )
                    hot_reloaded = not restart_required
            elif napcat_webui is not None:
                update_fn = getattr(napcat_webui, "update_config", None)
                if callable(update_fn):
                    try:
                        await update_fn(cfg.napcat)
                    except Exception:
                        logger.warning(
                            "Failed to update NapCat WebUI client after saving config.",
                            exc_info=True,
                        )

        logger.info(
            "Saved updated configuration to %s (restart_required=%s, hot_reloaded=%s)",
            resolved_config_path,
            restart_required,
            hot_reloaded,
        )
        return (
            jsonify(
                {
                    "saved": True,
                    "restart_required": restart_required,
                    "hot_reloaded": hot_reloaded,
                    "config": mask_config_secrets(cfg.model_dump(mode="json")),
                }
            ),
            200,
        )

    async def _get_speaker_prompt_loader() -> PromptLoader:
        active_persona_store = persona_store or owned_persona_store
        if active_persona_store is not None:
            injected_loader = getattr(active_persona_store, "prompt_loader", None)
            if isinstance(injected_loader, PromptLoader):
                return injected_loader
        _, prompts_dir = await asyncio.to_thread(
            _load_persona_storage_paths,
            resolved_config_path,
        )
        return PromptLoader(prompts_dir)

    @app.get("/api/prompts/speaker-system")
    async def _get_speaker_system_prompt() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        loader = await _get_speaker_prompt_loader()
        status = await asyncio.to_thread(loader.get_speaker_system_prompt_status)
        return jsonify(status), 200

    @app.put("/api/prompts/speaker-system")
    async def _put_speaker_system_prompt() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        raw_content = payload.get("content")
        if not isinstance(raw_content, str) or not raw_content.strip():
            return (
                jsonify(
                    {
                        "error": "Validation Error",
                        "detail": "系统底座设定 content 必须为非空字符串。",
                    }
                ),
                422,
            )

        loader = await _get_speaker_prompt_loader()
        try:
            await asyncio.to_thread(loader.save_speaker_system_prompt, raw_content)
        except ValueError as exc:
            return jsonify({"error": "Validation Error", "detail": str(exc)}), 422
        except OSError as exc:
            logger.exception("Failed to write speaker_system.md: %s", exc)
            return (
                jsonify(
                    {
                        "error": "Internal Server Error",
                        "detail": f"写入 speaker_system.md 失败：{exc}",
                    }
                ),
                500,
            )
        status = await asyncio.to_thread(loader.get_speaker_system_prompt_status)
        return jsonify(status), 200

    @app.post("/api/prompts/speaker-system/reset")
    async def _reset_speaker_system_prompt() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        loader = await _get_speaker_prompt_loader()
        try:
            await asyncio.to_thread(loader.reset_speaker_system_prompt)
        except OSError as exc:
            logger.exception("Failed to reset speaker_system.md: %s", exc)
            return (
                jsonify(
                    {
                        "error": "Internal Server Error",
                        "detail": f"恢复 speaker_system.md 默认失败：{exc}",
                    }
                ),
                500,
            )
        status = await asyncio.to_thread(loader.get_speaker_system_prompt_status)
        return jsonify(status), 200

    @app.get("/api/personas")
    async def _list_personas() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        store = await _get_persona_store()
        personas = await store.list_personas()
        bindings = await store.list_bindings()
        default_persona_id = await asyncio.to_thread(
            _read_default_persona_id,
            resolved_config_path,
        )
        return (
            jsonify(
                {
                    "personas": [p.to_dict() for p in personas],
                    "bindings": [b.to_dict() for b in bindings],
                    "default_persona_id": default_persona_id,
                }
            ),
            200,
        )

    @app.post("/api/personas")
    async def _create_persona() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        store = await _get_persona_store()
        try:
            record = await store.create_persona(
                persona_id=payload.get("persona_id"),  # type: ignore[arg-type]
                system_prompt=payload.get("system_prompt"),  # type: ignore[arg-type]
                begin_dialogs=payload.get("begin_dialogs", []),
                custom_error_message=payload.get("custom_error_message", ""),
                director_persona_card=payload.get("director_persona_card", ""),
            )
        except PersonaExistsError as exc:
            return jsonify({"error": "Conflict", "detail": str(exc)}), 409
        except ValueError as exc:
            return jsonify({"error": "Validation Error", "detail": str(exc)}), 422

        return jsonify({"persona": record.to_dict()}), 201

    @app.put("/api/personas/<persona_id>")
    async def _update_persona(persona_id: str) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        store = await _get_persona_store()
        try:
            record = await store.update_persona(
                persona_id,
                system_prompt=payload.get("system_prompt"),  # type: ignore[arg-type]
                begin_dialogs=payload.get("begin_dialogs", []),
                custom_error_message=payload.get("custom_error_message", ""),
                director_persona_card=payload.get("director_persona_card", ""),
            )
        except PersonaNotFoundError as exc:
            return jsonify({"error": "Not Found", "detail": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": "Validation Error", "detail": str(exc)}), 422

        return jsonify({"persona": record.to_dict()}), 200

    @app.delete("/api/personas/<persona_id>")
    async def _delete_persona(persona_id: str) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        if persona_id.strip() == SYSTEM_DEFAULT_PERSONA_ID:
            return (
                jsonify(
                    {
                        "error": "Bad Request",
                        "detail": "系统内置默认人格（default）不可删除。",
                    }
                ),
                400,
            )

        store = await _get_persona_store()
        try:
            deleted = await store.delete_persona(persona_id)
        except ValueError as exc:
            return jsonify({"error": "Validation Error", "detail": str(exc)}), 422
        if not deleted:
            return (
                jsonify(
                    {
                        "error": "Not Found",
                        "detail": f"人格预设「{persona_id.strip()}」不存在。",
                    }
                ),
                404,
            )
        return jsonify({"deleted": True, "persona_id": persona_id.strip()}), 200

    @app.put("/api/persona-bindings")
    async def _put_persona_binding() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        store = await _get_persona_store()
        try:
            binding = await store.set_binding(
                payload.get("scope"),  # type: ignore[arg-type]
                payload.get("target_id"),  # type: ignore[arg-type]
                payload.get("persona_id"),  # type: ignore[arg-type]
            )
        except PersonaNotFoundError as exc:
            return jsonify({"error": "Not Found", "detail": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": "Validation Error", "detail": str(exc)}), 422

        return jsonify({"binding": binding.to_dict()}), 200

    @app.delete("/api/persona-bindings/<scope>/<target_id>")
    async def _delete_persona_binding(
        scope: str,
        target_id: str,
    ) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        store = await _get_persona_store()
        try:
            deleted = await store.delete_binding(
                scope,  # type: ignore[arg-type]
                target_id,
            )
        except ValueError as exc:
            return jsonify({"error": "Validation Error", "detail": str(exc)}), 422
        if not deleted:
            return (
                jsonify(
                    {
                        "error": "Not Found",
                        "detail": "未找到对应的会话人格绑定。",
                    }
                ),
                404,
            )
        return (
            jsonify(
                {
                    "deleted": True,
                    "scope": scope,
                    "target_id": target_id,
                }
            ),
            200,
        )

    def _serialize_builtin_model_preset(cfg: AppConfig) -> dict[str, Any]:
        llm_cfg = cfg.llm
        return {
            "id": "default",
            "name": "全局默认（llm 配置）",
            "base_url": llm_cfg.base_url,
            "api_format": llm_cfg.api_format,
            "prompt_cache": llm_cfg.prompt_cache,
            "has_api_key": bool(llm_cfg.api_key.strip()),
            "model": llm_cfg.model,
            "fallback_model": llm_cfg.fallback_model,
            "default_effort": llm_cfg.default_effort,
            "high_effort": llm_cfg.high_effort,
            "temperature": llm_cfg.default_temperature,
            "max_tokens": llm_cfg.default_max_tokens,
            "timeout_sec": llm_cfg.timeout_sec,
        }

    def _serialize_model_preset(
        cfg: AppConfig,
        preset_id: str,
        preset: ModelPresetConfig,
    ) -> dict[str, Any]:
        _, resolved = cfg.llm.resolve_preset_by_id(preset_id)
        bound_sessions = sorted(
            sk
            for sk, pid in cfg.llm.session_preset_overrides.items()
            if pid == preset_id
        )
        has_own_key = bool(preset.api_key.strip())
        has_own_url = bool(preset.base_url.strip())
        has_own_model = bool(preset.model.strip())
        has_own_format = bool(preset.api_format)
        return {
            "id": preset_id,
            "name": preset.name,
            "base_url": preset.base_url,
            "effective_base_url": resolved.base_url,
            "inherits_base_url": not has_own_url,
            "api_format": preset.api_format,
            "effective_api_format": resolved.api_format,
            "inherits_api_format": not has_own_format,
            "api_key": SECRET_MASK if has_own_key else "",
            "has_api_key": has_own_key,
            "inherits_api_key": not has_own_key,
            "effective_has_api_key": bool(resolved.api_key.strip()),
            "model": preset.model,
            "effective_model": resolved.model,
            "inherits_model": not has_own_model,
            "fallback_model": preset.fallback_model,
            "default_effort": preset.default_effort,
            "high_effort": preset.high_effort,
            "effective_high_effort": resolved.high_effort,
            "temperature": preset.temperature,
            "max_tokens": preset.max_tokens,
            "timeout_sec": preset.timeout_sec,
            "effective_timeout_sec": resolved.timeout_sec,
            "bound_sessions": bound_sessions,
            "bound_count": len(bound_sessions),
        }

    def _coerce_preset_payload(
        payload: dict[str, Any],
        *,
        existing_api_key: str = "",
    ) -> dict[str, Any]:
        raw_key = payload.get("api_key", "")
        if raw_key is None:
            resolved_key = ""
        elif not isinstance(raw_key, str):
            raise ValueError("api_key 必须为字符串。")
        elif raw_key == SECRET_MASK:
            resolved_key = existing_api_key
        else:
            resolved_key = raw_key

        def _opt_num(key: str, kind: type[float] | type[int]) -> Any:
            val = payload.get(key)
            if val is None or val == "":
                return None
            if isinstance(val, bool):
                raise ValueError(f"{key} 必须为数字。")
            try:
                return kind(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} 数值格式无效。") from exc

        return {
            "name": str(payload.get("name") or ""),
            "base_url": str(payload.get("base_url") or ""),
            "api_format": str(payload.get("api_format") or "").strip(),
            "api_key": resolved_key,
            "model": str(payload.get("model") or ""),
            "fallback_model": str(payload.get("fallback_model") or ""),
            "default_effort": str(payload.get("default_effort") or ""),
            "high_effort": str(payload.get("high_effort") or ""),
            "temperature": _opt_num("temperature", float),
            "max_tokens": _opt_num("max_tokens", int),
            "timeout_sec": _opt_num("timeout_sec", float),
        }

    async def _load_config_strict_for_write() -> tuple[
        AppConfig | None, tuple[Response, int] | None
    ]:
        try:
            cfg = await asyncio.to_thread(load_config, resolved_config_path)
            return cfg, None
        except (ValidationError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, _json_err(
                422,
                "Config Invalid",
                f"当前 config.json 存在语法或校验错误，已拒绝写入以防数据丢失：{exc}",
            )
        except OSError as exc:
            return None, _json_err(500, "Read Error", f"无法读取配置文件：{exc}")

    async def _save_and_hot_reload_llm_config(cfg: AppConfig) -> tuple[bool, bool]:
        nonlocal runtime_baseline_cfg
        await asyncio.to_thread(save_config, cfg, resolved_config_path)
        restart_required = (
            False
            if runtime_baseline_cfg is None
            else config_change_requires_restart(runtime_baseline_cfg, cfg)
        )
        hot_reloaded = False
        if on_config_saved is not None:
            try:
                await on_config_saved(cfg)
            except Exception:
                logger.warning(
                    "Failed to hot-reload LLM presets configuration.",
                    exc_info=True,
                )
                hot_reloaded = False
                restart_required = True
            else:
                if runtime_baseline_cfg is not None:
                    runtime_baseline_cfg = _apply_hot_fields_to_baseline(
                        runtime_baseline_cfg, cfg
                    )
                hot_reloaded = not restart_required
        return hot_reloaded, restart_required

    async def _collect_model_preset_sessions(
        cfg: AppConfig,
    ) -> list[dict[str, Any]]:
        sessions_by_key: dict[str, dict[str, Any]] = {}
        bot_name = cfg.napcat.bot_name.strip() or "Spectra"
        try:
            msg_store = await _get_message_store()
            raw_sessions = await msg_store.list_chat_sessions(
                chat_type="all",
                q="",
                limit=200,
            )
        except Exception:
            raw_sessions = []

        for sess in raw_sessions:
            skey = str(sess.get("session_key") or "").strip()
            if not skey:
                continue
            is_grp = sess.get("chat_type") == "group"
            gid = str(sess.get("group_id") or "").strip() if is_grp else ""
            uid = str(sess.get("user_id") or "").strip() if not is_grp else ""
            sessions_by_key[skey] = {
                "session_key": skey,
                "chat_type": "group" if is_grp else "private",
                "group_id": gid or None,
                "user_id": uid or None,
                "last_sender_name": str(sess.get("last_sender_name") or "").strip(),
            }

        for skey in cfg.llm.session_preset_overrides:
            if skey in sessions_by_key:
                continue
            prefix, target = skey.split(":", 1)
            is_grp = prefix == "group"
            sessions_by_key[skey] = {
                "session_key": skey,
                "chat_type": "group" if is_grp else "private",
                "group_id": target if is_grp else None,
                "user_id": target if not is_grp else None,
                "last_sender_name": "",
            }

        ordered = list(sessions_by_key.values())

        async def _resolve_label(item: dict[str, Any]) -> str:
            is_grp = item["chat_type"] == "group"
            tid = str(item.get("group_id" if is_grp else "user_id") or "")
            fn = getattr(
                adapter,
                "get_group_name" if is_grp else "get_user_nickname",
                None,
            )
            if adapter is not None and tid and callable(fn):
                try:
                    name = await asyncio.wait_for(fn(tid), timeout=1.0)
                    if isinstance(name, str) and name.strip():
                        return name.strip()
                except Exception:
                    pass
            if is_grp:
                return f"群 {tid}" if tid else item["session_key"]
            last = str(item.get("last_sender_name") or "").strip()
            return last if (last and last != bot_name) else (tid or item["session_key"])

        labels = await asyncio.gather(*(_resolve_label(item) for item in ordered))
        result: list[dict[str, Any]] = []
        for item, display_name in zip(ordered, labels, strict=True):
            skey = item["session_key"]
            result.append(
                {
                    "session_key": skey,
                    "chat_type": item["chat_type"],
                    "group_id": item["group_id"],
                    "user_id": item["user_id"],
                    "display_name": display_name,
                    "preset_id": cfg.llm.session_preset_overrides.get(skey, ""),
                }
            )
        return result

    @app.get("/api/model-presets")
    async def _list_model_presets() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        cfg = await asyncio.to_thread(_load_standalone_app_config, resolved_config_path)
        available_sessions = await _collect_model_preset_sessions(cfg)
        presets = [
            _serialize_model_preset(cfg, pid, preset)
            for pid, preset in cfg.llm.presets.items()
        ]
        return (
            jsonify(
                {
                    "builtin_default": _serialize_builtin_model_preset(cfg),
                    "presets": presets,
                    "default_preset_id": cfg.llm.default_preset_id,
                    "session_preset_overrides": dict(cfg.llm.session_preset_overrides),
                    "available_sessions": available_sessions,
                }
            ),
            200,
        )

    @app.post("/api/model-presets")
    async def _create_model_preset() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        try:
            preset_id = normalize_preset_id(str(payload.get("id") or ""))
            preset_data = _coerce_preset_payload(payload, existing_api_key="")
            preset_cfg = ModelPresetConfig.model_validate(preset_data)
        except ValidationError as exc:
            return (
                jsonify(
                    {
                        "error": "Validation Error",
                        "detail": exc.errors()[0].get("msg", str(exc)),
                        "errors": _serialize_validation_errors(exc),
                    }
                ),
                422,
            )
        except ValueError as exc:
            return jsonify({"error": "Validation Error", "detail": str(exc)}), 422

        async with write_lock:
            cfg, load_err = await _load_config_strict_for_write()
            if load_err is not None or cfg is None:
                assert load_err is not None
                return load_err
            if preset_id in cfg.llm.presets:
                return (
                    jsonify(
                        {
                            "error": "Conflict",
                            "detail": f"模型预设「{preset_id}」已存在。",
                        }
                    ),
                    409,
                )
            cfg.llm.presets[preset_id] = preset_cfg
            try:
                hot_reloaded, restart_required = await _save_and_hot_reload_llm_config(
                    cfg
                )
            except OSError as exc:
                return _json_err(500, "Write Error", f"无法保存配置文件：{exc}")

        return (
            jsonify(
                {
                    "preset": _serialize_model_preset(cfg, preset_id, preset_cfg),
                    "default_preset_id": cfg.llm.default_preset_id,
                    "session_preset_overrides": dict(cfg.llm.session_preset_overrides),
                    "hot_reloaded": hot_reloaded,
                    "restart_required": restart_required,
                }
            ),
            201,
        )

    @app.put("/api/model-presets/<preset_id>")
    async def _update_model_preset(preset_id: str) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        try:
            pid = normalize_preset_id(preset_id)
        except ValueError as exc:
            return jsonify({"error": "Validation Error", "detail": str(exc)}), 422

        async with write_lock:
            cfg, load_err = await _load_config_strict_for_write()
            if load_err is not None or cfg is None:
                assert load_err is not None
                return load_err
            existing = cfg.llm.presets.get(pid)
            if existing is None:
                return _json_err(404, "Not Found", f"模型预设「{pid}」不存在。")
            try:
                preset_data = _coerce_preset_payload(
                    payload, existing_api_key=existing.api_key
                )
                preset_cfg = ModelPresetConfig.model_validate(preset_data)
            except ValidationError as exc:
                return (
                    jsonify(
                        {
                            "error": "Validation Error",
                            "detail": exc.errors()[0].get("msg", str(exc)),
                            "errors": _serialize_validation_errors(exc),
                        }
                    ),
                    422,
                )
            except ValueError as exc:
                return jsonify({"error": "Validation Error", "detail": str(exc)}), 422

            cfg.llm.presets[pid] = preset_cfg
            try:
                hot_reloaded, restart_required = await _save_and_hot_reload_llm_config(
                    cfg
                )
            except OSError as exc:
                return _json_err(500, "Write Error", f"无法保存配置文件：{exc}")

        return (
            jsonify(
                {
                    "preset": _serialize_model_preset(cfg, pid, preset_cfg),
                    "default_preset_id": cfg.llm.default_preset_id,
                    "session_preset_overrides": dict(cfg.llm.session_preset_overrides),
                    "hot_reloaded": hot_reloaded,
                    "restart_required": restart_required,
                }
            ),
            200,
        )

    @app.delete("/api/model-presets/<preset_id>")
    async def _delete_model_preset(preset_id: str) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        if preset_id.strip().lower() == "default":
            return _json_err(
                400, "Bad Request", "系统内置全局默认（default）不可删除。"
            )
        try:
            pid = normalize_preset_id(preset_id)
        except ValueError as exc:
            return jsonify({"error": "Validation Error", "detail": str(exc)}), 422

        async with write_lock:
            cfg, load_err = await _load_config_strict_for_write()
            if load_err is not None or cfg is None:
                assert load_err is not None
                return load_err
            if pid not in cfg.llm.presets:
                return _json_err(404, "Not Found", f"模型预设「{pid}」不存在。")
            del cfg.llm.presets[pid]
            if cfg.llm.default_preset_id == pid:
                cfg.llm.default_preset_id = ""
            cleared_bindings = [
                sk
                for sk, target_pid in list(cfg.llm.session_preset_overrides.items())
                if target_pid == pid
            ]
            for sk in cleared_bindings:
                cfg.llm.session_preset_overrides.pop(sk, None)
            try:
                hot_reloaded, restart_required = await _save_and_hot_reload_llm_config(
                    cfg
                )
            except OSError as exc:
                return _json_err(500, "Write Error", f"无法保存配置文件：{exc}")

        return (
            jsonify(
                {
                    "deleted": True,
                    "preset_id": pid,
                    "default_preset_id": cfg.llm.default_preset_id,
                    "session_preset_overrides": dict(cfg.llm.session_preset_overrides),
                    "cleared_bindings": cleared_bindings,
                    "hot_reloaded": hot_reloaded,
                    "restart_required": restart_required,
                }
            ),
            200,
        )

    @app.post("/api/model-presets/default")
    async def _set_default_model_preset() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        raw_pid = payload.get("preset_id", "")
        if raw_pid is None:
            raw_pid = ""
        if not isinstance(raw_pid, str):
            return _json_err(422, "Validation Error", "preset_id 必须为字符串。")
        cleaned = raw_pid.strip()
        target_pid = ""
        if cleaned and cleaned.lower() != "default":
            try:
                target_pid = normalize_preset_id(cleaned)
            except ValueError as exc:
                return _json_err(422, "Validation Error", str(exc))

        async with write_lock:
            cfg, load_err = await _load_config_strict_for_write()
            if load_err is not None or cfg is None:
                assert load_err is not None
                return load_err
            if target_pid and target_pid not in cfg.llm.presets:
                return _json_err(404, "Not Found", f"模型预设「{target_pid}」不存在。")
            cfg.llm.default_preset_id = target_pid
            try:
                hot_reloaded, restart_required = await _save_and_hot_reload_llm_config(
                    cfg
                )
            except OSError as exc:
                return _json_err(500, "Write Error", f"无法保存配置文件：{exc}")

        return (
            jsonify(
                {
                    "default_preset_id": cfg.llm.default_preset_id,
                    "hot_reloaded": hot_reloaded,
                    "restart_required": restart_required,
                }
            ),
            200,
        )

    @app.post("/api/model-presets/binding")
    async def _set_model_preset_binding() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        try:
            norm_sk = normalize_preset_session_key(payload.get("session_key"))  # type: ignore[arg-type]
        except ValueError as exc:
            return _json_err(422, "Validation Error", str(exc))

        raw_pid = payload.get("preset_id", "")
        if raw_pid is None:
            raw_pid = ""
        if not isinstance(raw_pid, str):
            return _json_err(422, "Validation Error", "preset_id 必须为字符串。")
        cleaned = raw_pid.strip()
        target_pid = ""
        if cleaned and cleaned.lower() != "default":
            try:
                target_pid = normalize_preset_id(cleaned)
            except ValueError as exc:
                return _json_err(422, "Validation Error", str(exc))

        async with write_lock:
            cfg, load_err = await _load_config_strict_for_write()
            if load_err is not None or cfg is None:
                assert load_err is not None
                return load_err
            if target_pid:
                if target_pid not in cfg.llm.presets:
                    return _json_err(
                        404, "Not Found", f"模型预设「{target_pid}」不存在。"
                    )
                cfg.llm.session_preset_overrides[norm_sk] = target_pid
            else:
                cfg.llm.session_preset_overrides.pop(norm_sk, None)
            try:
                hot_reloaded, restart_required = await _save_and_hot_reload_llm_config(
                    cfg
                )
            except OSError as exc:
                return _json_err(500, "Write Error", f"无法保存配置文件：{exc}")

        return (
            jsonify(
                {
                    "session_key": norm_sk,
                    "preset_id": cfg.llm.session_preset_overrides.get(norm_sk, ""),
                    "session_preset_overrides": dict(cfg.llm.session_preset_overrides),
                    "hot_reloaded": hot_reloaded,
                    "restart_required": restart_required,
                }
            ),
            200,
        )

    @app.post("/api/model-presets/<preset_id>/test")
    async def _test_model_preset(preset_id: str) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied

        cfg = await asyncio.to_thread(_load_standalone_app_config, resolved_config_path)
        try:
            resolved_id, resolved_llm = cfg.llm.resolve_preset_by_id(preset_id)
        except KeyError as exc:
            return _json_err(404, "Not Found", str(exc))
        except ValueError as exc:
            return _json_err(422, "Validation Error", str(exc))

        test_cfg = resolved_llm.model_copy(
            update={
                "max_retries": 1,
                "timeout_sec": min(float(resolved_llm.timeout_sec), 25.0),
            }
        )
        mc_store = await _get_model_call_store()
        u_store = await _get_usage_store()
        client = LLMClient(test_cfg, usage_callback=u_store.record_safe)
        started = time.monotonic()
        is_anthropic = test_cfg.api_format == "anthropic"
        text_max_tokens = 64 if is_anthropic else 8
        tools_max_tokens = 64 if is_anthropic else 16
        dummy_tool = ToolSpec(
            name="ping_check",
            description="No-op connectivity probe",
            parameters={"type": "object", "properties": {}},
            handler=lambda: "ok",
        )
        try:
            with _scoped_model_call(
                mc_store,
                trace_id=f"preset_test:{resolved_id}:{uuid4().hex[:8]}",
                session_key=f"preset:{resolved_id}",
            ):
                resp = await client.complete(
                    [{"role": "user", "content": "Reply with OK"}],
                    effort="default",
                    max_tokens=text_max_tokens,
                    scene="preset_test",
                    role_label="preset_test",
                )
                tools_ok = False
                tools_error = ""
                tools_hint = ""
                try:
                    await client.complete(
                        [{"role": "user", "content": "Reply with OK"}],
                        effort="default",
                        reasoning_effort_override="none" if is_anthropic else "",
                        tools=[dummy_tool],
                        max_tokens=tools_max_tokens,
                        scene="preset_test",
                        role_label="preset_test:tools",
                    )
                    tools_ok = True
                except Exception as tool_exc:
                    tools_err_raw = redact_secrets(str(tool_exc))
                    if test_cfg.api_key.strip():
                        tools_err_raw = tools_err_raw.replace(
                            test_cfg.api_key.strip(), SECRET_MASK
                        )
                    tools_error = tools_err_raw
                    low_err = tools_err_raw.lower()
                    if test_cfg.api_format == "openai" and (
                        "input tag 'function'" in low_err
                        or (
                            "tool_choice" in low_err
                            and "input should be an object" in low_err
                        )
                    ):
                        tools_hint = (
                            "检测到该接口在 OpenAI 协议下拒绝 function 工具格式，"
                            "建议将该预设的接口协议切换为"
                            "「Anthropic 原生 (/v1/messages)」后重试。"
                        )
            latency_ms = round(max(0.0, (time.monotonic() - started) * 1000.0), 1)
            return (
                jsonify(
                    {
                        "ok": True,
                        "preset_id": resolved_id,
                        "model": resp.model or test_cfg.model,
                        "api_format": test_cfg.api_format,
                        "base_url": test_cfg.base_url,
                        "latency_ms": latency_ms,
                        "reply_preview": str(resp.content or "").strip()[:80],
                        "error": "",
                        "tools_ok": tools_ok,
                        "tools_error": tools_error,
                        "tools_hint": tools_hint,
                    }
                ),
                200,
            )
        except Exception as exc:
            latency_ms = round(max(0.0, (time.monotonic() - started) * 1000.0), 1)
            err_text = redact_secrets(str(exc))
            if test_cfg.api_key.strip():
                err_text = err_text.replace(test_cfg.api_key.strip(), SECRET_MASK)
            return (
                jsonify(
                    {
                        "ok": False,
                        "preset_id": resolved_id,
                        "model": test_cfg.model,
                        "api_format": test_cfg.api_format,
                        "base_url": test_cfg.base_url,
                        "latency_ms": latency_ms,
                        "reply_preview": "",
                        "error": err_text,
                        "tools_ok": False,
                        "tools_error": "",
                        "tools_hint": "",
                    }
                ),
                200,
            )
        finally:
            await client.close()

    @app.get("/api/stickers")
    async def _list_stickers() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        category = request.args.get("category", "").strip()
        source = request.args.get("source", "").strip()
        if source.lower() == "all":
            source = ""
        q = request.args.get("q", "").strip()
        inc_raw = request.args.get("include_disabled", "true").strip().lower()
        include_disabled = inc_raw not in {"false", "0", "no"}
        store = (
            replay_handle.sticker_store
            if replay_handle is not None
            else await _get_sticker_store()
        )
        import_job_snap = dict(import_job)
        records = await store.list_stickers(
            category=category or None,
            source=source or None,
            query=q,
            include_disabled=include_disabled,
        )
        if category or source or q or not include_disabled:
            all_records = await store.list_stickers(include_disabled=True)
        else:
            all_records = records
        categories = sorted({r.category for r in all_records if r.category})
        latest_cfg: AppConfig | None = None
        if replay_handle is None:
            try:
                latest_cfg = await asyncio.to_thread(
                    _load_standalone_app_config, resolved_config_path
                )
            except Exception:
                latest_cfg = None
        vision_available = (
            False
            if replay_handle is not None
            else _is_sticker_vision_available(store, latest_cfg)
        )
        daily_used = await store.count_auto_collected_today()
        daily_limit = (
            int(latest_cfg.stickers.auto_collect_daily_limit)
            if latest_cfg is not None
            else int(store._config.auto_collect_daily_limit)
        )
        popular_enabled = (
            bool(latest_cfg.stickers.auto_collect_popular_enabled)
            if latest_cfg is not None
            else bool(store._config.auto_collect_popular_enabled)
        )
        obs_counts = await store.get_observation_counts_for_shas(
            [r.sha256 for r in records]
        )
        hot_observations_count = await store.count_hot_observations()
        return (
            jsonify(
                {
                    "stickers": [
                        _serialize_sticker(r, obs_counts=obs_counts) for r in records
                    ],
                    "categories": categories,
                    "import_job": import_job_snap,
                    "vision_available": vision_available,
                    "auto_collect_daily_used": daily_used,
                    "auto_collect_daily_limit": daily_limit,
                    "auto_collect_popular_enabled": popular_enabled,
                    "hot_observations_count": hot_observations_count,
                }
            ),
            200,
        )

    @app.get("/api/stickers/hot")
    async def _list_hot_stickers() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err

        group_id = request.args.get("group_id", "").strip()
        status_filter = request.args.get("status", "all").strip().lower() or "all"
        if status_filter not in {"all", "observing", "collected", "rejected"}:
            status_filter = "all"
        sort_by = request.args.get("sort", "seen").strip().lower() or "seen"
        if sort_by not in {"seen", "speakers", "recent"}:
            sort_by = "seen"
        try:
            limit = int(request.args.get("limit", "100").strip() or "100")
        except ValueError:
            limit = 100
        limit = max(1, min(500, limit))

        store = (
            replay_handle.sticker_store
            if replay_handle is not None
            else await _get_sticker_store()
        )
        items, total_count, raw_group_ids = await store.list_hot_observations(
            group_id=group_id or None,
            status=status_filter,
            sort=sort_by,
            limit=limit,
        )

        available_shas: set[str] = set()
        if (
            replay_handle is not None
            and replay_handle.dataset_media_cache_dir is not None
        ):
            available_shas |= await asyncio.to_thread(
                _scan_media_cache_shas_sync, replay_handle.dataset_media_cache_dir
            )
        live_cache_dir = await _resolve_media_cache_dir()
        if live_cache_dir is not None:
            available_shas |= await asyncio.to_thread(
                _scan_media_cache_shas_sync, live_cache_dir
            )

        all_gids: set[str] = set(raw_group_ids)
        for item in items:
            for grp in item.get("groups") or ():
                gid_str = str(grp.get("group_id") or "").strip()
                if gid_str:
                    all_gids.add(gid_str)
        group_name_map: dict[str, str] = {}
        for gid_str in sorted(all_gids):
            group_name_map[gid_str] = await _resolve_group_display_name(
                gid_str, replay_handle=replay_handle
            )

        enriched_items: list[dict[str, Any]] = []
        for item in items:
            sha = str(item["sha256"])
            sid = item.get("sticker_id")
            groups_out = [
                {
                    **g,
                    "group_name": group_name_map.get(str(g["group_id"]), ""),
                }
                for g in (item.get("groups") or ())
            ]
            enriched_items.append(
                {
                    **item,
                    "groups": groups_out,
                    "media_available": sha in available_shas,
                    "preview_url": f"/api/media/{sha}",
                    "sticker_preview_url": (
                        f"/api/stickers/{int(sid)}/image?preview=1"
                        if sid is not None
                        else None
                    ),
                }
            )

        latest_cfg: AppConfig | None = None
        if replay_handle is None:
            try:
                latest_cfg = await asyncio.to_thread(
                    _load_standalone_app_config, resolved_config_path
                )
            except Exception:
                latest_cfg = None
        popular_enabled = (
            bool(latest_cfg.stickers.auto_collect_popular_enabled)
            if latest_cfg is not None
            else bool(store._config.auto_collect_popular_enabled)
        )
        vision_enabled = (
            bool(latest_cfg.vision.enabled) if latest_cfg is not None else True
        )
        available_groups = [
            {
                "group_id": gid_str,
                "group_name": group_name_map.get(gid_str, ""),
            }
            for gid_str in raw_group_ids
        ]
        resp_body: dict[str, Any] = {
            "items": enriched_items,
            "total_count": total_count,
            "available_groups": available_groups,
            "popular_enabled": popular_enabled,
            "vision_enabled": vision_enabled,
        }
        if replay_handle is not None:
            resp_body["read_only"] = True
            resp_body["run_id"] = replay_handle.run_id
        return jsonify(resp_body), 200

    @app.post("/api/stickers/hot/<sha256>/collect")
    async def _collect_hot_sticker(sha256: str) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        sha = normalize_identity_sha256(sha256)
        if sha is None:
            return _json_err(
                400,
                "Bad Request",
                "无效的媒体哈希，必须为 64 位十六进制 SHA-256。",
            )

        cache_dir = await _resolve_media_cache_dir()
        found = await asyncio.to_thread(find_cached_media_file, cache_dir, sha)
        if found is None:
            return _json_err(
                404,
                "Not Found",
                "原图缓存已过期，下次群里再出现会自动恢复",
            )
        try:
            raw_bytes = await asyncio.to_thread(found[0].read_bytes)
        except OSError:
            return _json_err(
                404,
                "Not Found",
                "原图缓存已过期，下次群里再出现会自动恢复",
            )
        if not raw_bytes:
            return _json_err(
                404,
                "Not Found",
                "原图缓存已过期，下次群里再出现会自动恢复",
            )

        store = await _get_sticker_store()
        caption = ""
        ocr_text = ""
        if await store._has_image_cache():
            try:
                ic_row = await store._db.fetchone(
                    "SELECT caption, ocr_text FROM image_cache WHERE sha256 = ?",
                    (sha,),
                )
                if ic_row is not None:
                    caption = str(ic_row["caption"] or "").strip()
                    ocr_text = str(ic_row["ocr_text"] or "").strip()
            except Exception:
                caption, ocr_text = "", ""

        hint_parts = [p for p in (caption, ocr_text) if p]
        hint = " / ".join(dict.fromkeys(hint_parts))

        latest_cfg: AppConfig | None = None
        try:
            latest_cfg = await asyncio.to_thread(
                _load_standalone_app_config, resolved_config_path
            )
        except Exception:
            latest_cfg = None
        auto_scope = (
            latest_cfg.stickers.auto_collect_scope
            if latest_cfg is not None
            else store._config.auto_collect_scope
        )
        payload = await request.get_json(silent=True)
        req_gid = (
            str(payload.get("group_id") or "").strip()
            if isinstance(payload, dict)
            else ""
        )
        scope = f"group:{req_gid}" if (auto_scope == "group" and req_gid) else "global"

        mc_store = await _get_model_call_store()
        u_store = await _get_usage_store()
        _ensure_client_usage_callback(getattr(store, "_captioner", None), u_store)
        _ensure_client_usage_callback(
            getattr(store, "_embedding_client", None), u_store
        )
        with _scoped_model_call(
            mc_store,
            trace_id=f"sticker_hot:{sha[:8]}",
            session_key=scope,
            persona_id="",
        ):
            rec, status = await store.add_sticker_bytes(
                raw_bytes,
                scope=scope,
                source="manual",
                ocr_text=ocr_text or None,
                hint=hint,
                use_vlm=True,
                trusted=True,
                enabled=True,
                identity_sha256=sha,
            )
        if status == "skipped":
            existing = await store.get_sticker_by_sha256(
                sha, scope=scope
            ) or await store.get_sticker_by_sha256(sha)
            if existing is None:
                try:
                    _mime, _ext, is_anim, dup_dhash = await asyncio.to_thread(
                        _inspect_image_sync, raw_bytes
                    )
                    if not is_anim and dup_dhash:
                        existing = await store.find_sticker_by_dhash(
                            dup_dhash, scope=scope
                        ) or await store.find_sticker_by_dhash(dup_dhash)
                except Exception:
                    existing = None
            await store.mark_observation_promoted_all(sha)
            all_records = await store.list_stickers(include_disabled=True)
            categories = sorted({r.category for r in all_records if r.category})
            obs_counts = (
                await store.get_observation_counts_for_shas([existing.sha256])
                if existing is not None
                else {}
            )
            return (
                jsonify(
                    {
                        "ok": True,
                        "status": "already_exists",
                        "sticker": (
                            _serialize_sticker(existing, obs_counts=obs_counts)
                            if existing is not None
                            else None
                        ),
                        "categories": categories,
                    }
                ),
                200,
            )
        if status != "added" or rec is None:
            return _json_err(
                400,
                "Bad Request",
                f"收入表情包库失败（{status}）。",
            )

        await store.mark_observation_promoted_all(sha)
        try:
            store.start_prewarm_task()
        except Exception:
            pass
        all_records = await store.list_stickers(include_disabled=True)
        categories = sorted({r.category for r in all_records if r.category})
        obs_counts = await store.get_observation_counts_for_shas([rec.sha256])
        return (
            jsonify(
                {
                    "ok": True,
                    "status": "added",
                    "sticker": _serialize_sticker(rec, obs_counts=obs_counts),
                    "categories": categories,
                }
            ),
            200,
        )

    @app.post("/api/stickers/hot/<sha256>/reject")
    async def _reject_hot_sticker(sha256: str) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        sha = normalize_identity_sha256(sha256)
        if sha is None:
            return _json_err(
                400,
                "Bad Request",
                "无效的媒体哈希，必须为 64 位十六进制 SHA-256。",
            )

        dhash = ""
        cache_dir = await _resolve_media_cache_dir()
        found = await asyncio.to_thread(find_cached_media_file, cache_dir, sha)
        if found is not None:
            try:
                raw_bytes = await asyncio.to_thread(found[0].read_bytes)
                if raw_bytes:
                    _mime, _ext, _is_anim, dhash = await asyncio.to_thread(
                        _inspect_image_sync, raw_bytes
                    )
            except Exception:
                dhash = ""

        store = await _get_sticker_store()
        await store.record_rejected_candidate(
            sha,
            dhash=dhash,
            reason="manual_blacklist",
            expires_at=0,
        )
        return (
            jsonify(
                {
                    "ok": True,
                    "sha256": sha,
                    "status": "rejected",
                    "reject_reason": "manual_blacklist",
                    "reject_expires_at": 0,
                }
            ),
            200,
        )

    @app.delete("/api/stickers/rejected/<sha256>")
    async def _unreject_sticker(sha256: str) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        sha = normalize_identity_sha256(sha256)
        if sha is None:
            return _json_err(
                400,
                "Bad Request",
                "无效的媒体哈希，必须为 64 位十六进制 SHA-256。",
            )
        store = await _get_sticker_store()
        removed = await store.unreject_candidate(sha)
        return (
            jsonify(
                {
                    "ok": True,
                    "sha256": sha,
                    "removed": bool(removed),
                }
            ),
            200,
        )

    @app.get("/api/stickers/<int:sticker_id>/image")
    async def _get_sticker_image(sticker_id: int) -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        store = (
            replay_handle.sticker_store
            if replay_handle is not None
            else await _get_sticker_store()
        )
        rec = await store.get_sticker(sticker_id)
        if rec is None:
            return (
                jsonify(
                    {"error": "Not Found", "detail": f"表情包 #{sticker_id} 不存在。"}
                ),
                404,
            )
        mime_type = (rec.mime_type or "").split(";", 1)[0].strip().lower()
        if mime_type not in _SAFE_RASTER_IMAGE_MIMES:
            return (
                jsonify(
                    {
                        "error": "Unsupported Media Type",
                        "detail": "表情包图片 MIME 类型不受支持。",
                    }
                ),
                415,
            )

        preview_raw = request.args.get("preview", "").strip().lower()
        use_preview = preview_raw in {"1", "true", "yes"}
        v_token = request.args.get("v", "").strip()
        image_v = _sticker_image_version(rec)
        if_none_match = request.headers.get("If-None-Match")

        fallback_dir = getattr(getattr(store, "_config", None), "storage_dir", None)
        if fallback_dir is None:
            cfg = await asyncio.to_thread(
                _load_standalone_app_config, resolved_config_path
            )
            fallback_dir = cfg.stickers.storage_dir
        fallback_dir = _resolve_relative_path(
            Path(fallback_dir), resolved_config_path.parent
        )

        def _make_headers(etag_val: str, cache_ctrl: str) -> dict[str, str]:
            return {
                "ETag": etag_val,
                "Cache-Control": cache_ctrl,
                "Content-Security-Policy": _SANDBOX_MEDIA_CSP,
                "X-Content-Type-Options": "nosniff",
            }

        def _build_etag(seed: str) -> str:
            return f'"{hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]}"'

        immutable_or_day = (
            "private, max-age=31536000, immutable"
            if (v_token and v_token == image_v)
            else "private, max-age=86400"
        )

        if use_preview:
            preview_etag = _build_etag(
                f"{rec.sha256 or rec.id}:preview:v{PREVIEW_VERSION}:image/webp"
            )
            thumb_file = sticker_preview_path(fallback_dir, rec.sha256)
            if (
                thumb_file is not None
                and _if_none_match_matches(if_none_match, preview_etag)
                and await asyncio.to_thread(thumb_file.is_file)
            ):
                return Response(
                    b"",
                    status=304,
                    headers=_make_headers(preview_etag, immutable_or_day),
                )

            resolved_path = await asyncio.to_thread(
                _resolve_sticker_file_path, Path(rec.file_path), fallback_dir
            )
            if resolved_path is None:
                return (
                    jsonify(
                        {
                            "error": "Not Found",
                            "detail": "表情包图片文件不存在或无法读取。",
                        }
                    ),
                    404,
                )
            preview_res = await asyncio.to_thread(
                get_or_create_sticker_preview_ex_sync,
                resolved_path,
                fallback_dir,
                rec.sha256,
                mime_type,
            )
            if preview_res is None:
                return (
                    jsonify(
                        {
                            "error": "Not Found",
                            "detail": "表情包图片文件不存在或无法读取。",
                        }
                    ),
                    404,
                )
            out_bytes, out_mime, is_preview = preview_res
            if is_preview:
                etag = _build_etag(
                    f"{rec.sha256 or rec.id}:preview:v{PREVIEW_VERSION}:{out_mime}"
                )
                resp_headers = _make_headers(etag, immutable_or_day)
                if _if_none_match_matches(if_none_match, etag):
                    return Response(b"", status=304, headers=resp_headers)
            else:
                # Transcoding failed and fell back to original bytes: never
                # emit preview ETag or long-term immutable caching.
                etag = _build_etag(f"{rec.sha256 or rec.id}:fallback:{out_mime}")
                resp_headers = _make_headers(etag, "private, no-cache")
        else:
            orig_etag = _build_etag(f"{rec.sha256 or rec.id}:orig:{mime_type}")
            resp_headers = _make_headers(orig_etag, immutable_or_day)
            if _if_none_match_matches(if_none_match, orig_etag):
                return Response(b"", status=304, headers=resp_headers)
            raw_bytes = await asyncio.to_thread(
                _read_sticker_bytes, Path(rec.file_path), fallback_dir
            )
            if raw_bytes is None:
                return (
                    jsonify(
                        {
                            "error": "Not Found",
                            "detail": "表情包图片文件不存在或无法读取。",
                        }
                    ),
                    404,
                )
            out_bytes, out_mime = raw_bytes, mime_type

        return Response(
            out_bytes,
            status=200,
            content_type=out_mime,
            headers=resp_headers,
        )

    def _llm_config_signature(cfg: LLMConfig) -> tuple[Any, ...]:
        return (
            cfg.api_key.strip(),
            cfg.base_url.strip().rstrip("/"),
            cfg.api_format,
            bool(cfg.prompt_cache),
            cfg.model.strip(),
            cfg.fallback_model.strip(),
            float(cfg.timeout_sec),
            getattr(cfg, "api_mode", ""),
            tuple(
                sorted(
                    (k.lower(), v)
                    for k, v in (getattr(cfg, "custom_headers", {}) or {}).items()
                )
            ),
            json.dumps(
                getattr(cfg, "extra_body", {}) or {},
                sort_keys=True,
                ensure_ascii=False,
            ),
        )

    def _vision_config_signature(cfg: VisionConfig) -> tuple[Any, ...]:
        return (
            bool(cfg.enabled),
            cfg.api_key.strip(),
            cfg.base_url.strip().rstrip("/"),
            cfg.model.strip(),
            float(cfg.timeout_sec),
            int(cfg.max_size),
            cfg.reasoning_effort.strip(),
            tuple(
                sorted(
                    (k.lower(), v)
                    for k, v in (getattr(cfg, "custom_headers", {}) or {}).items()
                )
            ),
            json.dumps(
                getattr(cfg, "extra_body", {}) or {},
                sort_keys=True,
                ensure_ascii=False,
            ),
        )

    def _is_captioner_usable(captioner: ImageCaptioner | None) -> bool:
        if captioner is None:
            return False
        cfg = getattr(captioner, "_config", None)
        if cfg is not None:
            if not bool(getattr(cfg, "enabled", True)):
                return False
            api_key = getattr(cfg, "api_key", None)
            if api_key is not None and not str(api_key).strip():
                return False
        return True

    def _is_sticker_vision_available(
        store: StickerStore, latest_cfg: AppConfig | None
    ) -> bool:
        candidate = (
            captioner_getter()
            if captioner_getter is not None
            else (getattr(store, "_captioner", None) or owned_captioner)
        )
        if latest_cfg is not None:
            if runtime_baseline_cfg is not None and _vision_config_signature(
                latest_cfg.vision
            ) != _vision_config_signature(runtime_baseline_cfg.vision):
                return bool(
                    latest_cfg.vision.enabled and latest_cfg.vision.api_key.strip()
                )
            if runtime_baseline_cfg is None:
                cand_cfg = getattr(candidate, "_config", None)
                if (
                    isinstance(cand_cfg, VisionConfig)
                    and _vision_config_signature(cand_cfg)
                    != _vision_config_signature(latest_cfg.vision)
                    and (
                        not latest_cfg.vision.enabled
                        or bool(latest_cfg.vision.api_key.strip())
                    )
                ):
                    return bool(
                        latest_cfg.vision.enabled and latest_cfg.vision.api_key.strip()
                    )
        if _is_captioner_usable(candidate):
            return True
        if latest_cfg is not None:
            return bool(latest_cfg.vision.enabled and latest_cfg.vision.api_key.strip())
        return False

    def _resolve_live_llm_client(
        latest_cfg: AppConfig | None,
        u_store: UsageStore,
    ) -> tuple[LLMClient | None, LLMClient | None]:
        """Return ``(active_llm, temp_llm_to_close)`` with hot-config safety."""
        candidate = llm_client_getter() if llm_client_getter is not None else llm_client
        llm_cfg_changed = (
            runtime_baseline_cfg is not None
            and latest_cfg is not None
            and _llm_config_signature(latest_cfg.llm)
            != _llm_config_signature(runtime_baseline_cfg.llm)
        )
        if candidate is not None:
            cand_cfg = getattr(candidate, "_config", None)
            baseline_missing_override = (
                runtime_baseline_cfg is None
                and latest_cfg is not None
                and isinstance(cand_cfg, LLMConfig)
                and bool(latest_cfg.llm.api_key.strip())
                and _llm_config_signature(cand_cfg)
                != _llm_config_signature(latest_cfg.llm)
            )
            if (
                (llm_cfg_changed or baseline_missing_override)
                and isinstance(cand_cfg, LLMConfig)
                and latest_cfg is not None
            ):
                if _llm_config_signature(cand_cfg) == _llm_config_signature(
                    latest_cfg.llm
                ):
                    _ensure_client_usage_callback(candidate, u_store)
                    return candidate, None
                # Saved config changed after startup and candidate is stale:
                # do not reuse the stale client.
                candidate = None
            else:
                _ensure_client_usage_callback(candidate, u_store)
                return candidate, None

        if latest_cfg is None or not latest_cfg.llm.api_key.strip():
            return None, None
        temp = LLMClient(latest_cfg.llm, usage_callback=u_store.record)
        return temp, temp

    async def _resolve_live_captioner(
        store: StickerStore,
        latest_cfg: AppConfig | None,
        u_store: UsageStore,
    ) -> tuple[ImageCaptioner | None, ImageCaptioner | None]:
        """Return ``(active_captioner, temp_captioner)`` with hot-config safety."""
        candidate = (
            captioner_getter()
            if captioner_getter is not None
            else (getattr(store, "_captioner", None) or owned_captioner)
        )
        vision_cfg_changed = (
            runtime_baseline_cfg is not None
            and latest_cfg is not None
            and _vision_config_signature(latest_cfg.vision)
            != _vision_config_signature(runtime_baseline_cfg.vision)
        )
        if candidate is not None:
            cand_cfg = getattr(candidate, "_config", None)
            baseline_missing_override = (
                runtime_baseline_cfg is None
                and latest_cfg is not None
                and isinstance(cand_cfg, VisionConfig)
                and _vision_config_signature(cand_cfg)
                != _vision_config_signature(latest_cfg.vision)
                and (
                    not latest_cfg.vision.enabled
                    or bool(latest_cfg.vision.api_key.strip())
                )
            )
            if (
                (vision_cfg_changed or baseline_missing_override)
                and isinstance(cand_cfg, VisionConfig)
                and latest_cfg is not None
            ):
                if _vision_config_signature(cand_cfg) == _vision_config_signature(
                    latest_cfg.vision
                ):
                    _ensure_client_usage_callback(candidate, u_store)
                    return candidate, None
                candidate = None
            else:
                _ensure_client_usage_callback(candidate, u_store)
                return candidate, None

        if (
            latest_cfg is not None
            and latest_cfg.vision.enabled
            and latest_cfg.vision.api_key.strip()
        ):
            db = getattr(store, "_db", None)
            if db is not None:
                temp_cap = ImageCaptioner(
                    db, latest_cfg.vision, usage_callback=u_store.record
                )
                await temp_cap.init()
                return temp_cap, temp_cap
        return None, None

    def _ensure_client_usage_callback(client: Any, u_store: UsageStore) -> None:
        if (
            client is not None
            and getattr(client, "_usage_callback", None) is None
            and callable(getattr(client, "set_usage_callback", None))
        ):
            cb = u_store.record
            client.set_usage_callback(cb)
            installed_usage_callbacks.append((client, cb))

    def _is_sticker_embedding_pending(store: StickerStore, rec: StickerRecord) -> bool:
        if not build_sticker_retrieval_text(rec):
            return False
        if rec.embedding is None or (rec.embedding_model or "").startswith(
            "__pending__:"
        ):
            return True
        resolver = getattr(store, "_resolve_target_model_tag", None)
        target_model = resolver() if callable(resolver) else None
        return bool(target_model and rec.embedding_model != target_model)

    @app.put("/api/stickers/<int:sticker_id>")
    async def _update_sticker(sticker_id: int) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        def _invalid(msg: str) -> tuple[Response, int]:
            return jsonify({"error": "Validation Error", "detail": msg}), 422

        desc = payload.get("description")
        if desc is not None and not isinstance(desc, str):
            return _invalid("description 必须是字符串。")
        tags = payload.get("emotion_tags")
        if tags is not None and (
            not isinstance(tags, list) or not all(isinstance(x, str) for x in tags)
        ):
            return _invalid("emotion_tags 必须是字符串列表。")
        scenarios = payload.get("usage_scenarios")
        if scenarios is not None and (
            not isinstance(scenarios, list)
            or not all(isinstance(x, str) for x in scenarios)
        ):
            return _invalid("usage_scenarios 必须是字符串列表。")
        ocr = payload.get("ocr_text")
        if ocr is not None and not isinstance(ocr, str):
            return _invalid("ocr_text 必须是字符串。")
        category = payload.get("category")
        if category is not None and not isinstance(category, str):
            return _invalid("category 必须是字符串。")
        enabled = payload.get("enabled")
        if enabled is not None and not isinstance(enabled, bool):
            return _invalid("enabled 必须是布尔值。")
        expected_revision = payload.get("expected_revision")
        if expected_revision is not None and not isinstance(expected_revision, str):
            return _invalid("expected_revision 必须是字符串。")

        mc_store = await _get_model_call_store()
        store = await _get_sticker_store()
        u_store = await _get_usage_store()
        _ensure_client_usage_callback(
            getattr(store, "_embedding_client", None), u_store
        )
        with _scoped_model_call(
            mc_store,
            trace_id=f"sticker:{uuid4().hex[:8]}",
            session_key=f"sticker:{sticker_id}",
        ):
            updated, update_status = await store.update_sticker_with_revision(
                sticker_id,
                description=desc,
                emotion_tags=tags,
                usage_scenarios=scenarios,
                ocr_text=ocr,
                category=category,
                enabled=enabled,
                expected_revision=expected_revision,
            )
        if update_status == "not_found" or updated is None:
            return (
                jsonify(
                    {"error": "Not Found", "detail": f"表情包 #{sticker_id} 不存在。"}
                ),
                404,
            )
        if update_status == "conflict":
            return (
                jsonify(
                    {
                        "error": "Conflict",
                        "detail": (
                            "该表情包在编辑期间已被其他操作修改，请刷新后重试。"
                        ),
                        "sticker": _serialize_sticker(updated),
                    }
                ),
                409,
            )
        all_records = await store.list_stickers(include_disabled=True)
        categories = sorted({r.category for r in all_records if r.category})
        return (
            jsonify(
                {
                    "sticker": _serialize_sticker(updated),
                    "categories": categories,
                    "embedding_pending": _is_sticker_embedding_pending(store, updated),
                }
            ),
            200,
        )

    @app.delete("/api/stickers/<int:sticker_id>")
    async def _delete_sticker(sticker_id: int) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        store = await _get_sticker_store()
        deleted = await store.delete_sticker(sticker_id)
        if not deleted:
            return (
                jsonify(
                    {"error": "Not Found", "detail": f"表情包 #{sticker_id} 不存在。"}
                ),
                404,
            )
        all_records = await store.list_stickers(include_disabled=True)
        categories = sorted({r.category for r in all_records if r.category})
        return (
            jsonify({"deleted": True, "id": sticker_id, "categories": categories}),
            200,
        )

    @app.post("/api/stickers/batch-delete")
    async def _batch_delete_stickers() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status
        raw_ids = payload.get("ids")
        if (
            not isinstance(raw_ids, list)
            or not raw_ids
            or len(raw_ids) > 200
            or not all(
                isinstance(x, int) and not isinstance(x, bool) and x > 0
                for x in raw_ids
            )
        ):
            return (
                jsonify(
                    {
                        "error": "Validation Error",
                        "detail": "ids 必须是 1~200 个正整数构成的列表。",
                    }
                ),
                422,
            )
        store = await _get_sticker_store()
        deleted_ids = await store.delete_stickers_batch(raw_ids)
        all_records = await store.list_stickers(include_disabled=True)
        categories = sorted({r.category for r in all_records if r.category})
        return (
            jsonify(
                {
                    "deleted_ids": deleted_ids,
                    "deleted_count": len(deleted_ids),
                    "categories": categories,
                }
            ),
            200,
        )

    @app.post("/api/stickers/batch-update")
    async def _batch_update_stickers() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        if replay_handle is not None:
            return _json_err(403, "Forbidden", "回放只读模式禁止修改数据。")
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status
        raw_ids = payload.get("ids")
        if (
            not isinstance(raw_ids, list)
            or not raw_ids
            or len(raw_ids) > 200
            or not all(
                isinstance(x, int) and not isinstance(x, bool) and x > 0
                for x in raw_ids
            )
        ):
            return _json_err(
                422,
                "Validation Error",
                "ids 必须是 1~200 个正整数构成的列表。",
            )
        has_pinned = "pinned" in payload and payload.get("pinned") is not None
        has_enabled = "enabled" in payload and payload.get("enabled") is not None
        if not has_pinned and not has_enabled:
            return _json_err(
                422,
                "Validation Error",
                "pinned 与 enabled 至少需提供一个合法布尔值。",
            )
        pinned_val: bool | None = None
        if has_pinned:
            raw_pinned = payload.get("pinned")
            if not isinstance(raw_pinned, bool):
                return _json_err(
                    422, "Validation Error", "pinned 必须是布尔值 (true/false)。"
                )
            pinned_val = raw_pinned
        enabled_val: bool | None = None
        if has_enabled:
            raw_enabled = payload.get("enabled")
            if not isinstance(raw_enabled, bool):
                return _json_err(
                    422, "Validation Error", "enabled 必须是布尔值 (true/false)。"
                )
            enabled_val = raw_enabled

        store = await _get_sticker_store()
        updated_count, updated_records = await store.batch_update_stickers(
            raw_ids, pinned=pinned_val, enabled=enabled_val
        )
        all_records = await store.list_stickers(include_disabled=True)
        categories = sorted({r.category for r in all_records if r.category})
        obs_counts = await store.get_observation_counts_for_shas(
            [r.sha256 for r in updated_records]
        )
        return (
            jsonify(
                {
                    "ok": True,
                    "updated_count": updated_count,
                    "stickers": [
                        _serialize_sticker(r, obs_counts=obs_counts)
                        for r in updated_records
                    ],
                    "categories": categories,
                }
            ),
            200,
        )

    @app.post("/api/stickers/ai/preview")
    async def _preview_sticker_ai_edits() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        try:
            req_model = StickerAIPreviewRequest.model_validate(payload)
        except ValidationError as exc:
            first_err = exc.errors()[0] if exc.errors() else {}
            detail = str(first_err.get("msg") or exc)
            return _json_err(422, "Validation Error", detail)

        store = await _get_sticker_store()
        mc_store = await _get_model_call_store()
        u_store = await _get_usage_store()
        _ensure_client_usage_callback(
            getattr(store, "_embedding_client", None), u_store
        )
        latest_cfg: AppConfig | None = None
        try:
            latest_cfg = await asyncio.to_thread(
                _load_standalone_app_config, resolved_config_path
            )
        except Exception:
            latest_cfg = None
        storage_dir = getattr(getattr(store, "_config", None), "storage_dir", None)
        if storage_dir is None and latest_cfg is not None:
            storage_dir = latest_cfg.stickers.storage_dir
        resolved_storage_dir = _resolve_relative_path(
            Path(storage_dir) if storage_dir is not None else Path("data/stickers"),
            resolved_config_path.parent,
        )

        active_llm: LLMClient | None = None
        temp_llm: LLMClient | None = None
        active_captioner: ImageCaptioner | None = None
        temp_captioner: ImageCaptioner | None = None
        try:
            if req_model.vision:
                active_captioner, temp_captioner = await _resolve_live_captioner(
                    store, latest_cfg, u_store
                )
            else:
                active_llm, temp_llm = _resolve_live_llm_client(latest_cfg, u_store)
                if active_llm is None:
                    return _json_err(
                        503,
                        "Service Unavailable",
                        "主语言模型未配置 API Key，无法使用 AI 纠错。",
                    )

            editor = StickerAIEditor(
                store,
                llm_client=active_llm,
                captioner=active_captioner,
                storage_dir=resolved_storage_dir,
            )
            short_id = uuid.uuid4().hex[:12]
            with _scoped_model_call(
                mc_store,
                trace_id=f"sticker_ai:{short_id}",
                session_key="stickers:ai_edit",
            ):
                result = await editor.preview_edits(
                    ids=req_model.ids,
                    instruction=req_model.instruction,
                    vision=req_model.vision,
                    previous_patches=req_model.previous_patches,
                    followup_instruction=req_model.followup_instruction,
                )
            return jsonify(result.to_dict()), 200
        except StickerAIEditorError as exc:
            return _json_err(exc.status_code, "AI Edit Error", exc.detail)
        finally:
            if temp_llm is not None:
                await temp_llm.close()
            if temp_captioner is not None:
                await temp_captioner.close()

    @app.post("/api/stickers/ai/apply")
    async def _apply_sticker_ai_edits() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        try:
            req_model = StickerAIApplyRequest.model_validate(payload)
        except ValidationError as exc:
            first_err = exc.errors()[0] if exc.errors() else {}
            detail = str(first_err.get("msg") or exc)
            return _json_err(422, "Validation Error", detail)

        store = await _get_sticker_store()
        mc_store = await _get_model_call_store()
        u_store = await _get_usage_store()
        _ensure_client_usage_callback(
            getattr(store, "_embedding_client", None), u_store
        )

        short_id = uuid.uuid4().hex[:12]
        with _scoped_model_call(
            mc_store,
            trace_id=f"sticker_ai:{short_id}",
            session_key="stickers:ai_edit",
        ):
            editor = StickerAIEditor(store)
            apply_res = await editor.apply_edits(req_model.items)

        all_records = await store.list_stickers(include_disabled=True)
        categories = sorted({r.category for r in all_records if r.category})
        return (
            jsonify(
                {
                    "applied": apply_res.applied,
                    "unchanged": apply_res.unchanged,
                    "conflicts": apply_res.conflicts,
                    "failed": apply_res.failed,
                    "embedding_pending": apply_res.embedding_pending,
                    "stickers": [_serialize_sticker(r) for r in apply_res.records],
                    "categories": categories,
                }
            ),
            200,
        )

    @app.post("/api/stickers/import-pack")
    async def _import_sticker_pack() -> Response | tuple[Response, int]:
        nonlocal import_task
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        raw_pack_dir = payload.get("pack_dir")
        if not isinstance(raw_pack_dir, str) or not raw_pack_dir.strip():
            return (
                jsonify(
                    {
                        "error": "Bad Request",
                        "detail": "请提供有效的表情包目录路径（pack_dir）。",
                    }
                ),
                400,
            )
        allowed_roots: list[Path] = [resolved_config_path.parent, *extra_import_roots]
        store = await _get_sticker_store()
        storage_dir = getattr(getattr(store, "_config", None), "storage_dir", None)
        if storage_dir is not None:
            allowed_roots.append(Path(storage_dir).parent)
        else:
            cfg = await asyncio.to_thread(
                _load_standalone_app_config, resolved_config_path
            )
            allowed_roots.append(
                _resolve_relative_path(
                    cfg.stickers.storage_dir, resolved_config_path.parent
                ).parent
            )
        target_dir, allowed = await asyncio.to_thread(
            _resolve_pack_dir, raw_pack_dir, resolved_config_path, allowed_roots
        )
        if not allowed:
            return (
                jsonify(
                    {
                        "error": "Forbidden",
                        "detail": "表情包导入目录必须位于允许的数据目录范围内。",
                    }
                ),
                403,
            )
        if target_dir is None:
            return (
                jsonify(
                    {
                        "error": "Not Found",
                        "detail": f"表情包目录不存在：{raw_pack_dir.strip()}",
                    }
                ),
                404,
            )
        if import_job["running"] or (
            import_task is not None and not import_task.done()
        ):
            return (
                jsonify(
                    {
                        "error": "Conflict",
                        "detail": "已有表情包导入任务正在进行，请等待完成后重试。",
                    }
                ),
                409,
            )

        trusted = bool(payload.get("trusted", True))
        mc_store = await _get_model_call_store()
        if import_job["running"] or (
            import_task is not None and not import_task.done()
        ):
            return (
                jsonify(
                    {
                        "error": "Conflict",
                        "detail": "已有表情包导入任务正在进行，请等待完成后重试。",
                    }
                ),
                409,
            )
        import_job.update(
            {
                "running": True,
                "done": 0,
                "total": 0,
                "pack_dir": str(target_dir),
                "result": None,
                "error": "",
            }
        )

        def _on_progress(done: int, total: int) -> None:
            import_job["done"] = done
            import_job["total"] = total

        async def _run_import() -> None:
            try:
                with _scoped_model_call(
                    mc_store,
                    trace_id=f"sticker:{uuid4().hex[:8]}",
                    session_key="sticker:import",
                ):
                    res = await store.import_meme_pack(
                        target_dir,
                        concurrency=4,
                        trusted=trusted,
                        on_progress=_on_progress,
                    )
                import_job["done"] = res.total
                import_job["total"] = res.total
                import_job["result"] = {
                    "total": res.total,
                    "added": res.added,
                    "skipped": res.skipped,
                    "rejected": res.rejected,
                    "failed": res.failed,
                }
                if res.added > 0:
                    store.start_prewarm_task()
            except asyncio.CancelledError:
                import_job["error"] = "导入任务已取消。"
                raise
            except Exception as exc:
                logger.warning("Sticker pack import failed (%s): %s", target_dir, exc)
                import_job["error"] = f"导入失败：{exc}"
            finally:
                import_job["running"] = False

        import_task = asyncio.create_task(_run_import(), name="spectra-sticker-import")
        return jsonify({"import_job": dict(import_job)}), 202

    @app.post("/api/stickers/sync-qq")
    async def _sync_qq_stickers() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        if adapter is None:
            return (
                jsonify(
                    {
                        "error": "Bad Request",
                        "detail": (
                            "当前仅启动了独立配置台，未连接 NapCat，"
                            "无法同步 QQ 收藏夹。"
                        ),
                    }
                ),
                400,
            )
        mc_store = await _get_model_call_store()
        store = await _get_sticker_store()
        try:
            with _scoped_model_call(
                mc_store,
                trace_id=f"sticker:{uuid4().hex[:8]}",
                session_key="sticker:sync_qq",
            ):
                res = await store.sync_qq_favorites(adapter)
        except Exception as exc:
            logger.warning("Failed to sync QQ favorite stickers: %s", exc)
            return (
                jsonify(
                    {
                        "error": "Sync Error",
                        "detail": f"同步 QQ 收藏表情失败：{exc}",
                    }
                ),
                500,
            )
        if res.added > 0:
            store.start_prewarm_task()
        return (
            jsonify(
                {
                    "result": {
                        "total": res.total,
                        "added": res.added,
                        "skipped": res.skipped,
                        "rejected": res.rejected,
                        "failed": res.failed,
                    }
                }
            ),
            200,
        )

    @app.post("/api/stickers/<int:sticker_id>/pin")
    async def _pin_sticker(sticker_id: int) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        payload = await request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("pinned"), bool):
            return (
                jsonify(
                    {
                        "error": "Bad Request",
                        "detail": "请求体必须包含布尔类型的 pinned 字段。",
                    }
                ),
                400,
            )
        store = await _get_sticker_store()
        updated = await store.set_sticker_pinned(sticker_id, payload["pinned"])
        if updated is None:
            return (
                jsonify(
                    {"error": "Not Found", "detail": f"未找到表情包 #{sticker_id}。"}
                ),
                404,
            )
        return jsonify({"sticker": _serialize_sticker(updated)}), 200

    def _sticker_agent_llm_signature(cfg: LLMConfig) -> tuple[Any, ...]:
        return (
            *_llm_config_signature(cfg),
            cfg.default_effort.strip(),
            cfg.high_effort.strip(),
            cfg.default_temperature,
            cfg.default_max_tokens,
        )

    def _resolve_sticker_agent_llm_client(
        latest_cfg: AppConfig | None,
        model_preset_id: str,
        u_store: UsageStore,
    ) -> tuple[LLMClient | None, LLMClient | None]:
        """Resolve LLM client for Sticker Copilot with preset & hot-reload safety."""
        preset_id = str(model_preset_id or "").strip()
        candidate = llm_client_getter() if llm_client_getter is not None else llm_client

        if not preset_id:
            if latest_cfg is not None:
                _, target_cfg = latest_cfg.llm.resolve_effective_preset()
                if candidate is not None:
                    cand_cfg = getattr(candidate, "_config", None)
                    if not isinstance(cand_cfg, LLMConfig):
                        _ensure_client_usage_callback(candidate, u_store)
                        return candidate, None
                    if _sticker_agent_llm_signature(
                        cand_cfg
                    ) == _sticker_agent_llm_signature(target_cfg):
                        _ensure_client_usage_callback(candidate, u_store)
                        return candidate, None
                    if not target_cfg.api_key.strip() and runtime_baseline_cfg is None:
                        _ensure_client_usage_callback(candidate, u_store)
                        return candidate, None
                if not target_cfg.api_key.strip():
                    return None, None
                temp = LLMClient(target_cfg, usage_callback=u_store.record)
                return temp, temp
            return _resolve_live_llm_client(latest_cfg, u_store)

        base_llm_cfg: LLMConfig | None = (
            latest_cfg.llm if latest_cfg is not None else None
        )
        if base_llm_cfg is None and candidate is not None:
            cand_cfg = getattr(candidate, "_config", None)
            if isinstance(cand_cfg, LLMConfig):
                base_llm_cfg = cand_cfg
        if base_llm_cfg is None:
            raise StickerAgentError(
                f"无法解析模型预设「{preset_id}」，当前未加载配置文件。",
                status_code=400,
            )
        try:
            _, target_cfg = base_llm_cfg.resolve_preset_by_id(preset_id)
        except (KeyError, ValueError) as exc:
            raise StickerAgentError(
                f"所选模型预设「{preset_id}」不存在或已失效，请重新选择。",
                status_code=400,
            ) from exc

        if candidate is not None:
            cand_cfg = getattr(candidate, "_config", None)
            if isinstance(cand_cfg, LLMConfig) and _sticker_agent_llm_signature(
                cand_cfg
            ) == _sticker_agent_llm_signature(target_cfg):
                _ensure_client_usage_callback(candidate, u_store)
                return candidate, None

        if not target_cfg.api_key.strip():
            raise StickerAgentError(
                f"模型预设「{preset_id}」未配置 API Key，无法发起对话。",
                status_code=503,
            )
        temp = LLMClient(target_cfg, usage_callback=u_store.record)
        return temp, temp

    def _format_sse_event(event_name: str, data: dict[str, Any]) -> bytes:
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return f"event: {event_name}\ndata: {payload}\n\n".encode()

    @app.get("/api/sticker-agent/sessions")
    async def _list_sticker_agent_sessions() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        if replay_handle is not None:
            ro_store = StickerAgentStore(replay_handle.db)
            sessions = await ro_store.list_sessions()
            return jsonify({"sessions": sessions, "read_only": True}), 200
        agent_store = await _get_sticker_agent_store()
        sessions = await agent_store.list_sessions()
        return jsonify({"sessions": sessions, "read_only": False}), 200

    @app.post("/api/sticker-agent/sessions")
    async def _create_sticker_agent_session() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        if replay_handle is not None:
            return _json_err(403, "Forbidden", "回放只读模式禁止修改数据。")

        raw_body = await request.get_json(silent=True)
        payload = raw_body if isinstance(raw_body, dict) else {}
        title = str(payload.get("title") or "").strip()
        model_preset_id = str(payload.get("model_preset_id") or "").strip()
        auto_apply = bool(payload.get("auto_apply", False))

        agent_store = await _get_sticker_agent_store()
        session = await agent_store.create_session(
            title=title,
            model_preset_id=model_preset_id,
            auto_apply=auto_apply,
        )
        return jsonify({"session": session}), 201

    @app.get("/api/sticker-agent/sessions/<session_id>")
    async def _get_sticker_agent_session(
        session_id: str,
    ) -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        agent_store = (
            StickerAgentStore(replay_handle.db)
            if replay_handle is not None
            else await _get_sticker_agent_store()
        )
        session = await agent_store.get_session(session_id)
        if session is None:
            return _json_err(404, "Not Found", f"会话 {session_id!r} 不存在。")
        messages = await agent_store.list_messages(session_id)
        return (
            jsonify(
                {
                    "session": session,
                    "messages": messages,
                    "read_only": replay_handle is not None,
                }
            ),
            200,
        )

    @app.patch("/api/sticker-agent/sessions/<session_id>")
    async def _update_sticker_agent_session(
        session_id: str,
    ) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        if replay_handle is not None:
            return _json_err(403, "Forbidden", "回放只读模式禁止修改数据。")
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        title = payload.get("title")
        if title is not None and not isinstance(title, str):
            return _json_err(422, "Validation Error", "title 必须是字符串。")
        model_preset_id = payload.get("model_preset_id")
        if model_preset_id is not None and not isinstance(model_preset_id, str):
            return _json_err(422, "Validation Error", "model_preset_id 必须是字符串。")
        auto_apply = payload.get("auto_apply")
        if auto_apply is not None and not isinstance(auto_apply, bool):
            return _json_err(422, "Validation Error", "auto_apply 必须是布尔值。")

        agent_store = await _get_sticker_agent_store()
        updated = await agent_store.update_session(
            session_id,
            title=title,
            model_preset_id=model_preset_id,
            auto_apply=auto_apply,
        )
        if updated is None:
            return _json_err(404, "Not Found", f"会话 {session_id!r} 不存在。")
        return jsonify({"session": updated}), 200

    @app.delete("/api/sticker-agent/sessions/<session_id>")
    async def _delete_sticker_agent_session(
        session_id: str,
    ) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        if replay_handle is not None:
            return _json_err(403, "Forbidden", "回放只读模式禁止修改数据。")

        agent_store = await _get_sticker_agent_store()
        lock = sticker_agent_session_locks.get(session_id)
        if lock is not None:
            async with lock:
                deleted = await agent_store.delete_session(session_id)
                sticker_agent_session_locks.pop(session_id, None)
        else:
            deleted = await agent_store.delete_session(session_id)
        if not deleted:
            return _json_err(404, "Not Found", f"会话 {session_id!r} 不存在。")
        return jsonify({"deleted": True, "session_id": session_id}), 200

    @app.post("/api/sticker-agent/sessions/<session_id>/chat")
    async def _chat_sticker_agent(
        session_id: str,
    ) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        if replay_handle is not None:
            return _json_err(403, "Forbidden", "回放只读模式禁止修改数据。")
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        raw_content = payload.get("content")
        if not isinstance(raw_content, str) or not raw_content.strip():
            return _json_err(422, "Validation Error", "消息内容不能为空。")
        content = raw_content.strip()
        if len(content) > MAX_USER_MESSAGE_LEN:
            return _json_err(
                422,
                "Validation Error",
                f"消息内容不能超过 {MAX_USER_MESSAGE_LEN} 字。",
            )

        raw_refs = payload.get("referenced_ids")
        referenced_ids: list[int] = []
        if raw_refs is not None:
            if not isinstance(raw_refs, list):
                return _json_err(
                    422, "Validation Error", "referenced_ids 必须是正整数列表。"
                )
            for item in raw_refs[:MAX_REFERENCED_IDS]:
                if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                    return _json_err(
                        422, "Validation Error", "referenced_ids 项必须是正整数。"
                    )
                if item not in referenced_ids:
                    referenced_ids.append(item)

        store = await _get_sticker_store()
        agent_store = await _get_sticker_agent_store()
        session = await agent_store.get_session(session_id)
        if session is None:
            return _json_err(404, "Not Found", f"会话 {session_id!r} 不存在。")

        mc_store = await _get_model_call_store()
        u_store = await _get_usage_store()
        _ensure_client_usage_callback(
            getattr(store, "_embedding_client", None), u_store
        )

        latest_cfg: AppConfig | None = None
        try:
            latest_cfg = await asyncio.to_thread(
                _load_standalone_app_config, resolved_config_path
            )
        except Exception:
            latest_cfg = None

        storage_dir = getattr(getattr(store, "_config", None), "storage_dir", None)
        if storage_dir is None and latest_cfg is not None:
            storage_dir = latest_cfg.stickers.storage_dir
        resolved_storage_dir = _resolve_relative_path(
            Path(storage_dir) if storage_dir is not None else Path("data/stickers"),
            resolved_config_path.parent,
        )
        daily_limit = (
            int(latest_cfg.stickers.auto_collect_daily_limit)
            if latest_cfg is not None
            else int(
                getattr(getattr(store, "_config", None), "auto_collect_daily_limit", 10)
            )
        )

        try:
            active_llm, temp_llm = _resolve_sticker_agent_llm_client(
                latest_cfg,
                str(session.get("model_preset_id") or ""),
                u_store,
            )
        except StickerAgentError as exc:
            return _json_err(exc.status_code, "Sticker Agent Error", exc.detail)

        if active_llm is None:
            return _json_err(
                503,
                "Service Unavailable",
                "主语言模型未配置 API Key，无法启动表情包助手。",
            )

        active_captioner: ImageCaptioner | None = None
        temp_captioner: ImageCaptioner | None = None
        try:
            try:
                active_captioner, temp_captioner = await _resolve_live_captioner(
                    store, latest_cfg, u_store
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                active_captioner, temp_captioner = None, None

            turn_hex = uuid.uuid4().hex[:10]
            trace_id = f"sticker_agent:{session_id}:{turn_hex}"
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

            async def _on_event(ev_name: str, ev_data: dict[str, Any]) -> None:
                await queue.put((ev_name, ev_data))

            async def _run_agent() -> None:
                try:
                    agent = StickerCopilotAgent(
                        sticker_store=store,
                        agent_store=agent_store,
                        llm_client=active_llm,
                        captioner=active_captioner,
                        storage_dir=resolved_storage_dir,
                        auto_collect_daily_limit=daily_limit,
                        session_locks=sticker_agent_session_locks,
                    )
                    with _scoped_model_call(
                        mc_store,
                        trace_id=trace_id,
                        session_key="",
                        persona_id="",
                    ):
                        result = await asyncio.wait_for(
                            agent.run_turn(
                                session_id,
                                content=content,
                                referenced_ids=referenced_ids,
                                trace_id=trace_id,
                                on_event=_on_event,
                            ),
                            timeout=STICKER_AGENT_TURN_TIMEOUT_SEC,
                        )
                    if result.applied_records or result.deleted_ids:
                        all_records = await store.list_stickers(include_disabled=True)
                        categories = sorted(
                            {r.category for r in all_records if r.category}
                        )
                        daily_used = await store.count_auto_collected_today()
                        await queue.put(
                            (
                                "applied_stickers",
                                {
                                    "stickers": [
                                        _serialize_sticker(r)
                                        for r in result.applied_records
                                    ],
                                    "deleted_ids": result.deleted_ids,
                                    "categories": categories,
                                    "auto_collect_daily_used": daily_used,
                                },
                            )
                        )
                    await queue.put(
                        (
                            "message",
                            {
                                "session": result.session,
                                "user_message": result.user_message,
                                "message": result.assistant_message,
                                "trace_id": result.trace_id,
                            },
                        )
                    )
                    await queue.put(("done", {"trace_id": result.trace_id}))
                except asyncio.CancelledError:
                    raise
                except TimeoutError:
                    logger.warning(
                        "Sticker copilot chat turn timed out after %.1fs "
                        "(session=%s, trace=%s)",
                        STICKER_AGENT_TURN_TIMEOUT_SEC,
                        session_id,
                        trace_id,
                    )
                    await queue.put(
                        (
                            "error",
                            {
                                "detail": (
                                    "表情包助手本轮执行超时（超过 5 分钟），"
                                    "请缩小单次处理范围或分批进行。"
                                ),
                                "status_code": 504,
                            },
                        )
                    )
                except StickerAgentError as exc:
                    await queue.put(
                        (
                            "error",
                            {"detail": exc.detail, "status_code": exc.status_code},
                        )
                    )
                except Exception as exc:
                    logger.warning(
                        "Sticker copilot chat turn failed: %s", exc, exc_info=True
                    )
                    await queue.put(
                        (
                            "error",
                            {
                                "detail": (
                                    "表情包助手执行失败，请稍后重试或检查模型配置。"
                                ),
                                "status_code": 502,
                            },
                        )
                    )
                finally:
                    await queue.put(None)

            async def _stream() -> AsyncIterator[bytes]:
                worker = asyncio.create_task(
                    _run_agent(), name=f"spectra-sticker-agent-{turn_hex}"
                )
                try:
                    while True:
                        try:
                            item = await asyncio.wait_for(
                                queue.get(),
                                timeout=STICKER_AGENT_SSE_HEARTBEAT_SEC,
                            )
                        except TimeoutError:
                            yield b": ping\n\n"
                            continue
                        if item is None:
                            break
                        ev_name, ev_data = item
                        yield _format_sse_event(ev_name, ev_data)
                finally:
                    if not worker.done():
                        worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    if temp_llm is not None:
                        await temp_llm.close()
                    if temp_captioner is not None:
                        await temp_captioner.close()

            response = Response(
                _stream(),
                status=200,
                content_type="text/event-stream; charset=utf-8",
                headers={
                    "Cache-Control": "no-cache, no-transform",
                    "X-Accel-Buffering": "no",
                    "Connection": "keep-alive",
                },
            )
            response.timeout = None
            return response
        except BaseException:
            if temp_llm is not None:
                await temp_llm.close()
            if temp_captioner is not None:
                await temp_captioner.close()
            raise

    @app.post("/api/sticker-agent/sessions/<session_id>/proposals/<proposal_id>/apply")
    async def _apply_sticker_agent_proposal(
        session_id: str,
        proposal_id: str,
    ) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        if replay_handle is not None:
            return _json_err(403, "Forbidden", "回放只读模式禁止修改数据。")

        raw_body = await request.get_json(silent=True)
        payload = raw_body if isinstance(raw_body, dict) else {}
        selected_ids = payload.get("selected_ids")
        if selected_ids is not None and not isinstance(selected_ids, list):
            return _json_err(422, "Validation Error", "selected_ids 必须是列表。")
        patch_overrides = payload.get("patch_overrides")
        if patch_overrides is not None and not isinstance(patch_overrides, dict):
            return _json_err(
                422, "Validation Error", "patch_overrides 必须是对象映射。"
            )

        store = await _get_sticker_store()
        agent_store = await _get_sticker_agent_store()
        mc_store = await _get_model_call_store()
        u_store = await _get_usage_store()
        _ensure_client_usage_callback(
            getattr(store, "_embedding_client", None), u_store
        )

        agent = StickerCopilotAgent(
            sticker_store=store,
            agent_store=agent_store,
            session_locks=sticker_agent_session_locks,
        )
        turn_hex = uuid.uuid4().hex[:10]
        try:
            with _scoped_model_call(
                mc_store,
                trace_id=f"sticker_agent:{session_id}:{turn_hex}",
                session_key="",
                persona_id="",
            ):
                res = await agent.apply_proposal(
                    session_id,
                    proposal_id,
                    selected_ids=selected_ids,
                    patch_overrides=patch_overrides,
                )
        except StickerAgentError as exc:
            return _json_err(exc.status_code, "Sticker Agent Error", exc.detail)

        all_records = await store.list_stickers(include_disabled=True)
        categories = sorted({r.category for r in all_records if r.category})
        daily_used = await store.count_auto_collected_today()
        return (
            jsonify(
                {
                    "proposal": res["proposal"],
                    "applied": res["applied"],
                    "unchanged": res["unchanged"],
                    "conflicts": res["conflicts"],
                    "failed": res["failed"],
                    "embedding_pending": res["embedding_pending"],
                    "deleted_ids": res["deleted_ids"],
                    "stickers": [_serialize_sticker(r) for r in res["records"]],
                    "categories": categories,
                    "auto_collect_daily_used": daily_used,
                }
            ),
            200,
        )

    @app.post(
        "/api/sticker-agent/sessions/<session_id>/proposals/<proposal_id>/dismiss"
    )
    async def _dismiss_sticker_agent_proposal(
        session_id: str,
        proposal_id: str,
    ) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        if replay_handle is not None:
            return _json_err(403, "Forbidden", "回放只读模式禁止修改数据。")

        store = await _get_sticker_store()
        agent_store = await _get_sticker_agent_store()
        agent = StickerCopilotAgent(
            sticker_store=store,
            agent_store=agent_store,
            session_locks=sticker_agent_session_locks,
        )
        try:
            updated = await agent.dismiss_proposal(session_id, proposal_id)
        except StickerAgentError as exc:
            return _json_err(exc.status_code, "Sticker Agent Error", exc.detail)
        return jsonify({"proposal": updated}), 200

    @app.get("/api/diaries")
    async def _list_diaries() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        raw_limit = request.args.get("limit", "30").strip()
        try:
            limit = int(raw_limit) if raw_limit else 30
        except ValueError:
            return (
                jsonify(
                    {
                        "error": "Bad Request",
                        "detail": "limit 参数必须为 1~90 之间的整数。",
                    }
                ),
                400,
            )
        limit = max(1, min(90, limit))
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        store = (
            replay_handle.diary_store
            if replay_handle is not None
            else await _get_diary_store()
        )
        rows = await store.list_recent_daily_diaries(limit=limit)
        payload: dict[str, Any] = {
            "diaries": [_serialize_daily_summary(r) for r in rows],
            "can_generate": (
                False if replay_handle is not None else diary_manager is not None
            ),
        }
        include_latest = request.args.get("include_latest", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        if include_latest:
            preferred_date = request.args.get("preferred_date", "").strip()
            target_rec = None
            if preferred_date and _is_valid_diary_date(preferred_date):
                target_rec = next(
                    (r for r in rows if r.diary_date == preferred_date), None
                )
            if target_rec is None and rows:
                target_rec = rows[0]
            if target_rec is not None:
                target_date = target_rec.diary_date
                sessions = await store.get_session_diaries(target_date)
                payload["latest_date"] = target_date
                payload["latest_diary"] = _serialize_daily_detail(target_rec)
                payload["latest_sessions"] = [
                    _serialize_session_diary(s) for s in sessions
                ]
            else:
                payload["latest_date"] = ""
                payload["latest_diary"] = None
                payload["latest_sessions"] = []
        if replay_handle is not None:
            payload["read_only"] = True
            payload["run_id"] = replay_handle.run_id
        return jsonify(payload), 200

    @app.get("/api/diaries/<diary_date>")
    async def _get_diary(diary_date: str) -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        target = diary_date.strip()
        if not _is_valid_diary_date(target):
            return (
                jsonify(
                    {
                        "error": "Bad Request",
                        "detail": "日期格式无效，请使用 YYYY-MM-DD。",
                    }
                ),
                400,
            )
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        store = (
            replay_handle.diary_store
            if replay_handle is not None
            else await _get_diary_store()
        )
        daily = await store.get_daily_diary(target)
        sessions = await store.get_session_diaries(target)
        if daily is None and not sessions:
            return (
                jsonify(
                    {
                        "error": "Not Found",
                        "detail": "未找到该日期的日记记录。",
                    }
                ),
                404,
            )
        payload: dict[str, Any] = {
            "diary": (_serialize_daily_detail(daily) if daily is not None else None),
            "sessions": [_serialize_session_diary(s) for s in sessions],
        }
        if replay_handle is not None:
            payload["read_only"] = True
            payload["run_id"] = replay_handle.run_id
        return jsonify(payload), 200

    @app.post("/api/diaries/generate")
    async def _generate_diary() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        if diary_manager is None:
            return (
                jsonify(
                    {
                        "error": "Bad Request",
                        "detail": (
                            "当前仅启动了独立配置台，未连接机器人运行时，"
                            "无法在线生成日记。"
                        ),
                    }
                ),
                400,
            )

        raw_body = await request.get_data()
        payload: dict[str, Any] = {}
        if raw_body.strip():
            try:
                parsed = json.loads(
                    raw_body.decode("utf-8"),
                    parse_constant=_reject_json_constant,
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                return (
                    jsonify(
                        {
                            "error": "Bad Request",
                            "detail": f"请求体 JSON 无效：{exc}",
                        }
                    ),
                    400,
                )
            if not isinstance(parsed, dict):
                return (
                    jsonify(
                        {
                            "error": "Bad Request",
                            "detail": "请求体必须是 JSON 对象。",
                        }
                    ),
                    400,
                )
            payload = parsed

        target_date = str(payload.get("diary_date") or "").strip()
        if not target_date:
            cfg = getattr(diary_manager, "_config", None)
            if not isinstance(cfg, AppConfig):
                cfg = await asyncio.to_thread(
                    _load_standalone_app_config,
                    resolved_config_path,
                )
            target_date = diary_date_for_dt(
                datetime.now(ZoneInfo(cfg.session.timezone)),
                cfg.diary.settle_hour,
                cfg.diary.settle_minute,
            )
        elif not _is_valid_diary_date(target_date):
            return (
                jsonify(
                    {
                        "error": "Bad Request",
                        "detail": "日期格式无效，请使用 YYYY-MM-DD。",
                    }
                ),
                400,
            )

        force = bool(payload.get("force", True))
        try:
            rec = await diary_manager.generate_for_date(target_date, force=force)
        except Exception as exc:
            logger.warning("Online diary generation failed (%s): %s", target_date, exc)
            return (
                jsonify(
                    {
                        "error": "Diary Generation Error",
                        "detail": f"生成日记失败：{exc}",
                    }
                ),
                500,
            )
        store = await _get_diary_store()
        daily = await store.get_daily_diary(target_date)
        effective_daily = daily if daily is not None else rec
        sessions = await store.get_session_diaries(target_date)
        return (
            jsonify(
                {
                    "generated": rec is not None,
                    "diary_date": target_date,
                    "diary": (
                        _serialize_daily_detail(effective_daily)
                        if effective_daily is not None
                        else None
                    ),
                    "sessions": [_serialize_session_diary(s) for s in sessions],
                }
            ),
            200,
        )

    @app.get("/api/logs")
    async def _get_logs() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        try:
            after_seq = max(0, int(request.args.get("after_seq", "0")))
        except ValueError:
            after_seq = 0
        try:
            limit = max(1, min(500, int(request.args.get("limit", "200"))))
        except ValueError:
            limit = 200
        level = request.args.get("level", "").strip().upper()
        if level not in {"", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            level = ""
        logger_substr = request.args.get("logger", "").strip()
        q = request.args.get("q", "").strip()
        source = request.args.get("source", "auto").strip().lower()
        if source not in {"auto", "memory", "file"}:
            source = "auto"

        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        log_path = _resolve_relative_path(
            cfg.logging.file_path,
            resolved_config_path.parent,
        )

        use_memory = source == "memory" or (source == "auto" and log_buffer is not None)
        if (
            source == "auto"
            and log_buffer is not None
            and len(log_buffer) == 0
            and log_path.exists()
        ):
            use_memory = False

        if use_memory:
            if log_buffer is not None:
                items, head_seq = log_buffer.query(
                    after_seq=after_seq,
                    min_level=level,
                    logger_substr=logger_substr,
                    q=q,
                    limit=limit,
                )
            else:
                items, head_seq = [], 0
            actual_source = "memory"
        else:
            items = await asyncio.to_thread(
                read_log_file_tail,
                log_path,
                min_level=level,
                logger_substr=logger_substr,
                q=q,
                limit=limit,
            )
            head_seq = items[-1]["seq"] if items else 0
            actual_source = "file"

        return (
            jsonify(
                {
                    "items": items,
                    "head_seq": head_seq,
                    "source": actual_source,
                    "file_path": str(log_path),
                }
            ),
            200,
        )

    @app.post("/api/logs/clear")
    async def _clear_logs() -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        if log_buffer is not None:
            log_buffer.clear()
        return jsonify({"cleared": True}), 200

    @app.get("/api/traces")
    async def _get_traces() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        session_key = request.args.get("session_key", "").strip()
        reason = request.args.get("reason", "").strip()
        only_replied = request.args.get("only_replied", "false").strip().lower() in {
            "true",
            "1",
            "yes",
        }
        only_errors = request.args.get("only_errors", "false").strip().lower() in {
            "true",
            "1",
            "yes",
        }
        q = request.args.get("q", "").strip()
        try:
            limit = max(1, min(300, int(request.args.get("limit", "100"))))
        except ValueError:
            limit = 100

        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        trace_path = _resolve_relative_path(
            cfg.trace.path,
            resolved_config_path.parent,
        )
        result = await asyncio.to_thread(
            read_recent_traces,
            trace_path,
            session_key=session_key,
            reason=reason,
            only_replied=only_replied,
            only_errors=only_errors,
            q=q,
            limit=limit,
        )
        return (
            jsonify(
                {
                    "enabled": cfg.trace.enabled,
                    "path": str(trace_path),
                    **result,
                }
            ),
            200,
        )

    @app.get("/api/usage")
    async def _get_usage() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        window = (request.args.get("window") or "today").strip().lower()
        kind = (request.args.get("kind") or "all").strip().lower()
        agent = (request.args.get("agent") or "all").strip().lower()
        persona = (request.args.get("persona") or "all").strip() or "all"
        session = (request.args.get("session") or "all").strip() or "all"
        if window not in VALID_USAGE_WINDOWS:
            return (
                jsonify(
                    {
                        "error": "BadRequest",
                        "detail": (
                            f"Invalid window {window!r}; expected one of "
                            f"{sorted(VALID_USAGE_WINDOWS)}."
                        ),
                    }
                ),
                400,
            )
        if kind != "all" and kind not in VALID_USAGE_KINDS:
            return (
                jsonify(
                    {
                        "error": "BadRequest",
                        "detail": (
                            f"Invalid kind {kind!r}; expected 'all' or one of "
                            f"{sorted(VALID_USAGE_KINDS)}."
                        ),
                    }
                ),
                400,
            )
        if agent != "all" and agent not in VALID_USAGE_AGENTS:
            return (
                jsonify(
                    {
                        "error": "BadRequest",
                        "detail": (
                            f"Invalid agent {agent!r}; expected 'all' or one of "
                            f"{sorted(VALID_USAGE_AGENTS)}."
                        ),
                    }
                ),
                400,
            )
        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        u_store = await _get_usage_store()
        summary = await u_store.query_summary(
            window=window,
            kind=kind,
            agent=agent,
            persona=persona,
            session=session,
            tz_name=cfg.session.timezone,
        )
        p_store = await _get_persona_store()
        personas = await p_store.list_personas()
        bindings = await p_store.list_bindings()
        default_persona_id = (
            cfg.session.default_persona_id or SYSTEM_DEFAULT_PERSONA_ID
        ).strip() or SYSTEM_DEFAULT_PERSONA_ID
        binding_map = {b.session_key: b.persona_id for b in bindings}
        name_map = {
            p.persona_id: (str(getattr(p, "name", "") or "").strip() or p.persona_id)
            for p in personas
        }
        global_label = "全局后台 / 历史未归属"
        global_session_label = "全局 / 系统任务"

        def _persona_label(pid: str) -> str:
            return name_map.get(pid, pid) if pid else global_label

        for row in summary.get("by_persona", ()):
            pid = str(row.get("persona_id") or "")
            row["persona_name"] = _persona_label(pid)

        usage_by_pid: dict[str, dict[str, Any]] = {
            str(item.get("persona_id") or ""): item
            for item in summary.get("available_personas", ())
        }
        enriched_available: list[dict[str, Any]] = []
        seen_pids: set[str] = set()
        for p in personas:
            pid = p.persona_id
            seen_pids.add(pid)
            u_item = usage_by_pid.get(pid)
            enriched_available.append(
                {
                    "persona_id": pid,
                    "persona_name": name_map[pid],
                    "has_usage": u_item is not None,
                    "request_count": int(u_item["request_count"])
                    if u_item is not None
                    else 0,
                    "total_tokens": int(u_item["total_tokens"])
                    if u_item is not None
                    else 0,
                }
            )
        for pid, u_item in usage_by_pid.items():
            if not pid or pid in seen_pids:
                continue
            seen_pids.add(pid)
            enriched_available.append(
                {
                    "persona_id": pid,
                    "persona_name": pid,
                    "has_usage": True,
                    "request_count": int(u_item["request_count"]),
                    "total_tokens": int(u_item["total_tokens"]),
                }
            )
        g_item = usage_by_pid.get("")
        enriched_available.append(
            {
                "persona_id": "",
                "persona_name": global_label,
                "has_usage": g_item is not None,
                "request_count": int(g_item["request_count"])
                if g_item is not None
                else 0,
                "total_tokens": int(g_item["total_tokens"])
                if g_item is not None
                else 0,
            }
        )
        summary["available_personas"] = enriched_available

        # Enrich session names, types, and bound personas
        unique_skeys: list[str] = []
        seen_skeys: set[str] = set()
        for coll_key in ("by_session", "available_sessions"):
            for item in summary.get(coll_key, ()):
                sk = str(item.get("session_key") or "")
                if sk and sk not in seen_skeys:
                    seen_skeys.add(sk)
                    unique_skeys.append(sk)

        bot_name = cfg.napcat.bot_name.strip() or "Spectra"

        async def _resolve_session_display_name(skey: str) -> str:
            if ":" not in skey:
                return skey
            prefix, tid = skey.split(":", 1)
            is_grp = prefix == "group"
            fn = getattr(
                adapter, "get_group_name" if is_grp else "get_user_nickname", None
            )
            if adapter is not None and tid and callable(fn):
                try:
                    raw_res = fn(tid)
                    resolved = (
                        await asyncio.wait_for(raw_res, timeout=1.0)
                        if inspect.isawaitable(raw_res)
                        else raw_res
                    )
                    if isinstance(resolved, str) and resolved.strip():
                        return resolved.strip()
                except Exception:
                    pass
            if not is_grp and tid:
                db_handle = getattr(u_store, "_db", None)
                if db_handle is not None:
                    try:
                        msg_row = await db_handle.fetchone(
                            "SELECT sender_name FROM messages "
                            "WHERE group_id IS NULL AND user_id = ? "
                            "AND role = 'user' AND sender_name != '' "
                            "ORDER BY id DESC LIMIT 1",
                            (tid,),
                        )
                        if msg_row is not None:
                            last_name = str(msg_row["sender_name"] or "").strip()
                            if last_name and last_name != bot_name:
                                return last_name
                    except Exception:
                        pass
                return tid
            return f"群 {tid}" if tid else skey

        resolved_session_names = (
            await asyncio.gather(
                *(_resolve_session_display_name(sk) for sk in unique_skeys)
            )
            if unique_skeys
            else []
        )
        session_name_map = dict(zip(unique_skeys, resolved_session_names, strict=True))

        def _enrich_session_item(item: dict[str, Any]) -> None:
            sk = str(item.get("session_key") or "")
            if not sk:
                item["session_name"] = global_session_label
                item["session_type"] = "global"
                item["bound_persona_id"] = ""
                item["bound_persona_name"] = ""
                return
            is_grp = sk.startswith("group:")
            item["session_name"] = session_name_map.get(sk, sk)
            item["session_type"] = "group" if is_grp else "private"
            bound_pid = binding_map.get(sk, default_persona_id)
            item["bound_persona_id"] = bound_pid
            item["bound_persona_name"] = _persona_label(bound_pid)

        for item in summary.get("by_session", ()):
            _enrich_session_item(item)
        for item in summary.get("available_sessions", ()):
            _enrich_session_item(item)

        # Compute P50/P95 latency health (model_calls) & funnel (traces.jsonl)
        mc_db_path: Path | str | None = None
        if model_call_store is not None:
            await asyncio.to_thread(model_call_store.flush)
            mc_db_path = getattr(model_call_store, "db_path", None) or getattr(
                model_call_store, "_db_path", None
            )
        if not mc_db_path or str(mc_db_path).strip() in ("", ":memory:"):
            mc_db_path = getattr(getattr(u_store, "_db", None), "db_path", None)
        if not mc_db_path or str(mc_db_path).strip() in ("", ":memory:"):
            mc_db_path = _resolve_relative_path(
                cfg.db.path, resolved_config_path.parent
            )

        norm_session_filter = str(summary.get("session") or "all")
        (
            latency_health,
            critic_trace_ids,
            sticker_reply_db_ids,
        ) = await asyncio.to_thread(
            _compute_latency_health_sync,
            mc_db_path,
            from_ts=summary.get("from_ts"),
            to_ts=summary.get("to_ts"),
            session=norm_session_filter,
            agent=agent,
        )
        trace_path = _resolve_relative_path(
            cfg.trace.path,
            resolved_config_path.parent,
        )
        funnel = await asyncio.to_thread(
            _compute_usage_funnel_sync,
            trace_path,
            from_ts=summary.get("from_ts"),
            to_ts=summary.get("to_ts"),
            session=norm_session_filter,
            critic_trace_ids=critic_trace_ids,
            sticker_reply_db_ids=sticker_reply_db_ids,
        )
        summary["funnel"] = funnel
        summary["latency_health"] = latency_health
        return jsonify(summary), 200

    @app.get("/api/overview")
    async def _get_overview() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        p_store = await _get_persona_store()
        s_store = await _get_sticker_store()
        d_store = await _get_diary_store()
        mem_store = await _get_memory_store()
        u_store = await _get_usage_store()

        personas = await p_store.list_personas()
        bindings = await p_store.list_bindings()
        default_persona_id = await asyncio.to_thread(
            _read_default_persona_id,
            resolved_config_path,
        )

        all_stickers = await s_store.list_stickers(include_disabled=True)
        total_stickers = len(all_stickers)
        enabled_stickers = sum(1 for r in all_stickers if r.enabled)
        categories = {r.category for r in all_stickers if r.category}

        all_diaries = await d_store.list_recent_daily_diaries(limit=1000)
        latest_diary: dict[str, Any] | None = None
        if all_diaries:
            d = all_diaries[0]
            latest_diary = {
                "diary_date": d.diary_date,
                "title": d.title,
                "mood": d.mood,
                "tier": d.tier,
                "signature_text": d.signature_text,
                "public_diary_excerpt": d.public_diary[:180],
            }

        memory_counts = await mem_store.get_summary_counts()
        trace_path = _resolve_relative_path(
            cfg.trace.path,
            resolved_config_path.parent,
        )
        trace_res = await asyncio.to_thread(
            read_recent_traces,
            trace_path,
            limit=50,
        )

        owner_transports = (
            [
                {
                    "name": t.name,
                    "supports_inbound": t.supports_inbound,
                    "available": t.available,
                    "is_primary": t.is_primary,
                }
                for t in owner_channel.list_transports()
            ]
            if owner_channel is not None
            else []
        )

        started_at, uptime_sec = _get_uptime_info()
        muted_groups = _get_muted_groups_summary()
        today_usage = (
            await u_store.query_summary(
                window="today",
                kind="all",
                tz_name=cfg.session.timezone,
            )
        )["totals"]
        try:
            now_local = datetime.now(ZoneInfo(cfg.session.timezone))
        except Exception:
            now_local = datetime.now()
        sleep_enabled = bool(cfg.sleep.enabled)
        in_sleep_window = bool(cfg.sleep.is_in_sleep_window(now_local))
        _, _, director_model, _ = cfg.director.resolve_connection(
            jev=cfg.jev, llm=cfg.llm
        )

        return (
            jsonify(
                {
                    "bot_running": bot_running,
                    "version": version,
                    "config_path": str(resolved_config_path),
                    "started_at": started_at,
                    "uptime_sec": uptime_sec,
                    "muted_groups": muted_groups,
                    "status": {
                        "started_at": started_at,
                        "uptime_sec": uptime_sec,
                        "muted_groups": muted_groups,
                    },
                    "today_usage": today_usage,
                    "owner_transports": owner_transports,
                    "napcat_connection": _get_adapter_connection_status(cfg),
                    "dry_run": bool(cfg.napcat.dry_run),
                    "dry_run_groups": list(cfg.napcat.dry_run_groups),
                    "dry_run_overrides": dict(cfg.napcat.dry_run_overrides),
                    "sleep_enabled": sleep_enabled,
                    "in_sleep_window": in_sleep_window,
                    "sleep_start": cfg.sleep.start_time,
                    "sleep_end": cfg.sleep.end_time,
                    "director_model": director_model,
                    "bot": {
                        "name": cfg.napcat.bot_name.strip() or "Spectra",
                        "napcat_ws": f"ws://{cfg.napcat.host}:{cfg.napcat.port}",
                        "owner_qq": cfg.access.owner_qq or "",
                        "access_mode": cfg.access.group_mode,
                    },
                    "personas": {
                        "total": len(personas),
                        "bindings_count": len(bindings),
                        "default_persona_id": default_persona_id,
                    },
                    "stickers": {
                        "total": total_stickers,
                        "enabled": enabled_stickers,
                        "categories": len(categories),
                    },
                    "diaries": {
                        "total": len(all_diaries),
                        "latest": latest_diary,
                    },
                    "memories": memory_counts,
                    "traces": {
                        "enabled": cfg.trace.enabled,
                        **trace_res["stats"],
                    },
                    "features": {
                        "llm_model": cfg.llm.model,
                        "vision_enabled": cfg.vision.enabled,
                        "vision_model": cfg.vision.model,
                        "jev_mode": (
                            cfg.gate.proactive_mode if cfg.jev.enabled else "off"
                        ),
                        "memory_enabled": cfg.memory.enabled,
                        "stickers_enabled": cfg.stickers.enabled,
                        "poke_enabled": cfg.poke.enabled,
                        "proactive_enabled": cfg.proactive.enabled,
                        "diary_enabled": cfg.diary.enabled,
                        "signature_enabled": cfg.signature.enabled,
                        "web_search_enabled": cfg.web_search.enabled,
                        "sleep_enabled": sleep_enabled,
                        "director_model": director_model,
                    },
                }
            ),
            200,
        )

    def _enrich_user_affinity(
        raw_u: dict[str, Any],
        cfg: AppConfig,
    ) -> dict[str, Any]:
        aff_cfg = cfg.affinity
        uid = str(raw_u.get("user_id") or "").strip()
        updated_at = raw_u.get("affinity_updated_at")
        if cfg.access.is_owner(uid) and updated_at is None:
            eff_score = aff_cfg.owner_default_score
            eff_locked = aff_cfg.owner_auto_lock
        elif updated_at is None:
            eff_score = aff_cfg.default_score
            eff_locked = bool(raw_u.get("affinity_locked", False))
        else:
            eff_score = int(raw_u.get("affinity_score", aff_cfg.default_score))
            eff_locked = bool(raw_u.get("affinity_locked", False))
        snap = make_affinity_snapshot(
            uid,
            eff_score,
            locked=eff_locked,
            updated_at=updated_at,
            min_score=aff_cfg.min_score,
            max_score=aff_cfg.max_score,
        )
        return {
            **raw_u,
            "affinity_score": snap.score,
            "affinity_tier": snap.tier,
            "affinity_tier_label": snap.tier_label,
            "affinity_locked": snap.locked,
            "affinity_updated_at": snap.updated_at,
            "is_bot": bool(raw_u.get("is_bot", False)),
            "bot_evidence_count": int(raw_u.get("bot_evidence_count", 0) or 0),
            "is_bot_reason": str(raw_u.get("is_bot_reason") or ""),
            "is_bot_locked": bool(raw_u.get("is_bot_locked", False)),
            "is_owner": cfg.access.is_owner(uid),
        }

    async def _resolve_group_display_name(
        gid: str,
        *,
        replay_handle: ReplayRunHandle | None = None,
    ) -> str:
        clean_gid = str(gid or "").strip()
        if not clean_gid:
            return ""
        if replay_handle is not None:
            return str(replay_handle.group_names.get(clean_gid, "") or "").strip()
        fn = getattr(adapter, "get_group_name", None) if adapter is not None else None
        if callable(fn):
            try:
                raw = fn(clean_gid)
                if inspect.isawaitable(raw):
                    raw = await asyncio.wait_for(raw, timeout=1.0)
                if isinstance(raw, str):
                    return raw.strip()
            except Exception:
                return ""
        return ""

    @app.get("/api/memories")
    async def _get_memories() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        status = request.args.get("status", "active").strip() or "active"
        kind = request.args.get("kind", "").strip()
        visibility = request.args.get("visibility", "").strip()
        group_id = request.args.get("group_id", "").strip()
        user_id = request.args.get("user_id", "").strip()
        q = request.args.get("q", "").strip()
        try:
            limit = max(1, min(200, int(request.args.get("limit", "100"))))
        except ValueError:
            limit = 100

        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        replay_handle, replay_err = await _resolve_replay_handle(cfg=cfg)
        if replay_err is not None:
            return replay_err
        store = (
            replay_handle.memory_store
            if replay_handle is not None
            else await _get_memory_store()
        )
        result = await store.query_webui_memories(
            status=status,
            kind=kind,
            visibility=visibility,
            group_id=group_id,
            user_id=user_id,
            q=q,
            limit=limit,
        )
        aff_cfg = cfg.affinity
        result["users"] = [
            _enrich_user_affinity(raw_u, cfg) for raw_u in (result.get("users") or ())
        ]

        candidate_gids: list[str] = []
        seen_gids: set[str] = set()

        def _add_gid(raw_gid: Any) -> None:
            val = str(raw_gid or "").strip()
            if val and val not in seen_gids:
                seen_gids.add(val)
                candidate_gids.append(val)

        for row in result.get("available_groups") or ():
            if isinstance(row, Mapping):
                _add_gid(row.get("group_id"))
        for row in result.get("groups") or ():
            if isinstance(row, Mapping):
                _add_gid(row.get("group_id"))
        for row in result.get("items") or ():
            if isinstance(row, Mapping):
                _add_gid(row.get("source_group_id"))
        for row in result.get("jargon") or ():
            if isinstance(row, Mapping):
                _add_gid(row.get("group_id"))
        filter_opts = result.get("filter_options")
        if isinstance(filter_opts, Mapping):
            for raw_gid in filter_opts.get("group_ids") or ():
                _add_gid(raw_gid)
        _add_gid(group_id)

        resolved_names = await asyncio.gather(
            *(
                _resolve_group_display_name(gid, replay_handle=replay_handle)
                for gid in candidate_gids
            )
        )
        group_names: dict[str, str] = {
            gid: name
            for gid, name in zip(candidate_gids, resolved_names, strict=True)
            if name
        }
        result["available_groups"] = [
            {
                **row,
                "group_name": group_names.get(
                    str(row.get("group_id") or "").strip(), ""
                ),
            }
            for row in (result.get("available_groups") or ())
            if isinstance(row, Mapping)
        ]
        result["groups"] = [
            {
                **row,
                "group_name": group_names.get(
                    str(row.get("group_id") or "").strip(), ""
                ),
            }
            for row in (result.get("groups") or ())
            if isinstance(row, Mapping)
        ]

        resp_body: dict[str, Any] = {
            "enabled": cfg.memory.enabled,
            "affinity_config": {
                "enabled": aff_cfg.enabled,
                "min_score": aff_cfg.min_score,
                "max_score": aff_cfg.max_score,
                "default_score": aff_cfg.default_score,
            },
            "profile_limits": {
                "brief_max_chars": cfg.memory.user_brief_profile_max_chars,
                "detailed_max_chars": (cfg.memory.user_detailed_profile_max_chars),
            },
            **result,
            "group_names": group_names,
        }
        if replay_handle is not None:
            resp_body["read_only"] = True
            resp_body["run_id"] = replay_handle.run_id
        return jsonify(resp_body), 200

    @app.get("/api/profiles/group/<group_id>")
    async def _get_group_profile_detail(
        group_id: str,
    ) -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        gid = str(group_id or "").strip()
        if not gid:
            return _json_err(400, "Bad Request", "group_id 不能为空。")
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        store = (
            replay_handle.memory_store
            if replay_handle is not None
            else await _get_memory_store()
        )
        detail = await store.get_webui_group_profile_detail(gid)
        group_name = await _resolve_group_display_name(gid, replay_handle=replay_handle)
        detail = {**detail, "group_name": group_name}
        if replay_handle is not None:
            detail = {**detail, "read_only": True, "run_id": replay_handle.run_id}
        return jsonify(detail), 200

    @app.get("/api/profiles/user/<user_id>")
    async def _get_user_profile_detail(user_id: str) -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        uid = str(user_id or "").strip()
        if not uid:
            return _json_err(400, "Bad Request", "user_id 不能为空。")
        raw_scope = (request.args.get("scope", "group") or "group").strip().lower()
        if raw_scope not in {"group", "private"}:
            return _json_err(400, "Bad Request", "scope 仅支持 group 或 private。")
        group_id = request.args.get("group_id", "").strip()
        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        replay_handle, replay_err = await _resolve_replay_handle(cfg=cfg)
        if replay_err is not None:
            return replay_err
        store = (
            replay_handle.memory_store
            if replay_handle is not None
            else await _get_memory_store()
        )
        detail = await store.get_webui_user_profile_detail(
            uid,
            scope=raw_scope,
            group_id=group_id,
        )
        enriched = _enrich_user_affinity(detail, cfg)
        if raw_scope != "private":
            enriched.pop("detailed_profile", None)
            enriched.pop("private_notes", None)
        aff_cfg = cfg.affinity
        enriched["affinity_config"] = {
            "enabled": aff_cfg.enabled,
            "min_score": aff_cfg.min_score,
            "max_score": aff_cfg.max_score,
            "default_score": aff_cfg.default_score,
        }
        if replay_handle is not None:
            enriched["read_only"] = True
            enriched["run_id"] = replay_handle.run_id
        return jsonify(enriched), 200

    @app.post("/api/profiles/user/<user_id>/bot-status")
    async def _post_user_bot_status(
        user_id: str,
    ) -> Response | tuple[Response, int]:
        for guard in (_check_same_origin(), _check_auth()):
            if guard is not None:
                return guard
        uid = str(user_id or "").strip()
        if not uid:
            return _json_err(400, "Bad Request", "user_id 不能为空。")
        body = await request.get_json(silent=True)
        if not isinstance(body, dict):
            return _json_err(400, "Bad Request", "请求体必须为合法 JSON 对象。")
        raw_is_bot = body.get("is_bot")
        if not isinstance(raw_is_bot, bool):
            return _json_err(400, "Bad Request", "is_bot 必须为布尔值。")
        raw_locked = body.get("locked")
        if raw_locked is not None and not isinstance(raw_locked, bool):
            return _json_err(400, "Bad Request", "locked 必须为布尔值。")
        raw_reason = body.get("reason", "")
        if raw_reason is None:
            raw_reason = ""
        if not isinstance(raw_reason, str):
            return _json_err(400, "Bad Request", "reason 必须为字符串。")

        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        is_owner = cfg.access.is_owner(uid)
        if is_owner and raw_is_bot:
            return _json_err(400, "Bad Request", "不能将主人账号标记为外部机器人。")

        store = await _get_memory_store()
        await store.set_user_bot_status(
            uid,
            is_bot=raw_is_bot,
            reason=raw_reason.strip(),
            locked=raw_locked,
            reset_evidence=(not raw_is_bot),
            respect_lock=False,
        )
        (
            is_bot,
            evidence_count,
            is_bot_reason,
            is_bot_locked,
        ) = await store.get_user_bot_status(uid)
        return (
            jsonify(
                {
                    "ok": True,
                    "user_id": uid,
                    "is_bot": is_bot,
                    "bot_evidence_count": evidence_count,
                    "is_bot_reason": is_bot_reason,
                    "is_bot_locked": is_bot_locked,
                    "is_owner": is_owner,
                }
            ),
            200,
        )

    @app.put("/api/memories/users/<user_id>/affinity")
    async def _put_user_affinity(user_id: str) -> Response | tuple[Response, int]:
        for guard in (_check_same_origin(), _check_auth()):
            if guard is not None:
                return guard
        uid = str(user_id or "").strip()
        if not uid or not (uid.isascii() and uid.isdigit()):
            return _json_err(400, "Bad Request", "user_id 必须为纯数字 QQ 号。")
        body = await request.get_json(silent=True)
        if not isinstance(body, dict):
            return _json_err(400, "Bad Request", "请求体必须为合法 JSON 对象。")
        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        aff_cfg = cfg.affinity
        raw_score = body.get("affinity_score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, int):
            return _json_err(400, "Bad Request", "affinity_score 必须为整数。")
        if not (aff_cfg.min_score <= raw_score <= aff_cfg.max_score):
            return _json_err(
                400,
                "Bad Request",
                (
                    f"affinity_score 必须在 "
                    f"[{aff_cfg.min_score}, {aff_cfg.max_score}] 范围内。"
                ),
            )
        raw_locked = body.get("affinity_locked")
        if not isinstance(raw_locked, bool):
            return _json_err(400, "Bad Request", "affinity_locked 必须为布尔值。")
        store = await _get_memory_store()
        profile = await store.set_user_affinity(
            uid,
            raw_score,
            locked=raw_locked,
            min_score=aff_cfg.min_score,
            max_score=aff_cfg.max_score,
        )
        snap = make_affinity_snapshot(
            profile.user_id,
            profile.affinity_score,
            locked=profile.affinity_locked,
            updated_at=profile.affinity_updated_at,
            min_score=aff_cfg.min_score,
            max_score=aff_cfg.max_score,
        )
        return (
            jsonify(
                {
                    "ok": True,
                    "user_id": snap.user_id,
                    "affinity_score": snap.score,
                    "affinity_tier": snap.tier,
                    "affinity_tier_label": snap.tier_label,
                    "affinity_locked": snap.locked,
                    "affinity_updated_at": snap.updated_at,
                }
            ),
            200,
        )

    def _json_err(status: int, error: str, detail: str) -> tuple[Response, int]:
        return jsonify({"error": error, "detail": detail}), status

    def _compute_session_policy_mode(cfg: AppConfig, session_key: str) -> str:
        raw = str(session_key or "").strip()
        if not raw or ":" not in raw:
            return "live"
        if not cfg.access.is_session_allowed(raw):
            return "disabled"
        kind, tid = raw.split(":", 1)
        kind = kind.strip().lower()
        tid = tid.strip()
        gid = tid if kind == "group" else None
        uid = tid if kind == "private" else None
        if cfg.napcat.is_dry_run(gid, user_id=uid, session_key=raw):
            return "dry_run"
        return "live"

    @app.get("/api/chats")
    async def _get_chats() -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        chat_type = request.args.get("chat_type", "all").strip().lower() or "all"
        if chat_type not in {"all", "group", "private"}:
            return _json_err(
                400, "Bad Request", "chat_type 仅支持 all、group 或 private。"
            )
        q = request.args.get("q", "").strip()
        try:
            limit = max(1, min(200, int(request.args.get("limit", "100"))))
        except ValueError:
            limit = 100

        cfg = await asyncio.to_thread(_load_standalone_app_config, resolved_config_path)
        replay_handle, replay_err = await _resolve_replay_handle(cfg=cfg)
        if replay_err is not None:
            return replay_err
        msg_store = (
            replay_handle.message_store
            if replay_handle is not None
            else await _get_message_store()
        )
        raw_sessions = await msg_store.list_chat_sessions(
            chat_type=chat_type, q="", limit=max(limit * 2, 200) if q else limit
        )
        bot_name = cfg.napcat.bot_name.strip() or "Spectra"

        async def _resolve_name(sess: dict[str, Any]) -> str:
            is_grp = sess["chat_type"] == "group"
            tid = str(sess.get("group_id" if is_grp else "user_id") or "")
            if replay_handle is not None:
                if is_grp:
                    gname = replay_handle.group_names.get(tid, "").strip()
                    if gname:
                        return gname
                    return f"群 {tid}" if tid else sess["session_key"]
                last = str(sess.get("last_sender_name") or "").strip()
                return (
                    last
                    if (last and last != bot_name)
                    else (tid or sess["session_key"])
                )
            fn = getattr(
                adapter, "get_group_name" if is_grp else "get_user_nickname", None
            )
            if adapter is not None and tid and callable(fn):
                try:
                    name = await asyncio.wait_for(fn(tid), timeout=1.0)
                    if isinstance(name, str) and name.strip():
                        return name.strip()
                except Exception:
                    pass
            if is_grp:
                return f"群 {tid}" if tid else sess["session_key"]
            last = str(sess.get("last_sender_name") or "").strip()
            return last if (last and last != bot_name) else (tid or sess["session_key"])

        names = await asyncio.gather(*(_resolve_name(s) for s in raw_sessions))
        needle, enriched = q.lower(), []
        mute_map = {} if replay_handle is not None else _get_muted_groups_map()
        has_mute_summary = bool(
            adapter is not None and hasattr(adapter, "get_muted_groups_summary")
        )
        mute_fn = (
            None
            if replay_handle is not None or has_mute_summary
            else (
                getattr(adapter, "is_group_muted", None)
                if adapter is not None
                else None
            )
        )
        for sess, display_name in zip(raw_sessions, names, strict=True):
            gid = sess.get("group_id")
            gid_str = str(gid).strip() if gid is not None else ""
            uid = sess.get("user_id")
            skey = sess.get("session_key")
            skey_str = str(skey or "")
            mute_info = mute_map.get(gid_str) if gid_str else None
            is_muted = bool(
                mute_info is not None
                or (gid_str and callable(mute_fn) and mute_fn(gid_str))
            )
            is_disabled = (
                False
                if replay_handle is not None
                else (not cfg.access.is_session_allowed(skey_str))
            )
            policy_mode = (
                "live"
                if replay_handle is not None
                else _compute_session_policy_mode(cfg, skey_str)
            )
            is_owner_dm = (
                False
                if replay_handle is not None
                else (not gid and cfg.access.is_owner(str(uid or "")))
            )
            can_disable = (
                False
                if replay_handle is not None
                else (
                    bool(gid)
                    or (
                        not cfg.access.is_owner(str(uid or ""))
                        and not cfg.access.is_admin(str(uid or ""))
                    )
                )
            )
            item = {
                **sess,
                "display_name": display_name,
                "is_muted": is_muted,
                "mute": mute_info,
                "is_dry_run": (
                    False
                    if replay_handle is not None
                    else bool(
                        cfg.napcat.is_dry_run(
                            gid,
                            user_id=None if gid else uid,
                            session_key=skey,
                        )
                    )
                ),
                "dry_run_override": (
                    None
                    if replay_handle is not None
                    else cfg.napcat.dry_run_overrides.get(skey_str)
                ),
                "mode": policy_mode,
                "disabled": is_disabled,
                "is_owner": is_owner_dm,
                "can_disable": can_disable,
            }
            if needle:
                hay = " ".join(
                    str(item.get(k) or "")
                    for k in (
                        "session_key",
                        "display_name",
                        "group_id",
                        "user_id",
                        "last_sender_name",
                        "last_content",
                    )
                ).lower()
                if needle not in hay:
                    continue
            enriched.append(item)
            if len(enriched) >= limit:
                break
        resp_body: dict[str, Any] = {"sessions": enriched, "total": len(enriched)}
        if replay_handle is not None:
            resp_body["read_only"] = True
            resp_body["run_id"] = replay_handle.run_id
        return jsonify(resp_body), 200

    @app.post("/api/groups/<group_id>/mute/recheck")
    async def _recheck_group_mute(group_id: str) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        gid = str(group_id or "").strip()
        if not gid or not gid.isdigit() or gid == "0":
            return _json_err(400, "Bad Request", "无效的群号（仅允许纯数字）。")
        sync_fn = (
            getattr(adapter, "sync_group_mute", None) if adapter is not None else None
        )
        if not callable(sync_fn):
            return _json_err(503, "Service Unavailable", "NapCat 适配器不可用。")
        try:
            res = sync_fn(gid, on_send_failure=False)
            if inspect.isawaitable(res):
                await asyncio.wait_for(res, timeout=10.0)
        except TimeoutError:
            return _json_err(504, "Gateway Timeout", "重新检测群禁言状态超时。")
        except Exception as exc:
            return _json_err(502, "Bad Gateway", f"重新检测群禁言状态失败：{exc}")
        mute_info = _get_muted_groups_map().get(gid)
        return (
            jsonify(
                {
                    "ok": True,
                    "group_id": gid,
                    "is_muted": bool(mute_info is not None),
                    "mute": mute_info,
                }
            ),
            200,
        )

    @app.delete("/api/groups/<group_id>/mute")
    async def _force_clear_group_mute(
        group_id: str,
    ) -> Response | tuple[Response, int]:
        csrf_denied = _check_same_origin()
        if csrf_denied is not None:
            return csrf_denied
        denied = _check_auth()
        if denied is not None:
            return denied
        gid = str(group_id or "").strip()
        if not gid or not gid.isdigit() or gid == "0":
            return _json_err(400, "Bad Request", "无效的群号（仅允许纯数字）。")
        clear_fn = (
            getattr(adapter, "force_clear_group_mute", None)
            if adapter is not None
            else None
        )
        if not callable(clear_fn):
            return _json_err(503, "Service Unavailable", "NapCat 适配器不可用。")
        try:
            res = clear_fn(gid)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            return _json_err(500, "Internal Server Error", f"强制解除群禁言失败：{exc}")
        return (
            jsonify(
                {
                    "ok": True,
                    "group_id": gid,
                    "is_muted": False,
                    "mute": None,
                }
            ),
            200,
        )

    @app.get("/api/chats/<session_key>/messages")
    async def _get_chat_messages(session_key: str) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        parsed = _parse_chat_session_key(session_key)
        if parsed is None:
            return _json_err(
                400,
                "Bad Request",
                "session_key 格式必须为 group:<id> 或 private:<id>。",
            )
        _, gid, uid = parsed
        before_raw = request.args.get("before_id", "").strip()
        try:
            before_id = int(before_raw) if before_raw else None
        except ValueError:
            return _json_err(400, "Bad Request", "before_id 必须为整数。")
        after_raw = request.args.get("after_id", "").strip()
        try:
            after_id = int(after_raw) if after_raw else None
        except ValueError:
            return _json_err(400, "Bad Request", "after_id 必须为非负整数。")
        if after_id is not None and after_id < 0:
            return _json_err(400, "Bad Request", "after_id 必须为非负整数。")
        if before_id is not None and after_id is not None:
            return _json_err(400, "Bad Request", "after_id 与 before_id 不能同时提供。")
        since_raw = request.args.get("since_msg_id", "").strip()
        try:
            since_msg_id = int(since_raw) if since_raw else None
        except ValueError:
            return _json_err(400, "Bad Request", "since_msg_id 必须为非负整数。")
        if since_msg_id is not None and since_msg_id < 0:
            return _json_err(400, "Bad Request", "since_msg_id 必须为非负整数。")
        try:
            limit = max(1, min(100, int(request.args.get("limit", "50"))))
        except ValueError:
            limit = 50
        q = request.args.get("q", "").strip()

        cfg = await asyncio.to_thread(_load_standalone_app_config, resolved_config_path)
        replay_handle, replay_err = await _resolve_replay_handle(cfg=cfg)
        if replay_err is not None:
            return replay_err
        sk = session_key.strip()
        msg_store = (
            replay_handle.message_store
            if replay_handle is not None
            else await _get_message_store()
        )
        if after_id is not None:
            records = await msg_store.get_chat_messages_after(
                sk, after_id, limit=limit, q=q
            )
            inc_messages = [
                {
                    "id": rec.id,
                    "msg_uuid": rec.msg_uuid,
                    "group_id": rec.group_id,
                    "user_id": rec.user_id,
                    "sender_name": rec.sender_name,
                    "role": rec.role,
                    "content": rec.content,
                    "created_at": rec.created_at,
                    "platform_message_id": rec.platform_message_id,
                    "reply_to_message_id": rec.reply_to_message_id,
                    "media": list(rec.media),
                    "group_seq": rec.group_seq,
                    "topic_id": rec.topic_id,
                    "is_dry_run": rec.is_dry_run,
                    "recalled": rec.recalled,
                }
                for rec in records
            ]
            latest_id = inc_messages[-1]["id"] if inc_messages else after_id
            page: dict[str, Any] = {
                "messages": inc_messages,
                "has_more": False,
                "oldest_id": inc_messages[0]["id"] if inc_messages else None,
                "newest_id": inc_messages[-1]["id"] if inc_messages else None,
                "latest_id": latest_id,
                "incremental": True,
            }
            range_max = max(after_id, latest_id)
            if range_max > 0:
                if since_msg_id is not None:
                    range_min = min(since_msg_id, range_max)
                elif after_id > 0:
                    range_min = after_id
                else:
                    range_min = inc_messages[0]["id"] if inc_messages else range_max
            else:
                range_min = 0
            msg_id_set: set[int] = set()
        else:
            page = await msg_store.get_chat_messages_page(
                group_id=gid, user_id=uid, before_id=before_id, limit=limit, q=q
            )
            msg_ids = [int(m["id"]) for m in page["messages"]]
            msg_id_set = set(msg_ids)
            range_min = min(msg_ids) if msg_ids else 0
            range_max = max(msg_ids) if msg_ids else 0

        user_uids = list(
            dict.fromkeys(
                str(m.get("user_id") or "").strip()
                for m in page["messages"]
                if m.get("role") != "assistant" and str(m.get("user_id") or "").strip()
            )
        )
        bot_flags: dict[str, bool] = {}
        if user_uids:
            if replay_handle is not None:
                mem_store: MemoryStore | None = replay_handle.memory_store
            else:
                mem_store = memory_store or owned_memory_store
                if mem_store is None and message_store is None:
                    mem_store = await _get_memory_store()
            if mem_store is not None and hasattr(mem_store, "get_user_bot_flags"):
                bot_flags = await mem_store.get_user_bot_flags(user_uids)
        for m in page["messages"]:
            if m.get("role") == "assistant":
                m["sender_is_bot"] = False
            else:
                m["sender_is_bot"] = bool(
                    bot_flags.get(str(m.get("user_id") or "").strip(), False)
                )

        def _matches_msg(mid: Any) -> bool:
            if not isinstance(mid, int):
                return False
            if after_id is not None:
                return range_max > 0 and range_min <= mid <= range_max
            return mid in msg_id_set

        traces: list[dict[str, Any]] = []
        seen_tids: set[str] = set()
        has_scope = range_max > 0 if after_id is not None else bool(msg_id_set)
        if has_scope:
            tp_store = (
                replay_handle.trace_payload_store
                if replay_handle is not None
                else await _get_trace_payload_store()
            )
            summaries = (
                await tp_store.list_summaries_for_session_range(
                    sk, range_min, range_max
                )
                if after_id is not None
                else await tp_store.list_summaries_for_session_msgs(
                    sk, list(msg_id_set)
                )
            )
            for summary in summaries:
                tid = str(summary.get("trace_id") or "").strip()
                if tid and tid not in seen_tids:
                    seen_tids.add(tid)
                    traces.append(summary)
            if replay_handle is None:
                trace_path = _resolve_relative_path(
                    cfg.trace.path, resolved_config_path.parent
                )
                recent = await asyncio.to_thread(
                    read_recent_traces, trace_path, session_key=sk, limit=200
                )
                for idx, rec in enumerate(reversed(recent.get("entries") or [])):
                    if rec.get("session_key") != sk:
                        continue
                    reply_id, batch_ids = (
                        rec.get("reply_db_id"),
                        rec.get("batch_db_ids") or [],
                    )
                    if not (
                        _matches_msg(reply_id)
                        or (
                            isinstance(batch_ids, list)
                            and any(_matches_msg(m) for m in batch_ids)
                        )
                    ):
                        continue
                    tid = (
                        str(rec.get("trace_id") or "").strip()
                        or f"legacy:{rec.get('timestamp', '')}:{idx}"
                    )
                    if tid not in seen_tids:
                        seen_tids.add(tid)
                        traces.append(
                            rec
                            if rec.get("trace_id")
                            else {**rec, "trace_id": tid, "has_payload": False}
                        )

        traces_by_msg_id: dict[str, list[str]] = {}
        for tr in traces:
            tid = str(tr.get("trace_id") or "").strip()
            if not tid:
                continue
            linked = [
                mid
                for mid in (
                    [tr.get("reply_db_id")] + list(tr.get("batch_db_ids") or [])
                )
                if _matches_msg(mid)
            ]
            for mid in dict.fromkeys(linked):
                bucket = traces_by_msg_id.setdefault(str(mid), [])
                if tid not in bucket:
                    bucket.append(tid)

        tids = [
            t
            for t in dict.fromkeys(
                str(tr.get("trace_id") or "").strip() for tr in traces
            )
            if t and not t.startswith("legacy:")
        ]
        mc_store_for_badges = (
            replay_handle.model_call_store
            if replay_handle is not None
            else (await _get_model_call_store() if tids else None)
        )
        call_badges_by_trace_id = (
            await asyncio.to_thread(mc_store_for_badges.get_badges_by_trace_ids, tids)
            if tids and mc_store_for_badges is not None
            else {}
        )
        for msg in page["messages"]:
            seen_cids: set[int] = set()
            msg["call_badges"] = [
                b
                for t in traces_by_msg_id.get(str(msg["id"]), ())
                for b in call_badges_by_trace_id.get(t, ())
                if (cid := int(b["id"])) not in seen_cids and not seen_cids.add(cid)
            ]

        episodes: list[dict[str, Any]] = []
        if has_scope and gid is None:
            sess_store = (
                replay_handle.session_store
                if replay_handle is not None
                else await _get_session_store()
            )
            episodes = await sess_store.list_episodes_for_range(
                sk,
                range_min,
                range_max,
            )

        topic_by_msg_id: dict[str, int] = (
            await _query_topic_by_msg_id(msg_store, gid, range_min, range_max)
            if gid is not None and after_id is not None and has_scope
            else {}
        )
        msg_topic_ids = [
            int(m["topic_id"])
            for m in page["messages"]
            if isinstance(m.get("topic_id"), int)
        ]
        if topic_by_msg_id:
            msg_topic_ids.extend(topic_by_msg_id.values())
        topics = (
            await _query_chat_topics(msg_store, sk, msg_topic_ids)
            if gid is not None
            else []
        )

        resp_payload: dict[str, Any] = {
            **page,
            "session_key": sk,
            "bot_name": cfg.napcat.bot_name.strip() or "Spectra",
            "bot_self_id": (
                None
                if replay_handle is not None
                else (
                    getattr(adapter, "self_id", None) if adapter is not None else None
                )
            ),
            "traces": traces,
            "traces_by_msg_id": traces_by_msg_id,
            "call_badges_by_trace_id": call_badges_by_trace_id,
            "episodes": episodes,
            "topics": topics,
            "topic_by_msg_id": topic_by_msg_id,
        }
        if replay_handle is not None:
            resp_payload["read_only"] = True
            resp_payload["run_id"] = replay_handle.run_id
        return jsonify(resp_payload), 200

    @app.get("/api/media/<sha256>")
    async def _get_cached_media(sha256: str) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            return _json_err(
                400,
                "Bad Request",
                "无效的媒体哈希，必须为 64 位小写十六进制 SHA-256。",
            )
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        found: tuple[Path, str] | None = None
        if (
            replay_handle is not None
            and replay_handle.dataset_media_cache_dir is not None
        ):
            ds_cache_dir = replay_handle.dataset_media_cache_dir
            ds_found = await asyncio.to_thread(
                find_cached_media_file, ds_cache_dir, sha256
            )
            if ds_found is not None:
                ds_file_path, ds_mime = ds_found
                try:
                    if ds_file_path.resolve().is_relative_to(ds_cache_dir.resolve()):
                        found = (ds_file_path, ds_mime)
                except OSError:
                    found = None
        if found is None:
            cache_dir = await _resolve_media_cache_dir()
            live_found = await asyncio.to_thread(
                find_cached_media_file, cache_dir, sha256
            )
            if live_found is not None and cache_dir is not None:
                live_file_path, live_mime = live_found
                try:
                    if live_file_path.resolve().is_relative_to(cache_dir.resolve()):
                        found = (live_file_path, live_mime)
                except OSError:
                    found = None
        if found is None:
            return _json_err(404, "Not Found", "未找到对应的缓存媒体文件。")
        file_path, mime_type = found
        try:
            raw_bytes = await asyncio.to_thread(file_path.read_bytes)
        except OSError:
            return _json_err(404, "Not Found", "缓存媒体文件无法读取。")
        return Response(
            raw_bytes,
            status=200,
            content_type=mime_type,
            headers={
                "Cache-Control": "private, max-age=86400",
                "Content-Security-Policy": _SANDBOX_MEDIA_CSP,
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/chats/messages/by-uuid/<msg_uuid>")
    async def _get_chat_message_by_uuid(
        msg_uuid: str,
    ) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        cleaned_uuid = msg_uuid.strip()
        if not cleaned_uuid:
            return _json_err(404, "Not Found", "未找到对应的消息记录。")
        cfg = await asyncio.to_thread(_load_standalone_app_config, resolved_config_path)
        replay_handle, replay_err = await _resolve_replay_handle(cfg=cfg)
        if replay_err is not None:
            return replay_err
        msg_store = (
            replay_handle.message_store
            if replay_handle is not None
            else await _get_message_store()
        )
        rec = await msg_store.get_message_by_uuid(cleaned_uuid)
        if rec is None:
            return _json_err(404, "Not Found", "未找到对应的消息记录。")
        session_key = (
            f"group:{rec.group_id}"
            if rec.group_id is not None
            else f"private:{rec.user_id}"
        )
        resp_body: dict[str, Any] = {
            "msg_uuid": rec.msg_uuid,
            "session_key": session_key,
            "message": {
                "id": rec.id,
                "msg_uuid": rec.msg_uuid,
                "group_id": rec.group_id,
                "user_id": rec.user_id,
                "sender_name": rec.sender_name,
                "role": rec.role,
                "content": rec.content,
                "created_at": rec.created_at,
                "platform_message_id": rec.platform_message_id,
                "reply_to_message_id": rec.reply_to_message_id,
                "media": list(rec.media),
                "group_seq": rec.group_seq,
                "topic_id": rec.topic_id,
                "is_dry_run": rec.is_dry_run,
                "recalled": rec.recalled,
            },
        }
        if replay_handle is not None:
            resp_body["read_only"] = True
            resp_body["run_id"] = replay_handle.run_id
        return jsonify(resp_body), 200

    def _read_begin_dialogs_from_sqlite_file(db_path: Path) -> list[tuple[str, ...]]:
        if not db_path.exists() or not db_path.is_file():
            return []
        uri = build_readonly_sqlite_uri(db_path, immutable=False)
        conn = sqlite3.connect(uri, uri=True)
        try:
            rows = conn.execute("SELECT begin_dialogs FROM personas").fetchall()
            out: list[tuple[str, ...]] = []
            for (raw,) in rows:
                if not isinstance(raw, str):
                    continue
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    continue
                if (
                    isinstance(parsed, list)
                    and len(parsed) >= 2
                    and len(parsed) % 2 == 0
                    and all(isinstance(x, str) and x.strip() for x in parsed)
                ):
                    out.append(tuple(x.strip() for x in parsed))
            return out
        except sqlite3.Error:
            return []
        finally:
            conn.close()

    async def _get_known_begin_dialogs(
        replay_handle: ReplayRunHandle | None = None,
    ) -> list[tuple[str, ...]]:
        dialogs: list[tuple[str, ...]] = []
        seen: set[tuple[str, ...]] = set()
        if replay_handle is not None:
            try:
                replay_personas = await PersonaStore(replay_handle.db).list_personas()
                for p in replay_personas:
                    if p.begin_dialogs and p.begin_dialogs not in seen:
                        seen.add(p.begin_dialogs)
                        dialogs.append(p.begin_dialogs)
            except Exception:
                pass
        p_store = persona_store or owned_persona_store
        if p_store is not None:
            try:
                for p in await p_store.list_personas():
                    if p.begin_dialogs and p.begin_dialogs not in seen:
                        seen.add(p.begin_dialogs)
                        dialogs.append(p.begin_dialogs)
            except Exception:
                pass
        elif owned_db is not None:
            try:
                for p in await PersonaStore(owned_db).list_personas():
                    if p.begin_dialogs and p.begin_dialogs not in seen:
                        seen.add(p.begin_dialogs)
                        dialogs.append(p.begin_dialogs)
            except Exception:
                pass
        else:
            try:
                db_path, _ = await asyncio.to_thread(
                    _load_persona_storage_paths,
                    resolved_config_path,
                )
                for bd in await asyncio.to_thread(
                    _read_begin_dialogs_from_sqlite_file, db_path
                ):
                    if bd not in seen:
                        seen.add(bd)
                        dialogs.append(bd)
            except Exception:
                pass
        return dialogs

    def _enrich_model_call_begin_dialogs(
        call: Mapping[str, Any],
        known_dialogs: Sequence[Sequence[str]],
    ) -> dict[str, Any]:
        out = dict(call)
        req_obj = out.get("request")
        req_msgs = req_obj.get("messages") if isinstance(req_obj, Mapping) else None
        if (
            isinstance(req_msgs, Sequence)
            and not isinstance(req_msgs, (str, bytes, bytearray))
            and known_dialogs
        ):
            out["begin_dialogs_count"] = detect_begin_dialogs_prefix_count(
                req_msgs, known_dialogs
            )
        else:
            out["begin_dialogs_count"] = 0
        return out

    @app.get("/api/traces/<trace_id>")
    @app.get("/api/traces/<trace_id>/payload")
    async def _get_trace_payload(trace_id: str) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        tp_store = (
            replay_handle.trace_payload_store
            if replay_handle is not None
            else await _get_trace_payload_store()
        )
        mc_store = (
            replay_handle.model_call_store
            if replay_handle is not None
            else await _get_model_call_store()
        )
        data = await tp_store.get_payload(trace_id)
        calls = await asyncio.to_thread(
            mc_store.get_calls_by_trace_id, trace_id, include_payload=True
        )
        if data is None and not calls:
            return _json_err(404, "Not Found", "未找到对应的追踪载荷记录。")

        known_dialogs = await _get_known_begin_dialogs(replay_handle)
        enriched_calls = [
            _enrich_model_call_begin_dialogs(c, known_dialogs) for c in calls
        ]
        if data is not None:
            out_data = dict(data)
            raw_payload = out_data.get("payload")
            if isinstance(raw_payload, Mapping):
                payload_copy = dict(raw_payload)
                raw_ctx = payload_copy.get("context")
                if isinstance(raw_ctx, Mapping):
                    ctx_copy = dict(raw_ctx)
                    existing_bdc = ctx_copy.get("begin_dialogs_count")
                    if not (
                        isinstance(existing_bdc, int)
                        and not isinstance(existing_bdc, bool)
                        and existing_bdc >= 0
                    ):
                        llm_msgs = ctx_copy.get("llm_input_messages")
                        if isinstance(llm_msgs, Sequence) and not isinstance(
                            llm_msgs, (str, bytes, bytearray)
                        ):
                            ctx_copy["begin_dialogs_count"] = (
                                detect_begin_dialogs_prefix_count(
                                    llm_msgs, known_dialogs
                                )
                            )
                        else:
                            ctx_copy["begin_dialogs_count"] = 0
                    payload_copy["context"] = ctx_copy
                    out_data["payload"] = payload_copy
            return jsonify({**out_data, "model_calls": enriched_calls}), 200
        return jsonify({"trace_id": trace_id, "model_calls": enriched_calls}), 200

    @app.get("/api/model-calls")
    async def _get_model_calls() -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        truthy = {"1", "true", "yes"}
        try:
            limit = max(1, min(200, int(request.args.get("limit", "50"))))
        except ValueError:
            limit = 50
        before_raw = request.args.get("before_id", "").strip()
        try:
            before_id = int(before_raw) if before_raw else None
        except ValueError:
            return _json_err(400, "Bad Request", "before_id 必须为整数。")
        mc_store = (
            replay_handle.model_call_store
            if replay_handle is not None
            else await _get_model_call_store()
        )
        rows = await asyncio.to_thread(
            mc_store.list_calls,
            session_key=request.args.get("session_key", "").strip() or None,
            background_only=request.args.get("background_only", "").strip().lower()
            in truthy,
            scene=request.args.get("scene", "").strip() or None,
            status=request.args.get("status", "").strip() or None,
            errors_only=request.args.get("errors_only", "").strip().lower() in truthy,
            limit=limit + 1,
            before_id=before_id,
        )
        has_more, calls = len(rows) > limit, rows[:limit]
        next_before = calls[-1]["id"] if has_more and calls else None
        resp_body: dict[str, Any] = {
            "calls": calls,
            "has_more": has_more,
            "next_before_id": next_before,
        }
        if replay_handle is not None:
            resp_body["read_only"] = True
            resp_body["run_id"] = replay_handle.run_id
        return jsonify(resp_body), 200

    @app.get("/api/model-calls/<int:call_id>")
    async def _get_model_call_detail(call_id: int) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        mc_store = (
            replay_handle.model_call_store
            if replay_handle is not None
            else await _get_model_call_store()
        )
        detail = await asyncio.to_thread(mc_store.get_call_detail, call_id)
        if detail is None:
            return _json_err(404, "Not Found", "未找到对应的模型调用记录。")
        known_dialogs = await _get_known_begin_dialogs(replay_handle)
        return jsonify(_enrich_model_call_begin_dialogs(detail, known_dialogs)), 200

    @app.get("/api/diaries/<diary_date>/traces")
    async def _get_diary_traces(diary_date: str) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        target = str(diary_date or "").strip()
        if not _is_valid_diary_date(target):
            return _json_err(400, "Bad Request", "日记日期格式必须为 YYYY-MM-DD。")
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        mc_store = (
            replay_handle.model_call_store
            if replay_handle is not None
            else await _get_model_call_store()
        )
        runs = await asyncio.to_thread(mc_store.list_diary_trace_runs, target)
        resp_body: dict[str, Any] = {
            "diary_date": target,
            "runs": runs,
        }
        if replay_handle is not None:
            resp_body["read_only"] = True
            resp_body["run_id"] = replay_handle.run_id
        return jsonify(resp_body), 200

    @app.get("/api/profiles/traces")
    async def _get_profile_traces() -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        session_key = request.args.get("session_key", "").strip()
        if not session_key:
            return _json_err(400, "Bad Request", "缺少 session_key 参数。")
        try:
            limit = max(1, min(100, int(request.args.get("limit", "40"))))
        except ValueError:
            limit = 40
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err
        mc_store = (
            replay_handle.model_call_store
            if replay_handle is not None
            else await _get_model_call_store()
        )
        runs = await asyncio.to_thread(
            mc_store.list_profile_trace_runs,
            session_key,
            limit=limit,
        )
        resp_body: dict[str, Any] = {
            "session_key": session_key,
            "runs": runs,
        }
        if replay_handle is not None:
            resp_body["read_only"] = True
            resp_body["run_id"] = replay_handle.run_id
        return jsonify(resp_body), 200

    @app.get("/api/eval/datasets")
    async def _list_eval_datasets() -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        from spectra.eval_replay import list_datasets

        target_eval_dir = await _resolve_eval_dir()
        datasets = await asyncio.to_thread(list_datasets, target_eval_dir)
        return jsonify({"datasets": datasets, "total": len(datasets)}), 200

    @app.get("/api/eval/runs")
    async def _list_eval_runs() -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        from spectra.eval_replay import list_runs

        target_eval_dir = await _resolve_eval_dir()
        runs = await asyncio.to_thread(list_runs, target_eval_dir)
        return jsonify({"runs": runs, "total": len(runs)}), 200

    @app.get("/api/eval/runs/<run_id>")
    async def _get_eval_run(run_id: str) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        from spectra.eval_replay import inspect_run

        target_eval_dir = await _resolve_eval_dir()
        try:
            meta = await asyncio.to_thread(
                inspect_run, run_id, eval_dir=target_eval_dir
            )
        except ValueError as exc:
            return _json_err(400, "Bad Request", str(exc))
        except FileNotFoundError:
            return _json_err(404, "Not Found", f"未找到回放记录：{run_id}")
        return jsonify(meta), 200

    @app.delete("/api/eval/runs/<run_id>")
    async def _delete_eval_run(run_id: str) -> Response | tuple[Response, int]:
        for guard in (_check_same_origin(), _check_auth()):
            if guard is not None:
                return guard
        from spectra.eval_replay import (
            inspect_run,
            resolve_eval_subdir,
            validate_eval_id,
        )

        target_eval_dir = await _resolve_eval_dir()
        try:
            safe_id = validate_eval_id(run_id)
            run_dir = resolve_eval_subdir(target_eval_dir, "runs", safe_id)
        except ValueError as exc:
            return _json_err(400, "Bad Request", str(exc))
        if not run_dir.exists() or not run_dir.is_dir():
            return _json_err(404, "Not Found", f"未找到回放记录：{safe_id}")
        meta_path = run_dir / "meta.json"
        if meta_path.is_file():
            try:
                meta = await asyncio.to_thread(
                    inspect_run, safe_id, eval_dir=target_eval_dir
                )
            except (OSError, ValueError):
                meta = {}
            if str(meta.get("status") or "").strip().lower() == "running":
                return _json_err(409, "Conflict", "运行中的回放任务禁止删除。")
        await replay_registry.evict(safe_id)
        await asyncio.to_thread(shutil.rmtree, run_dir)
        return jsonify({"ok": True, "run_id": safe_id}), 200

    @app.get("/api/avatar/<kind>/<target_id>")
    async def _get_avatar(kind: str, target_id: str) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        ck, cid = kind.strip().lower(), target_id.strip()
        if ck not in {"user", "group"} or not cid:
            return _json_err(
                400, "Bad Request", "头像类型仅支持 user 或 group，且目标 ID 不能为空。"
            )
        key = (ck, cid)
        if (cached := avatar_cache.get(key)) is not None:
            avatar_cache.move_to_end(key)
            return Response(
                cached[0],
                status=200,
                mimetype=cached[1],
                headers={
                    "Cache-Control": "private, max-age=3600",
                    "Content-Security-Policy": _SANDBOX_MEDIA_CSP,
                    "X-Content-Type-Options": "nosniff",
                },
            )
        if cid.isascii() and cid.isdigit() and 5 <= len(cid) <= 15:
            current_url = (
                f"https://q1.qlogo.cn/g?b=qq&nk={cid}&s=100"
                if ck == "user"
                else f"https://p.qlogo.cn/gh/{cid}/{cid}/100"
            )
            try:
                client = _get_avatar_client()
                fetched_bytes: bytes | None = None
                fetched_ct = ""
                for _ in range(_AVATAR_MAX_REDIRECTS + 1):
                    parsed_cur = urlsplit(current_url)
                    if parsed_cur.scheme not in {
                        "http",
                        "https",
                    } or not _is_allowed_avatar_host(parsed_cur.hostname):
                        break
                    async with client.stream("GET", current_url) as resp:
                        if resp.status_code in {301, 302, 303, 307, 308}:
                            loc = resp.headers.get("location", "").strip()
                            if not loc:
                                break
                            current_url = urljoin(current_url, loc)
                            continue
                        ct = (
                            resp.headers.get("content-type", "")
                            .split(";", 1)[0]
                            .strip()
                            .lower()
                        )
                        if (
                            resp.status_code != 200
                            or ct not in _SAFE_RASTER_IMAGE_MIMES
                        ):
                            break
                        raw_cl = resp.headers.get("content-length", "").strip()
                        if raw_cl.isdigit() and int(raw_cl) > _AVATAR_MAX_BYTES:
                            break
                        chunks: list[bytes] = []
                        total_len = 0
                        too_large = False
                        async for chunk in resp.aiter_bytes():
                            total_len += len(chunk)
                            if total_len > _AVATAR_MAX_BYTES:
                                too_large = True
                                break
                            chunks.append(chunk)
                        if not too_large and total_len > 0:
                            fetched_bytes = b"".join(chunks)
                            fetched_ct = ct
                        break
                if fetched_bytes is not None and fetched_ct:
                    avatar_cache[key] = (fetched_bytes, fetched_ct)
                    avatar_cache.move_to_end(key)
                    while len(avatar_cache) > _AVATAR_CACHE_MAX_SIZE:
                        avatar_cache.popitem(last=False)
                    return Response(
                        fetched_bytes,
                        status=200,
                        mimetype=fetched_ct,
                        headers={
                            "Cache-Control": "private, max-age=3600",
                            "Content-Security-Policy": _SANDBOX_MEDIA_CSP,
                            "X-Content-Type-Options": "nosniff",
                        },
                    )
            except Exception:
                pass
        return Response(
            _build_fallback_avatar_svg(ck, cid),
            status=200,
            mimetype="image/svg+xml",
            headers={
                "Cache-Control": "private, max-age=300",
                "Content-Security-Policy": _SANDBOX_MEDIA_CSP,
                "X-Content-Type-Options": "nosniff",
            },
        )

    def _napcat_unconfigured() -> tuple[Response, int]:
        return (
            jsonify(
                {
                    "error": "Not Configured",
                    "detail": "请先在系统设置中配置 NapCat WebUI 管理地址。",
                }
            ),
            400,
        )

    @app.get("/api/napcat/status")
    async def _get_napcat_status() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        cfg = await asyncio.to_thread(_load_standalone_app_config, resolved_config_path)
        client = await _get_napcat_webui_client(cfg)
        configured = client.is_configured()
        result: dict[str, Any] = {
            "connection": _get_adapter_connection_status(cfg),
            "dry_run": bool(cfg.napcat.dry_run),
            "dry_run_groups": list(cfg.napcat.dry_run_groups),
            "dry_run_overrides": dict(cfg.napcat.dry_run_overrides),
            "webui_configured": configured,
            "webui_reachable": False,
            "webui_error": "",
            "login_status": None,
            "login_info": None,
            "quick_login_list": [],
            "auto_login_qq": "",
            "qr_age_sec": None,
            "qr_possibly_stale": False,
        }
        if not configured:
            return jsonify(result), 200
        try:
            login_status = await client.check_login_status()
        except (NapCatWebUIError, Exception) as exc:
            result["webui_error"] = str(exc)
            return jsonify(result), 200

        result["webui_reachable"] = True
        result["login_status"] = login_status
        result["qr_age_sec"] = login_status.get("qr_age_sec")
        result["qr_possibly_stale"] = bool(login_status.get("qr_possibly_stale", False))
        if login_status.get("isLogin") and not login_status.get("isOffline"):
            try:
                result["login_info"] = await client.get_login_info()
            except Exception:
                result["login_info"] = None
        for key, fn in (
            ("quick_login_list", client.get_quick_login_list),
            ("auto_login_qq", client.get_auto_login_qq),
        ):
            try:
                result[key] = await fn()
            except Exception:
                pass
        return jsonify(result), 200

    @app.post("/api/napcat/qrcode/refresh")
    async def _refresh_napcat_qrcode() -> Response | tuple[Response, int]:
        for guard in (_check_same_origin(), _check_auth()):
            if guard is not None:
                return guard
        auto_restart_on_stuck = False
        if request.is_json:
            payload, err_resp, err_status = await _parse_json_object()
            if err_resp is not None or payload is None:
                assert err_resp is not None
                return err_resp, err_status
            auto_restart_on_stuck = bool(payload.get("auto_restart_on_stuck", False))
        client = await _get_napcat_webui_client()
        if not client.is_configured():
            return _napcat_unconfigured()
        try:
            res = await client.refresh_qrcode()
        except NapCatQRRefreshStuckError as exc:
            if auto_restart_on_stuck:
                try:
                    restart_res = await client.restart_napcat()
                except NapCatWebUIError as restart_exc:
                    err_text = (
                        f"检测到 NapCat 登录通道卡死，自动重启失败：{restart_exc}"
                    )
                    return (
                        jsonify(
                            {
                                "ok": False,
                                "stale_unchanged": exc.stale_unchanged,
                                "can_restart": True,
                                "error": err_text,
                                "detail": err_text,
                            }
                        ),
                        502,
                    )
                return (
                    jsonify(
                        {
                            "ok": True,
                            "restarted": True,
                            "result": restart_res,
                            "message": (
                                "检测到 NapCat 登录通道卡死，"
                                "已自动触发重启以重置扫码会话，请稍候数秒等待新二维码。"
                            ),
                        }
                    ),
                    200,
                )
            http_status = 409 if (exc.stale_unchanged or exc.__cause__ is None) else 502
            return (
                jsonify(
                    {
                        "ok": False,
                        "stale_unchanged": exc.stale_unchanged,
                        "can_restart": True,
                        "error": str(exc),
                        "detail": str(exc),
                    }
                ),
                http_status,
            )
        except NapCatWebUIError as exc:
            return (
                jsonify(
                    {
                        "ok": False,
                        "stale_unchanged": False,
                        "can_restart": True,
                        "error": str(exc),
                        "detail": str(exc),
                    }
                ),
                502,
            )
        qr = str(res.get("qrcodeurl") or "")
        return (
            jsonify(
                {
                    "ok": True,
                    "qrcodeurl": qr,
                    "restarting": bool(res.get("restarting", False)),
                    "has_qr": bool(qr),
                    "qr_age_sec": res.get("qr_age_sec"),
                    "qr_possibly_stale": bool(res.get("qr_possibly_stale", False)),
                }
            ),
            200,
        )

    @app.get("/api/napcat/qrcode/image")
    async def _get_napcat_qrcode_image() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        client = await _get_napcat_webui_client()
        if not client.is_configured():
            return _napcat_unconfigured()
        try:
            status = await client.check_login_status()
        except NapCatWebUIError as exc:
            return jsonify({"error": "NapCat Error", "detail": str(exc)}), 502
        qr_url = str(status.get("qrcodeurl") or "").strip()
        if not qr_url:
            try:
                qr_url = (await client.get_qrcode()).strip()
            except NapCatWebUIError:
                qr_url = ""
        if not qr_url:
            return (
                jsonify(
                    {
                        "error": "No QR Code",
                        "detail": "当前暂无可用登录二维码，请先刷新二维码。",
                    }
                ),
                404,
            )
        try:
            png_bytes = await asyncio.to_thread(render_qr_png, qr_url)
        except ValueError as exc:
            return jsonify({"error": "QR Encode Error", "detail": str(exc)}), 500
        return Response(
            png_bytes,
            status=200,
            mimetype="image/png",
            headers={
                "Cache-Control": "private, no-store",
                "Content-Security-Policy": _SANDBOX_MEDIA_CSP,
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.post("/api/napcat/quick-login")
    async def _napcat_quick_login() -> Response | tuple[Response, int]:
        for guard in (_check_same_origin(), _check_auth()):
            if guard is not None:
                return guard
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status
        uin = str(payload.get("uin") or "").strip()
        if not uin or not (uin.isascii() and uin.isdigit()):
            return jsonify(
                {"error": "Invalid UIN", "detail": "QQ 号必须为纯数字。"}
            ), 422
        client = await _get_napcat_webui_client()
        if not client.is_configured():
            return _napcat_unconfigured()
        try:
            await client.set_quick_login(uin)
        except NapCatWebUIError as exc:
            return jsonify({"error": "NapCat Error", "detail": str(exc)}), 502
        return jsonify({"ok": True, "uin": uin}), 200

    @app.post("/api/napcat/reconnect")
    async def _napcat_reconnect() -> Response | tuple[Response, int]:
        for guard in (_check_same_origin(), _check_auth()):
            if guard is not None:
                return guard
        reset_quick_login = True
        if request.is_json:
            payload, err_resp, err_status = await _parse_json_object()
            if err_resp is not None or payload is None:
                assert err_resp is not None
                return err_resp, err_status
            if "reset_quick_login" in payload:
                reset_quick_login = bool(payload.get("reset_quick_login"))
        cfg = await asyncio.to_thread(_load_standalone_app_config, resolved_config_path)
        if adapter is None:
            return (
                jsonify(
                    {
                        "ok": False,
                        "detail": "当前为独立 WebUI 模式，无运行中的 NapCat 适配器。",
                        "kicked": 0,
                        "health_result": "no_adapter",
                        "connection": _get_adapter_connection_status(cfg),
                    }
                ),
                200,
            )
        kicked = await adapter.kick_stale_connections()
        if reset_quick_login:
            adapter.reset_outage_reconnect_flag()
        client = await _get_napcat_webui_client(cfg)
        health_result = await adapter.run_health_check_once(client)
        return (
            jsonify(
                {
                    "ok": True,
                    "kicked": kicked,
                    "health_result": health_result,
                    "connection": adapter.get_connection_status(),
                }
            ),
            200,
        )

    @app.post("/api/napcat/restart")
    async def _napcat_restart() -> Response | tuple[Response, int]:
        for guard in (_check_same_origin(), _check_auth()):
            if guard is not None:
                return guard
        payload: dict[str, Any] = {}
        if request.is_json:
            parsed, err_resp, err_status = await _parse_json_object()
            if err_resp is not None or parsed is None:
                assert err_resp is not None
                return err_resp, err_status
            payload = parsed
        client = await _get_napcat_webui_client()
        if not client.is_configured():
            return _napcat_unconfigured()
        if "auto_login_uin" in payload:
            auto_uin = str(payload.get("auto_login_uin") or "").strip()
            if auto_uin and not (auto_uin.isascii() and auto_uin.isdigit()):
                return (
                    jsonify(
                        {
                            "error": "Invalid UIN",
                            "detail": "自动登录 QQ 号必须为纯数字或留空。",
                        }
                    ),
                    422,
                )
            try:
                await client.set_auto_login_qq(auto_uin)
            except NapCatWebUIError as exc:
                return jsonify({"error": "NapCat Error", "detail": str(exc)}), 502
        elif payload.get("clear_auto_login") is True:
            try:
                await client.set_auto_login_qq("")
            except NapCatWebUIError as exc:
                return jsonify({"error": "NapCat Error", "detail": str(exc)}), 502
        try:
            result = await client.restart_napcat()
        except NapCatWebUIError as exc:
            return jsonify({"error": "NapCat Error", "detail": str(exc)}), 502
        return jsonify({"ok": True, "result": result}), 200

    @app.get("/api/napcat/dry-run")
    async def _get_napcat_dry_run() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        cfg = await asyncio.to_thread(_load_standalone_app_config, resolved_config_path)
        return (
            jsonify(
                {
                    "ok": True,
                    "dry_run": bool(cfg.napcat.dry_run),
                    "dry_run_groups": list(cfg.napcat.dry_run_groups),
                    "dry_run_overrides": dict(cfg.napcat.dry_run_overrides),
                }
            ),
            200,
        )

    @app.post("/api/napcat/dry-run")
    async def _napcat_dry_run() -> Response | tuple[Response, int]:
        nonlocal runtime_baseline_cfg
        for guard in (_check_same_origin(), _check_auth()):
            if guard is not None:
                return guard
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        def _dedupe_groups(items: list[str]) -> list[str]:
            seen: set[str] = set()
            deduped: list[str] = []
            for item in items:
                cleaned = str(item).strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    deduped.append(cleaned)
            return deduped

        has_global = "dry_run" in payload
        has_group_id = "group_id" in payload
        has_group_dry_run = "group_dry_run" in payload
        has_group_toggle = has_group_id or has_group_dry_run
        has_groups = "dry_run_groups" in payload
        has_session_key = "session_key" in payload
        has_override = "override" in payload
        has_session_override = has_session_key or has_override
        has_overrides_map = "dry_run_overrides" in payload

        if not (
            has_global or has_group_toggle or has_session_override or has_overrides_map
        ):
            return (
                jsonify(
                    {
                        "error": "Invalid Request",
                        "detail": (
                            "请至少提供 dry_run、(session_key, override)、"
                            "dry_run_overrides 或 (group_id, group_dry_run) 参数。"
                        ),
                    }
                ),
                400,
            )

        raw_dry_run = payload.get("dry_run")
        if has_global and not isinstance(raw_dry_run, bool):
            return (
                jsonify(
                    {
                        "error": "Invalid Request",
                        "detail": "dry_run 必须为布尔值（true 或 false）。",
                    }
                ),
                400,
            )

        target_group_id: str | None = None
        raw_group_dry_run: bool | None = None
        if has_group_toggle:
            if not (has_group_id and has_group_dry_run):
                return (
                    jsonify(
                        {
                            "error": "Invalid Request",
                            "detail": (
                                "按群切换静默测试需同时提供 group_id 和 group_dry_run。"
                            ),
                        }
                    ),
                    400,
                )
            raw_gid = payload.get("group_id")
            if not isinstance(raw_gid, str):
                return (
                    jsonify(
                        {
                            "error": "Invalid Request",
                            "detail": "group_id 必须为非空合法群号字符串。",
                        }
                    ),
                    400,
                )
            cleaned_gid = raw_gid.strip()
            if (
                not cleaned_gid
                or len(cleaned_gid) > 32
                or not (cleaned_gid.isascii() and cleaned_gid.isdigit())
            ):
                return (
                    jsonify(
                        {
                            "error": "Invalid Request",
                            "detail": "group_id 必须为非空合法群号字符串。",
                        }
                    ),
                    400,
                )
            raw_gdry = payload.get("group_dry_run")
            if not isinstance(raw_gdry, bool):
                return (
                    jsonify(
                        {
                            "error": "Invalid Request",
                            "detail": "group_dry_run 必须为布尔值（true 或 false）。",
                        }
                    ),
                    400,
                )
            target_group_id = cleaned_gid
            raw_group_dry_run = raw_gdry

        normalized_groups: list[str] | None = None
        if has_groups:
            raw_groups = payload.get("dry_run_groups")
            if not isinstance(raw_groups, list) or not all(
                isinstance(item, str) for item in raw_groups
            ):
                return (
                    jsonify(
                        {
                            "error": "Invalid Request",
                            "detail": "dry_run_groups 必须为字符串数组。",
                        }
                    ),
                    400,
                )
            normalized_groups = _dedupe_groups(raw_groups)

        target_session_key: str | None = None
        raw_session_override: bool | None = None
        if has_session_override:
            if not (has_session_key and has_override):
                return (
                    jsonify(
                        {
                            "error": "Invalid Request",
                            "detail": (
                                "按会话切换静默覆盖需同时提供 session_key 和 override。"
                            ),
                        }
                    ),
                    400,
                )
            try:
                target_session_key = normalize_dry_run_session_key(
                    payload.get("session_key")
                )
            except ValueError as exc:
                return (
                    jsonify(
                        {
                            "error": "Invalid Request",
                            "detail": str(exc),
                        }
                    ),
                    400,
                )
            raw_ov = payload.get("override")
            if raw_ov is not None and not isinstance(raw_ov, bool):
                return (
                    jsonify(
                        {
                            "error": "Invalid Request",
                            "detail": "override 必须为 true、false 或 null。",
                        }
                    ),
                    400,
                )
            raw_session_override = raw_ov

        normalized_overrides_map: dict[str, bool] | None = None
        if has_overrides_map:
            raw_map = payload.get("dry_run_overrides")
            if not isinstance(raw_map, dict):
                return (
                    jsonify(
                        {
                            "error": "Invalid Request",
                            "detail": "dry_run_overrides 必须为对象（字典）。",
                        }
                    ),
                    400,
                )
            normalized_overrides_map = {}
            for raw_k, raw_v in raw_map.items():
                try:
                    norm_k = normalize_dry_run_session_key(raw_k)
                except ValueError as exc:
                    return (
                        jsonify(
                            {
                                "error": "Invalid Request",
                                "detail": str(exc),
                            }
                        ),
                        400,
                    )
                if not isinstance(raw_v, bool):
                    return (
                        jsonify(
                            {
                                "error": "Invalid Request",
                                "detail": (
                                    f"dry_run_overrides[{norm_k!r}] "
                                    "必须为布尔值（true 或 false）。"
                                ),
                            }
                        ),
                        400,
                    )
                normalized_overrides_map[norm_k] = raw_v

        async with write_lock:
            try:
                cfg = await asyncio.to_thread(load_config, resolved_config_path)
                if has_global:
                    assert isinstance(raw_dry_run, bool)
                    cfg.napcat.dry_run = raw_dry_run
                if normalized_groups is not None:
                    cfg.napcat.dry_run_groups = normalized_groups
                if target_group_id is not None:
                    assert isinstance(raw_group_dry_run, bool)
                    current_groups = _dedupe_groups(cfg.napcat.dry_run_groups)
                    if raw_group_dry_run:
                        if target_group_id not in current_groups:
                            current_groups.append(target_group_id)
                    else:
                        current_groups = [
                            g for g in current_groups if g != target_group_id
                        ]
                    cfg.napcat.dry_run_groups = current_groups
                if normalized_overrides_map is not None:
                    cfg.napcat.dry_run_overrides = normalized_overrides_map
                if target_session_key is not None:
                    current_overrides = dict(cfg.napcat.dry_run_overrides)
                    if raw_session_override is None:
                        current_overrides.pop(target_session_key, None)
                    else:
                        current_overrides[target_session_key] = raw_session_override
                    cfg.napcat.dry_run_overrides = current_overrides
                    if target_session_key.startswith("group:") and (
                        raw_session_override is False or raw_session_override is None
                    ):
                        target_gid = target_session_key.split(":", 1)[1]
                        cfg.napcat.dry_run_groups = [
                            g
                            for g in _dedupe_groups(cfg.napcat.dry_run_groups)
                            if g != target_gid
                        ]
                await asyncio.to_thread(save_config, cfg, resolved_config_path)
            except (ValidationError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                return (
                    jsonify(
                        {
                            "error": "Config Invalid",
                            "detail": f"当前配置文件无效，无法切换静默测试：{exc}",
                        }
                    ),
                    422,
                )
            except OSError as exc:
                return (
                    jsonify(
                        {
                            "error": "Write Error",
                            "detail": f"无法保存配置文件：{exc}",
                        }
                    ),
                    500,
                )

            hot_reloaded = False
            if on_config_saved is not None:
                try:
                    await on_config_saved(cfg)
                except Exception:
                    logger.warning(
                        "Failed to hot-reload dry-run configuration.",
                        exc_info=True,
                    )
                else:
                    if runtime_baseline_cfg is not None:
                        runtime_baseline_cfg = _apply_hot_fields_to_baseline(
                            runtime_baseline_cfg, cfg
                        )
                    hot_reloaded = True

        return (
            jsonify(
                {
                    "ok": True,
                    "dry_run": bool(cfg.napcat.dry_run),
                    "dry_run_groups": list(cfg.napcat.dry_run_groups),
                    "dry_run_overrides": dict(cfg.napcat.dry_run_overrides),
                    "hot_reloaded": hot_reloaded,
                    "restart_required": False,
                }
            ),
            200,
        )

    @app.get("/api/sessions/policies")
    async def _get_sessions_policies() -> Response | tuple[Response, int]:
        denied = _check_auth()
        if denied is not None:
            return denied
        cfg = await asyncio.to_thread(_load_standalone_app_config, resolved_config_path)
        bot_name = cfg.napcat.bot_name.strip() or "Spectra"

        async def _fetch_live_groups() -> list[dict[str, str]]:
            if adapter is None:
                return []
            fn = getattr(adapter, "list_groups", None)
            if not callable(fn):
                return []
            try:
                res = fn()
                if inspect.isawaitable(res):
                    res = await asyncio.wait_for(res, timeout=5.0)
            except Exception:
                return []
            if not isinstance(res, list):
                return []
            cleaned: list[dict[str, str]] = []
            for item in res:
                if not isinstance(item, Mapping):
                    continue
                gid = str(item.get("group_id") or "").strip()
                if not gid or gid == "0":
                    continue
                cleaned.append(
                    {
                        "group_id": gid,
                        "group_name": str(item.get("group_name") or "").strip(),
                    }
                )
            return cleaned

        async def _fetch_chat_sessions() -> list[dict[str, Any]]:
            try:
                msg_store = await _get_message_store()
                return await msg_store.list_chat_sessions(
                    chat_type="all", q="", limit=500
                )
            except Exception:
                return []

        async def _fetch_persona_bindings() -> list[Any]:
            try:
                p_store = await _get_persona_store()
                return await p_store.list_bindings()
            except Exception:
                return []

        live_groups, chat_sessions, persona_bindings = await asyncio.gather(
            _fetch_live_groups(),
            _fetch_chat_sessions(),
            _fetch_persona_bindings(),
        )

        entries: dict[str, dict[str, Any]] = {}

        def _ensure_entry(raw_sk: str) -> dict[str, Any] | None:
            try:
                sk = normalize_dry_run_session_key(raw_sk)
            except ValueError:
                return None
            existing = entries.get(sk)
            if existing is not None:
                return existing
            kind, tid = sk.split(":", 1)
            entry = {
                "session_key": sk,
                "kind": kind,
                "target_id": tid,
                "display_name": "",
                "joined_live": False,
                "persona_id": None,
                "last_created_at": 0,
                "message_count": 0,
                "last_sender_name": "",
            }
            entries[sk] = entry
            return entry

        for grp in live_groups:
            entry = _ensure_entry(f"group:{grp['group_id']}")
            if entry is not None:
                entry["joined_live"] = True
                if grp["group_name"]:
                    entry["display_name"] = grp["group_name"]

        for sess in chat_sessions:
            raw_sk = str(sess.get("session_key") or "").strip()
            entry = _ensure_entry(raw_sk)
            if entry is None:
                continue
            entry["message_count"] = int(sess.get("message_count") or 0)
            entry["last_created_at"] = int(sess.get("last_created_at") or 0)
            last_sender = str(sess.get("last_sender_name") or "").strip()
            if last_sender and last_sender != bot_name:
                entry["last_sender_name"] = last_sender

        for binding in persona_bindings:
            raw_sk = str(getattr(binding, "session_key", "") or "").strip()
            entry = _ensure_entry(raw_sk)
            if entry is not None:
                pid = str(getattr(binding, "persona_id", "") or "").strip()
                if pid:
                    entry["persona_id"] = pid

        for gid in (
            *cfg.access.group_blacklist,
            *cfg.access.group_whitelist,
            *cfg.napcat.dry_run_groups,
        ):
            cleaned = str(gid or "").strip()
            if cleaned:
                _ensure_entry(f"group:{cleaned}")

        for uid in (
            *cfg.access.private_blacklist,
            *cfg.access.private_whitelist,
        ):
            cleaned = str(uid or "").strip()
            if cleaned:
                _ensure_entry(f"private:{cleaned}")

        owner_qq = cfg.access.owner_qq.strip()
        if owner_qq:
            _ensure_entry(f"private:{owner_qq}")

        for raw_sk in cfg.napcat.dry_run_overrides:
            _ensure_entry(raw_sk)

        group_name_cache = (
            getattr(adapter, "_group_name_cache", None) if adapter is not None else None
        )
        user_name_cache = (
            getattr(adapter, "_user_name_cache", None) if adapter is not None else None
        )
        mute_map = _get_muted_groups_map()

        sessions_out: list[dict[str, Any]] = []
        for sk, entry in entries.items():
            kind = entry["kind"]
            tid = entry["target_id"]
            display_name = entry["display_name"]
            if not display_name:
                if kind == "group":
                    cached = (
                        group_name_cache.get(tid)
                        if isinstance(group_name_cache, Mapping)
                        else None
                    )
                    display_name = (
                        str(cached).strip()
                        if isinstance(cached, str) and cached.strip()
                        else f"群 {tid}"
                    )
                else:
                    cached = (
                        user_name_cache.get(tid)
                        if isinstance(user_name_cache, Mapping)
                        else None
                    )
                    if isinstance(cached, str) and cached.strip():
                        display_name = cached.strip()
                    elif entry["last_sender_name"]:
                        display_name = entry["last_sender_name"]
                    elif cfg.access.is_owner(tid) and cfg.access.owner_name.strip():
                        display_name = cfg.access.owner_name.strip()
                    else:
                        display_name = tid

            mode = _compute_session_policy_mode(cfg, sk)
            is_owner_dm = kind == "private" and cfg.access.is_owner(tid)
            can_disable = (kind == "group") or (
                not is_owner_dm and not cfg.access.is_admin(tid)
            )
            mute_info = mute_map.get(tid) if kind == "group" else None
            sessions_out.append(
                {
                    "session_key": sk,
                    "kind": kind,
                    "target_id": tid,
                    "display_name": display_name,
                    "mode": mode,
                    "disabled": mode == "disabled",
                    "is_muted": bool(mute_info is not None),
                    "mute": mute_info,
                    "dry_run_override": cfg.napcat.dry_run_overrides.get(sk),
                    "persona_id": entry["persona_id"],
                    "is_owner": is_owner_dm,
                    "can_disable": can_disable,
                    "joined_live": bool(entry["joined_live"]),
                    "message_count": int(entry["message_count"]),
                    "last_created_at": int(entry["last_created_at"]),
                }
            )

        sessions_out.sort(
            key=lambda item: (
                0 if item["kind"] == "group" else 1,
                0 if item["joined_live"] else 1,
                -int(item["last_created_at"]),
                item["target_id"],
            )
        )

        return (
            jsonify(
                {
                    "ok": True,
                    "global": {
                        "dry_run": bool(cfg.napcat.dry_run),
                        "group_mode": cfg.access.group_mode,
                        "private_mode": cfg.access.private_mode,
                    },
                    "sessions": sessions_out,
                }
            ),
            200,
        )

    @app.post("/api/sessions/policy")
    async def _post_session_policy() -> Response | tuple[Response, int]:
        nonlocal runtime_baseline_cfg
        for guard in (_check_same_origin(), _check_auth()):
            if guard is not None:
                return guard
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            assert err_resp is not None
            return err_resp, err_status

        raw_sk = payload.get("session_key")
        if not isinstance(raw_sk, str):
            return _json_err(
                400,
                "Invalid Request",
                "session_key 必须为 group:<群号> 或 private:<QQ号> 格式字符串。",
            )
        try:
            sk = normalize_dry_run_session_key(raw_sk)
        except ValueError as exc:
            return _json_err(400, "Invalid Request", str(exc))

        raw_mode = payload.get("mode")
        if not isinstance(raw_mode, str) or raw_mode.strip() not in {
            "live",
            "dry_run",
            "disabled",
        }:
            return _json_err(
                400,
                "Invalid Request",
                "mode 仅支持 live、dry_run 或 disabled。",
            )
        mode = raw_mode.strip()
        kind, tid = sk.split(":", 1)

        async with write_lock:
            try:
                cfg = await asyncio.to_thread(load_config, resolved_config_path)
                if mode == "disabled":
                    if kind == "private" and cfg.access.is_owner(tid):
                        return _json_err(
                            422,
                            "Unprocessable Entity",
                            "主人账号不可彻底停用。",
                        )
                    if kind == "private" and cfg.access.is_admin(tid):
                        return _json_err(
                            422,
                            "Unprocessable Entity",
                            "管理员账号受访问控制豁免，不可彻底停用。",
                        )
                    try:
                        cfg.access.set_session_disabled(sk, True)
                    except ValueError as exc:
                        return _json_err(422, "Unprocessable Entity", str(exc))
                else:
                    cfg.access.set_session_disabled(sk, False)
                    overrides = dict(cfg.napcat.dry_run_overrides)
                    if mode == "dry_run":
                        if cfg.napcat.dry_run:
                            overrides.pop(sk, None)
                        else:
                            overrides[sk] = True
                    else:
                        if not cfg.napcat.dry_run:
                            overrides.pop(sk, None)
                        else:
                            overrides[sk] = False
                        if kind == "group":
                            cfg.napcat.dry_run_groups = [
                                str(g).strip()
                                for g in cfg.napcat.dry_run_groups
                                if str(g).strip() and str(g).strip() != tid
                            ]
                    cfg.napcat.dry_run_overrides = overrides

                await asyncio.to_thread(save_config, cfg, resolved_config_path)
            except (ValidationError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                return _json_err(
                    422,
                    "Config Invalid",
                    f"当前配置文件无效，无法更新会话策略：{exc}",
                )
            except OSError as exc:
                return _json_err(500, "Write Error", f"无法保存配置文件：{exc}")

            hot_reloaded = False
            if on_config_saved is not None:
                try:
                    await on_config_saved(cfg)
                except Exception:
                    logger.warning(
                        "Failed to hot-reload session policy configuration.",
                        exc_info=True,
                    )
                else:
                    if runtime_baseline_cfg is not None:
                        runtime_baseline_cfg = _apply_hot_fields_to_baseline(
                            runtime_baseline_cfg, cfg
                        )
                    hot_reloaded = True

        final_mode = _compute_session_policy_mode(cfg, sk)
        gid = tid if kind == "group" else None
        uid = tid if kind == "private" else None
        return (
            jsonify(
                {
                    "ok": True,
                    "session_key": sk,
                    "mode": final_mode,
                    "disabled": final_mode == "disabled",
                    "is_dry_run": bool(
                        cfg.napcat.is_dry_run(gid, user_id=uid, session_key=sk)
                    ),
                    "dry_run_override": cfg.napcat.dry_run_overrides.get(sk),
                    "dry_run": bool(cfg.napcat.dry_run),
                    "dry_run_groups": list(cfg.napcat.dry_run_groups),
                    "dry_run_overrides": dict(cfg.napcat.dry_run_overrides),
                    "hot_reloaded": hot_reloaded,
                    "restart_required": False,
                }
            ),
            200,
        )

    def _resolve_vision_runtime_cfg(cfg: AppConfig) -> Any:
        live_cfg = (
            getattr(wd_tagger, "_config", None) if wd_tagger is not None else None
        )
        if live_cfg is not None:
            return live_cfg
        if bot_running and runtime_baseline_cfg is not None:
            return runtime_baseline_cfg.vision
        return cfg.vision

    @app.get("/api/character-kb")
    async def _list_character_kb() -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        status_raw = request.args.get("status", "").strip().lower()
        if status_raw and status_raw not in _CHAR_KB_VALID_STATUSES:
            return _json_err(
                400,
                "Bad Request",
                "无效的 status 参数，必须是 active、pending_review 或 disabled。",
            )
        source_raw = request.args.get("source", "").strip().lower()
        if source_raw and source_raw not in _CHAR_KB_VALID_SOURCES:
            return _json_err(
                400,
                "Bad Request",
                "无效的 source 参数，必须是 manual、detective_auto 或 seed。",
            )
        query_raw = request.args.get("q", "").strip()
        try:
            limit = int(request.args.get("limit", "100"))
        except ValueError:
            return _json_err(400, "Bad Request", "limit 必须为整数。")
        try:
            offset = int(request.args.get("offset", "0"))
        except ValueError:
            return _json_err(400, "Bad Request", "offset 必须为整数。")
        if offset < 0:
            return _json_err(400, "Bad Request", "offset 不能为负数。")
        limit = max(1, min(500, limit))

        kb = await _get_character_kb()
        items = await kb.list_characters(
            status=status_raw or None,
            source=source_raw or None,
            query=query_raw,
            limit=limit,
            offset=offset,
        )
        total = await kb.count_characters(
            status=status_raw or None,
            source=source_raw or None,
            query=query_raw,
        )
        stats = await kb.stats()

        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        vision_cfg = _resolve_vision_runtime_cfg(cfg)
        pipeline = {
            "wd_tagger_enabled": bool(vision_cfg.wd_tagger_enabled),
            "wd_model_repo": str(vision_cfg.wd_model_repo or ""),
            "wd_char_threshold": float(vision_cfg.wd_char_threshold),
            "character_kb_enabled": bool(vision_cfg.character_kb_enabled),
            "detective_enabled": bool(vision_cfg.detective_enabled),
            "detective_auto_enqueue": bool(vision_cfg.detective_auto_enqueue),
            "detective_daily_limit": int(vision_cfg.detective_daily_limit),
        }
        return (
            jsonify(
                {
                    "characters": [item.to_dict() for item in items],
                    "total": total,
                    "stats": stats,
                    "pipeline": pipeline,
                }
            ),
            200,
        )

    @app.get("/api/character-kb/<char_id>")
    async def _get_character_kb_item(char_id: str) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        kb = await _get_character_kb()
        rec = await kb.get_character(char_id)
        if rec is None:
            return _json_err(404, "Not Found", "未找到对应的角色记录。")
        return jsonify(rec.to_dict()), 200

    @app.post("/api/character-kb")
    async def _create_character_kb_item() -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        if (csrf_denied := _check_same_origin()) is not None:
            return csrf_denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            return err_resp, err_status  # type: ignore[return-value]
        validated, err_msg = _validate_character_kb_payload(payload)
        if err_msg is not None or validated is None:
            return _json_err(400, "Bad Request", err_msg or "参数无效。")
        kb = await _get_character_kb()
        try:
            rec = await kb.upsert_character(
                char_id=validated["char_id"],
                name=validated["name"],
                aliases=validated["aliases"],
                work=validated["work"],
                wd_tag=validated["wd_tag"],
                core_wd_tags=validated["core_wd_tags"],
                traits=validated["traits"],
                lore_and_memes=validated["lore_and_memes"],
                source=validated["source"],
                sample_sha256=validated["sample_sha256"],
                status=validated["status"],
            )
        except ValueError as exc:
            return _json_err(400, "Bad Request", str(exc))
        return jsonify(rec.to_dict()), 201

    @app.put("/api/character-kb/<char_id>")
    async def _update_character_kb_item(
        char_id: str,
    ) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        if (csrf_denied := _check_same_origin()) is not None:
            return csrf_denied
        kb = await _get_character_kb()
        existing = await kb.get_character(char_id)
        if existing is None:
            return _json_err(404, "Not Found", "未找到对应的角色记录。")
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            return err_resp, err_status  # type: ignore[return-value]
        validated, err_msg = _validate_character_kb_payload(payload, existing=existing)
        if err_msg is not None or validated is None:
            return _json_err(400, "Bad Request", err_msg or "参数无效。")
        try:
            rec = await kb.upsert_character(
                char_id=existing.id,
                name=validated["name"],
                aliases=validated["aliases"],
                work=validated["work"],
                wd_tag=validated["wd_tag"],
                core_wd_tags=validated["core_wd_tags"],
                traits=validated["traits"],
                lore_and_memes=validated["lore_and_memes"],
                source=validated["source"],
                sample_sha256=validated["sample_sha256"],
                clear_sample_sha256=(
                    validated["sample_sha256_provided"]
                    and validated["sample_sha256"] == ""
                ),
                status=validated["status"],
            )
        except ValueError as exc:
            return _json_err(400, "Bad Request", str(exc))
        return jsonify(rec.to_dict()), 200

    @app.post("/api/character-kb/<char_id>/status")
    async def _set_character_kb_status(
        char_id: str,
    ) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        if (csrf_denied := _check_same_origin()) is not None:
            return csrf_denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            return err_resp, err_status  # type: ignore[return-value]
        raw_status = payload.get("status")
        if not isinstance(raw_status, str):
            return _json_err(400, "Bad Request", "字段 status 必须为字符串。")
        norm_status = raw_status.strip().lower()
        if norm_status not in _CHAR_KB_VALID_STATUSES:
            return _json_err(
                400,
                "Bad Request",
                "无效的 status，必须是 active、pending_review 或 disabled。",
            )
        kb = await _get_character_kb()
        updated = await kb.set_status(char_id, norm_status)
        if not updated:
            return _json_err(404, "Not Found", "未找到对应的角色记录。")
        rec = await kb.get_character(char_id)
        if rec is None:
            return _json_err(404, "Not Found", "未找到对应的角色记录。")
        return jsonify(rec.to_dict()), 200

    @app.delete("/api/character-kb/<char_id>")
    async def _delete_character_kb_item(
        char_id: str,
    ) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        if (csrf_denied := _check_same_origin()) is not None:
            return csrf_denied
        kb = await _get_character_kb()
        deleted = await kb.delete_character(char_id)
        if not deleted:
            return _json_err(404, "Not Found", "未找到对应的角色记录。")
        return jsonify({"deleted": True, "id": char_id}), 200

    # ------------------------------------------------------------------
    # Knowledge Base (PR2) minimal management endpoints
    # ------------------------------------------------------------------

    @app.get("/api/kb/entities")
    async def _list_kb_entities() -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        scope = request.args.get("scope", "").strip()
        basis = request.args.get("basis", "").strip().lower()
        if basis and basis not in VALID_BASES:
            return _json_err(
                400,
                "Bad Request",
                "无效的 basis 参数，必须是 anchor、usage、web 或 manual。",
            )
        ver_raw = request.args.get("verified", "").strip().lower()
        verified: bool | None = None
        if ver_raw in ("true", "1", "yes"):
            verified = True
        elif ver_raw in ("false", "0", "no"):
            verified = False
        q = request.args.get("q", "").strip()
        try:
            limit = max(1, min(500, int(request.args.get("limit", "100"))))
            offset = max(0, int(request.args.get("offset", "0")))
        except ValueError:
            return _json_err(400, "Bad Request", "limit/offset 必须为整数。")

        store = await _get_kb_store()
        entities, total = await store.list_entities(
            scope=scope,
            basis=basis,
            verified=verified,
            q=q,
            limit=limit,
            offset=offset,
        )
        scopes = await store.list_scopes()
        return (
            jsonify(
                {
                    "entities": [e.to_dict() for e in entities],
                    "total": total,
                    "scopes": scopes,
                }
            ),
            200,
        )

    @app.post("/api/kb/entities")
    async def _create_kb_entity() -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        if (csrf_denied := _check_same_origin()) is not None:
            return csrf_denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            return err_resp, err_status  # type: ignore[return-value]
        scope = str(payload.get("scope") or "global").strip()
        name = str(payload.get("name") or "").strip()
        card = str(payload.get("card") or "").strip()
        raw_aliases = payload.get("aliases") or []
        if isinstance(raw_aliases, str):
            aliases = [
                a.strip()
                for a in raw_aliases.replace("，", ",").split(",")
                if a.strip()
            ]
        elif isinstance(raw_aliases, list):
            aliases = [str(a).strip() for a in raw_aliases if str(a).strip()]
        else:
            return _json_err(400, "Bad Request", "aliases 必须为数组或逗号分隔字符串。")
        basis_raw = str(payload.get("basis") or "manual").strip().lower()
        if basis_raw not in VALID_BASES:
            basis_raw = "manual"
        verified = bool(payload.get("verified", True))
        if not scope or not name or not card:
            return _json_err(400, "Bad Request", "scope、name、card 不能为空。")

        mc_store = await _get_model_call_store()
        store = await _get_kb_store()
        try:
            with _scoped_model_call(
                mc_store,
                trace_id=f"kb:{uuid4().hex[:8]}",
                session_key=f"kb:{scope}",
            ):
                eid, merged = await store.upsert_entity(
                    scope=scope,
                    name=name,
                    card=card,
                    basis=basis_raw,  # type: ignore[arg-type]
                    aliases=aliases,
                    verified=verified,
                    compute_embedding=verified,
                    allow_overwrite_manual=(basis_raw == "manual"),
                )
        except ValueError as exc:
            return _json_err(400, "Bad Request", str(exc))
        ent = await store.get_entity(eid)
        return (
            jsonify(
                {
                    "entity": ent.to_dict() if ent is not None else {"id": eid},
                    "merged": merged,
                }
            ),
            200 if merged else 201,
        )

    @app.put("/api/kb/entities/<int:entity_id>")
    async def _update_kb_entity(entity_id: int) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        if (csrf_denied := _check_same_origin()) is not None:
            return csrf_denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            return err_resp, err_status  # type: ignore[return-value]
        name = str(payload["name"]).strip() if "name" in payload else None
        card = str(payload["card"]).strip() if "card" in payload else None
        scope = str(payload["scope"]).strip() if "scope" in payload else None
        aliases: list[str] | None = None
        if "aliases" in payload:
            raw_aliases = payload["aliases"]
            if isinstance(raw_aliases, str):
                aliases = [
                    a.strip()
                    for a in raw_aliases.replace("，", ",").split(",")
                    if a.strip()
                ]
            elif isinstance(raw_aliases, list):
                aliases = [str(a).strip() for a in raw_aliases if str(a).strip()]
            else:
                return _json_err(400, "Bad Request", "aliases 必须为数组或字符串。")

        mc_store = await _get_model_call_store()
        store = await _get_kb_store()
        try:
            with _scoped_model_call(
                mc_store,
                trace_id=f"kb:{uuid4().hex[:8]}",
                session_key=f"kb:entity:{entity_id}",
            ):
                ent = await store.update_entity(
                    entity_id,
                    name=name,
                    card=card,
                    aliases=aliases,
                    scope=scope,
                )
        except ValueError as exc:
            return _json_err(400, "Bad Request", str(exc))
        if ent is None:
            return _json_err(404, "Not Found", "未找到对应的知识卡片。")
        return jsonify({"entity": ent.to_dict()}), 200

    @app.post("/api/kb/entities/<int:entity_id>/verify")
    async def _verify_kb_entity(entity_id: int) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        if (csrf_denied := _check_same_origin()) is not None:
            return csrf_denied
        mc_store = await _get_model_call_store()
        store = await _get_kb_store()
        with _scoped_model_call(
            mc_store,
            trace_id=f"kb:{uuid4().hex[:8]}",
            session_key=f"kb:entity:{entity_id}",
        ):
            ent = await store.verify_entity(entity_id)
        if ent is None:
            return _json_err(404, "Not Found", "未找到对应的知识卡片。")
        return jsonify({"entity": ent.to_dict()}), 200

    @app.delete("/api/kb/entities/<int:entity_id>")
    async def _delete_kb_entity(entity_id: int) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        if (csrf_denied := _check_same_origin()) is not None:
            return csrf_denied
        store = await _get_kb_store()
        deleted = await store.delete_entity(entity_id, write_veto=True)
        if not deleted:
            return _json_err(404, "Not Found", "未找到对应的知识卡片。")
        return jsonify({"deleted": True, "id": entity_id, "vetoed": True}), 200

    @app.get("/api/kb/vetoes")
    async def _list_kb_vetoes() -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        group_id = request.args.get("group_id", "").strip()
        q = request.args.get("q", "").strip()
        store = await _get_kb_store()
        vetoes = await store.list_vetoes(group_id=group_id, q=q)
        return jsonify({"vetoes": [v.to_dict() for v in vetoes]}), 200

    @app.delete("/api/kb/vetoes/<int:veto_id>")
    async def _delete_kb_veto(veto_id: int) -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        if (csrf_denied := _check_same_origin()) is not None:
            return csrf_denied
        store = await _get_kb_store()
        deleted = await store.delete_veto(veto_id)
        if not deleted:
            return _json_err(404, "Not Found", "未找到对应的屏蔽记录。")
        return jsonify({"deleted": True, "id": veto_id}), 200

    @app.post("/api/character-kb/investigate")
    async def _investigate_character_kb() -> Response | tuple[Response, int]:
        if (denied := _check_auth()) is not None:
            return denied
        if (csrf_denied := _check_same_origin()) is not None:
            return csrf_denied
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            return err_resp, err_status  # type: ignore[return-value]

        raw_sha = payload.get("sha256")
        if not isinstance(raw_sha, str) or not _SHA256_LOWER_HEX_RE.fullmatch(
            raw_sha.strip()
        ):
            return _json_err(
                400,
                "Bad Request",
                "无效的 sha256，必须为 64 位小写十六进制哈希。",
            )
        sha256 = raw_sha.strip()

        raw_mode = payload.get("mode", "preview")
        if not isinstance(raw_mode, str):
            return _json_err(400, "Bad Request", "字段 mode 必须为字符串。")
        mode = raw_mode.strip().lower() or "preview"
        if mode not in {"preview", "detective"}:
            return _json_err(
                400,
                "Bad Request",
                "无效的 mode，必须是 preview 或 detective。",
            )

        recent_works, rw_err = _normalize_str_list_field(
            payload.get("recent_works"), field_name="recent_works"
        )
        if rw_err is not None or recent_works is None:
            return _json_err(400, "Bad Request", rw_err or "recent_works 无效。")

        raw_ocr = payload.get("ocr_text", "")
        if raw_ocr is None:
            ocr_text = ""
        elif not isinstance(raw_ocr, str):
            return _json_err(400, "Bad Request", "字段 ocr_text 必须为字符串。")
        else:
            ocr_text = raw_ocr.strip()

        raw_hint = payload.get("hint", "")
        if raw_hint is None:
            hint = ""
        elif not isinstance(raw_hint, str):
            return _json_err(400, "Bad Request", "字段 hint 必须为字符串。")
        else:
            hint = raw_hint.strip()

        cache_dir = await _resolve_media_cache_dir()
        found = await asyncio.to_thread(find_cached_media_file, cache_dir, sha256)
        if found is None:
            return _json_err(404, "Not Found", "未找到对应的缓存媒体文件。")
        file_path, _mime_type = found
        try:
            raw_bytes = await asyncio.to_thread(file_path.read_bytes)
        except OSError:
            return _json_err(404, "Not Found", "缓存媒体文件无法读取。")

        cfg = await asyncio.to_thread(
            _load_standalone_app_config,
            resolved_config_path,
        )
        kb = await _get_character_kb()

        if mode == "preview":
            if wd_tagger is None:
                return (
                    jsonify(
                        {
                            "mode": "preview",
                            "sha256": sha256,
                            "wd_available": False,
                            "message": (
                                "本地 WD-Tagger 未启用或当前为独立 WebUI 模式"
                                "（无实时推理引擎）。"
                            ),
                            "wd_result": None,
                            "direct_match": None,
                            "kb_candidates": [],
                        }
                    ),
                    200,
                )
            wd_res = await wd_tagger.predict(raw_bytes)
            if wd_res is None:
                return (
                    jsonify(
                        {
                            "mode": "preview",
                            "sha256": sha256,
                            "wd_available": False,
                            "message": (
                                "WD-Tagger 当前未启用或模型未就绪，未能输出标签。"
                            ),
                            "wd_result": None,
                            "direct_match": None,
                            "kb_candidates": [],
                        }
                    ),
                    200,
                )
            vision_cfg = _resolve_vision_runtime_cfg(cfg)
            effective_char_threshold = float(vision_cfg.wd_char_threshold)
            if wd_res.is_anime_character:
                candidates = await kb.recall_candidates(
                    wd_res.general_tags,
                    ocr_text=ocr_text,
                    recent_works=recent_works,
                    top_k=int(vision_cfg.character_kb_top_k),
                    min_matched_tags=int(vision_cfg.character_kb_min_matched_tags),
                    min_score=float(vision_cfg.character_kb_min_score),
                )
                direct_match = (
                    await kb.find_by_wd_tag(wd_res.top_character)
                    if (
                        wd_res.top_character
                        and float(wd_res.top_character_prob) > effective_char_threshold
                    )
                    else None
                )
            else:
                candidates = []
                direct_match = None
            return (
                jsonify(
                    {
                        "mode": "preview",
                        "sha256": sha256,
                        "wd_available": True,
                        "message": "",
                        "wd_result": {
                            "is_anime_character": bool(wd_res.is_anime_character),
                            "top_character": wd_res.top_character,
                            "top_character_prob": round(
                                float(wd_res.top_character_prob), 4
                            ),
                            "top_characters": [
                                {"tag": t, "prob": round(float(p), 4)}
                                for t, p in wd_res.top_characters
                            ],
                            "general_tags": {
                                k: round(float(v), 4)
                                for k, v in list(wd_res.general_tags.items())[:40]
                            },
                            "infer_ms": round(float(wd_res.infer_ms), 1),
                        },
                        "direct_match": (
                            direct_match.to_dict() if direct_match is not None else None
                        ),
                        "kb_candidates": [
                            {
                                "character": c.character.to_dict(),
                                "score": round(float(c.score), 4),
                                "matched_tags": list(c.matched_tags),
                                "matched_count": int(c.matched_count),
                                "context_bonus": round(float(c.context_bonus), 4),
                                "context_matched": bool(c.context_matched),
                            }
                            for c in candidates
                        ],
                    }
                ),
                200,
            )

        # mode == "detective"
        if character_detective is None:
            return _json_err(
                400,
                "Bad Request",
                "角色侦探未启用或当前为独立 WebUI 模式，无法执行现场联网查证。",
            )
        wd_general_tags: dict[str, float] = {}
        if wd_tagger is not None:
            try:
                wd_res = await wd_tagger.predict(raw_bytes)
                if wd_res is not None:
                    wd_general_tags = dict(wd_res.general_tags)
            except Exception:
                logger.warning(
                    "WD-Tagger preview failed prior to detective run.",
                    exc_info=True,
                )
        detective_req = DetectiveRequest(
            sha256=sha256,
            raw_bytes=raw_bytes,
            wd_general_tags=wd_general_tags,
            recent_works=tuple(recent_works),
            ocr_text=ocr_text,
            hint=hint,
        )
        outcome = await character_detective.investigate(detective_req, force=False)
        if outcome.status == "skipped" and outcome.reason == "detective_disabled":
            return _json_err(
                400,
                "Bad Request",
                "角色侦探未启用（vision.detective_enabled = false）。",
            )
        return (
            jsonify(
                {
                    "mode": "detective",
                    "sha256": sha256,
                    "outcome": {
                        "status": outcome.status,
                        "reason": outcome.reason,
                        "extracted_features": outcome.extracted_features,
                        "search_queries": list(outcome.search_queries),
                        "search_hits": int(outcome.search_hits),
                        "verified_evidence": list(outcome.verified_evidence),
                    },
                    "character": (
                        outcome.character.to_dict()
                        if outcome.character is not None
                        else None
                    ),
                }
            ),
            200,
        )

    # Reply Reference Library

    @app.get("/api/reply-refs")
    async def api_list_reply_refs() -> tuple[Response, int]:
        auth_err = _check_auth()
        if auth_err is not None:
            return auth_err
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err

        raw_pid = request.args.get("persona_id", "").strip()
        persona_filter: str | None
        if raw_pid == "__global__":
            persona_filter = ""
        elif raw_pid and raw_pid != "__all__":
            persona_filter = raw_pid
        else:
            persona_filter = None
        query = request.args.get("q", "").strip() or None

        if replay_handle is not None:
            store = ReplyRefStore(replay_handle.db)
            await store.init()
            items = await store.list_refs(persona_id=persona_filter, q=query)
        else:
            store = await _get_reply_ref_store()
            items = await store.list_refs(persona_id=persona_filter, q=query)
        return (
            jsonify(
                {
                    "items": [r.to_dict() for r in items],
                    "total": len(items),
                    "read_only": replay_handle is not None,
                }
            ),
            200,
        )

    @app.post("/api/reply-refs")
    async def api_create_reply_ref() -> tuple[Response, int]:
        auth_err = _check_auth()
        if auth_err is not None:
            return auth_err
        origin_err = _check_same_origin()
        if origin_err is not None:
            return origin_err
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            return err_resp or _json_err(
                400, "Bad Request", "无效的 JSON 请求体。"
            ), err_status
        store = await _get_reply_ref_store()
        try:
            created = await store.create_ref(payload)
        except (ValueError, OverflowError) as exc:
            return _json_err(400, "Bad Request", str(exc))
        return jsonify({"item": created.to_dict()}), 201

    @app.put("/api/reply-refs/<int:ref_id>")
    async def api_update_reply_ref(ref_id: int) -> tuple[Response, int]:
        auth_err = _check_auth()
        if auth_err is not None:
            return auth_err
        origin_err = _check_same_origin()
        if origin_err is not None:
            return origin_err
        try:
            valid_id = validate_ref_id(ref_id)
        except ValueError as exc:
            return _json_err(400, "Bad Request", str(exc))
        payload, err_resp, err_status = await _parse_json_object()
        if err_resp is not None or payload is None:
            return err_resp or _json_err(
                400, "Bad Request", "无效的 JSON 请求体。"
            ), err_status
        store = await _get_reply_ref_store()
        try:
            updated = await store.update_ref(valid_id, payload)
        except (ValueError, OverflowError) as exc:
            return _json_err(400, "Bad Request", str(exc))
        if updated is None:
            return _json_err(404, "Not Found", f"未找到回复参考条目 #{valid_id}。")
        return jsonify({"item": updated.to_dict()}), 200

    @app.delete("/api/reply-refs/<int:ref_id>")
    async def api_delete_reply_ref(ref_id: int) -> tuple[Response, int]:
        auth_err = _check_auth()
        if auth_err is not None:
            return auth_err
        origin_err = _check_same_origin()
        if origin_err is not None:
            return origin_err
        try:
            valid_id = validate_ref_id(ref_id)
        except ValueError as exc:
            return _json_err(400, "Bad Request", str(exc))
        store = await _get_reply_ref_store()
        deleted = await store.delete_ref(valid_id)
        if not deleted:
            return _json_err(404, "Not Found", f"未找到回复参考条目 #{valid_id}。")
        return jsonify({"deleted": True, "id": valid_id}), 200

    @app.post("/api/reply-refs/import")
    async def api_import_reply_refs() -> tuple[Response, int]:
        auth_err = _check_auth()
        if auth_err is not None:
            return auth_err
        origin_err = _check_same_origin()
        if origin_err is not None:
            return origin_err
        if not request.is_json:
            return _json_err(
                415,
                "Unsupported Media Type",
                "请求的 Content-Type 必须为 application/json。",
            )
        content_length = request.content_length
        if content_length is not None and content_length > max_body_bytes:
            return _json_err(
                413,
                "Payload Too Large",
                f"请求体超出最大允许大小（{max_body_bytes} 字节）。",
            )
        raw_bytes = await request.get_data(cache=False, as_text=False)
        if len(raw_bytes) > max_body_bytes:
            return _json_err(
                413,
                "Payload Too Large",
                f"请求体超出最大允许大小（{max_body_bytes} 字节）。",
            )
        try:
            parsed = json.loads(
                raw_bytes.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            return _json_err(400, "Invalid JSON", f"请求体无法解析为有效 JSON：{exc}")

        if isinstance(parsed, dict):
            raw_items = parsed.get("items")
        elif isinstance(parsed, list):
            raw_items = parsed
        else:
            raw_items = None

        if not isinstance(raw_items, list):
            return _json_err(
                400,
                "Bad Request",
                '导入数据必须为 JSON 数组或包含 "items" 数组的对象。',
            )
        if len(raw_items) > MAX_IMPORT_ITEMS:
            return _json_err(
                400,
                "Bad Request",
                f"单次最多导入 {MAX_IMPORT_ITEMS} 条参考模板。",
            )

        store = await _get_reply_ref_store()
        try:
            created = await store.import_refs(raw_items)
        except ValueError as exc:
            return _json_err(400, "Bad Request", str(exc))
        return (
            jsonify(
                {
                    "imported": len(created),
                    "items": [r.to_dict() for r in created],
                }
            ),
            201,
        )

    @app.get("/api/reply-refs/export")
    async def api_export_reply_refs() -> tuple[Response, int]:
        auth_err = _check_auth()
        if auth_err is not None:
            return auth_err
        replay_handle, replay_err = await _resolve_replay_handle()
        if replay_err is not None:
            return replay_err

        raw_pid = request.args.get("persona_id", "").strip()
        persona_filter: str | None
        if raw_pid == "__global__":
            persona_filter = ""
        elif raw_pid and raw_pid != "__all__":
            persona_filter = raw_pid
        else:
            persona_filter = None

        if replay_handle is not None:
            store = ReplyRefStore(replay_handle.db)
            await store.init()
            items = await store.list_refs(persona_id=persona_filter)
        else:
            store = await _get_reply_ref_store()
            items = await store.list_refs(persona_id=persona_filter)

        return (
            jsonify(
                {
                    "version": 1,
                    "count": len(items),
                    "items": [r.to_export_dict() for r in items],
                }
            ),
            200,
        )

    return app


class WebUIServer:
    """Async lifecycle wrapper serving the Config WebUI via Hypercorn.

    Args:
        config: Validated :class:`spectra.config.WebUIConfig`.
        config_path: Target ``config.json`` path read and written by the API.
        bot_running: Whether the server is running alongside ``SpectraBot``.
        host: Optional bind host override (defaults to ``config.host``).
        port: Optional bind port override (defaults to ``config.port``; ``0``
            binds an ephemeral OS-assigned port for testing).
        persona_store: Optional shared :class:`spectra.personas.PersonaStore`.
        sticker_store: Optional shared :class:`spectra.stickers.StickerStore`.
        adapter: Optional live :class:`spectra.napcat.NapCatAdapter`.
    """

    def __init__(
        self,
        config: WebUIConfig,
        *,
        config_path: Path | str = Path("config.json"),
        bot_running: bool = False,
        host: str | None = None,
        port: int | None = None,
        persona_store: PersonaStore | None = None,
        reply_ref_store: ReplyRefStore | None = None,
        sticker_store: StickerStore | None = None,
        diary_store: DiaryStore | None = None,
        diary_manager: DiaryManager | None = None,
        memory_store: MemoryStore | None = None,
        message_store: MessageStore | None = None,
        session_store: SessionStore | None = None,
        trace_payload_store: TracePayloadStore | None = None,
        model_call_store: ModelCallStore | None = None,
        usage_store: UsageStore | None = None,
        character_kb: CharacterKB | None = None,
        kb_store: KnowledgeBase | None = None,
        wd_tagger: WdTaggerEngine | None = None,
        character_detective: CharacterDetective | None = None,
        uptime_provider: Callable[[], tuple[float | None, float | None]] | None = None,
        adapter: NapCatAdapter | None = None,
        napcat_webui: NapCatWebUIClient | None = None,
        owner_channel: OwnerChannel | None = None,
        log_buffer: RingBufferLogHandler | None = None,
        media_cache_dir: Path | None = None,
        eval_dir: Path | str | None = None,
        on_config_saved: Callable[[AppConfig], Awaitable[None]] | None = None,
        allowed_import_roots: Sequence[Path | str] | None = None,
        llm_client: LLMClient | None = None,
        llm_client_getter: Callable[[], LLMClient | None] | None = None,
        captioner_getter: Callable[[], ImageCaptioner | None] | None = None,
    ) -> None:
        self._config = config
        self._config_path = Path(config_path)
        self._bot_running = bot_running
        self._bind_host = config.host if host is None else host
        self._bind_port = config.port if port is None else port
        if not (0 <= self._bind_port <= 65535):
            raise ValueError(
                f"WebUI bind port must be between 0 and 65535, got {self._bind_port}."
            )

        self._app = create_webui_app(
            config,
            config_path=self._config_path,
            bot_running=bot_running,
            persona_store=persona_store,
            reply_ref_store=reply_ref_store,
            sticker_store=sticker_store,
            diary_store=diary_store,
            diary_manager=diary_manager,
            memory_store=memory_store,
            message_store=message_store,
            session_store=session_store,
            trace_payload_store=trace_payload_store,
            model_call_store=model_call_store,
            usage_store=usage_store,
            character_kb=character_kb,
            kb_store=kb_store,
            wd_tagger=wd_tagger,
            character_detective=character_detective,
            uptime_provider=uptime_provider,
            adapter=adapter,
            napcat_webui=napcat_webui,
            owner_channel=owner_channel,
            log_buffer=log_buffer,
            media_cache_dir=media_cache_dir,
            eval_dir=eval_dir,
            on_config_saved=on_config_saved,
            bind_host=self._bind_host,
            allowed_import_roots=allowed_import_roots,
            llm_client=llm_client,
            llm_client_getter=llm_client_getter,
            captioner_getter=captioner_getter,
        )
        self._shutdown_event = asyncio.Event()
        self._ready_event = asyncio.Event()
        self._start_lock = asyncio.Lock()
        self._serve_task: asyncio.Task[None] | None = None
        self._captured_sockets: list[socket.socket] = []
        self._bound_host: str | None = None
        self._bound_port: int | None = None
        self._started = False
        self._closed = False

    @property
    def app(self) -> Quart:
        """Return the underlying :class:`quart.Quart` ASGI app."""
        return self._app

    @property
    def replay_registry(self) -> ReplayRunRegistry:
        """Return the bounded LRU replay registry attached to this server."""
        return self._app.config["replay_registry"]

    @property
    def config(self) -> WebUIConfig:
        """Return the active :class:`WebUIConfig`."""
        return self._config

    @property
    def config_path(self) -> Path:
        """Return the target configuration file path."""
        return self._config_path

    @property
    def bound_host(self) -> str | None:
        """Return the bound socket host once started, or ``None``."""
        return self._bound_host

    @property
    def bound_port(self) -> int | None:
        """Return the bound socket port once started, or ``None``."""
        return self._bound_port

    @property
    def url(self) -> str | None:
        """Return the HTTP URL for the bound listener, or ``None``."""
        if self._bound_host is None or self._bound_port is None:
            return None
        return _format_http_url(self._bound_host, self._bound_port)

    @property
    def is_running(self) -> bool:
        """Return ``True`` while the background Hypercorn server task is active."""
        return self._serve_task is not None and not self._serve_task.done()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    def _record_bound_sockets(self, sockets: Sockets) -> None:
        self._captured_sockets = [
            *sockets.insecure_sockets,
            *sockets.secure_sockets,
            *sockets.quic_sockets,
        ]
        for sock in (*sockets.insecure_sockets, *sockets.secure_sockets):
            sockname = sock.getsockname()
            if isinstance(sockname, tuple) and len(sockname) >= 2:
                self._bound_host = str(sockname[0])
                self._bound_port = int(sockname[1])
                return

    def _mark_listening(self) -> None:
        self._captured_sockets = []
        self._ready_event.set()

    async def start(self) -> None:
        """Start serving the Config WebUI in a background task and wait until bound."""
        async with self._start_lock:
            if self._started:
                return
            if self._closed:
                raise RuntimeError("WebUIServer has already been closed.")

            effective_token = self._config.auth_token.strip()
            if not _is_loopback_host(self._bind_host) and not effective_token:
                logger.warning(
                    "Config WebUI is binding to non-loopback host %r without an "
                    "auth_token! Set webui.auth_token or bind to 127.0.0.1 to protect "
                    "API keys and settings.",
                    self._bind_host,
                )

            hc_config = _BoundHypercornConfig(
                on_sockets_bound=self._record_bound_sockets,
                on_listening=self._mark_listening,
            )
            hc_config.bind = [_format_bind_address(self._bind_host, self._bind_port)]
            hc_config.accesslog = None
            hc_config.errorlog = None
            hc_config.graceful_timeout = 2.0
            hc_config.shutdown_timeout = 2.0

            self._serve_task = asyncio.create_task(
                hypercorn_serve(
                    self._app,
                    hc_config,
                    shutdown_trigger=self._shutdown_event.wait,
                    mode="asgi",
                ),
                name="spectra-webui-server",
            )
            ready_task = asyncio.create_task(
                self._ready_event.wait(),
                name="spectra-webui-ready",
            )
            try:
                done, _ = await asyncio.wait(
                    {ready_task, self._serve_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if self._serve_task in done:
                    ready_task.cancel()
                    await asyncio.gather(ready_task, return_exceptions=True)
                    self._serve_task.result()
                    raise RuntimeError("WebUIServer exited before listening.")
                self._started = True
            except BaseException:
                if not ready_task.done():
                    ready_task.cancel()
                    await asyncio.gather(ready_task, return_exceptions=True)
                await self.close()
                raise

            logger.info(
                "Config WebUI listening at %s (config=%s, auth=%s)",
                self.url,
                self._config_path,
                "enabled" if effective_token else "disabled",
            )

    def request_shutdown(self) -> None:
        """Signal the Hypercorn server to stop gracefully (signal-handler safe)."""
        self._shutdown_event.set()

    async def wait(self) -> None:
        """Wait until the running Hypercorn server task finishes."""
        if self._serve_task is not None:
            await self._serve_task

    async def stop(self) -> None:
        """Alias for :meth:`close` to stop the server and release resources."""
        await self.close()

    async def close(self) -> None:
        """Idempotently stop the Hypercorn server and release all sockets."""
        if self._closed:
            return
        self._closed = True
        self._started = False
        self._shutdown_event.set()

        task = self._serve_task
        self._serve_task = None
        try:
            if task is not None:
                try:
                    await asyncio.wait_for(task, timeout=5.0)
                except TimeoutError:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                except BaseException:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                    raise
        finally:
            closer = self._app.config.get("_close_owned_persona_store")
            if callable(closer):
                await closer()
            for sock in self._captured_sockets:
                try:
                    sock.close()
                except OSError:
                    pass
            self._captured_sockets = []
