"""NapCat (OneBot v11 reverse WebSocket) inbound/outbound adapter."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import math
import random
import re
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qs, unquote, urlsplit
from zoneinfo import ZoneInfo

from aiocqhttp import CQHttp

from spectra.config import AppConfig, SegmentedReplyConfig
from spectra.messages import MessageStore, render_assistant_history
from spectra.model_calls import capture_model_call_ids
from spectra.model_transport import model_call_scope
from spectra.sanitizer import clean_assistant_text
from spectra.vision import ImageCaptioner

if TYPE_CHECKING:
    from spectra.napcat_webui import NapCatWebUIClient

logger = logging.getLogger(__name__)

_DEFAULT_SEGMENTED_REGEX = r".*?[。？！~…]+|.+$"
_DEFAULT_INTERVAL = (1.5, 3.5)
_DEFAULT_LOG_BASE = 2.6
_MEMBER_CACHE_MAX_SIZE = 4096
_MEMBER_ROBOT_CACHE_TTL_SEC = 86400.0
_GROUP_LIST_CACHE_TTL_SEC = 60.0
_REPLY_SUMMARY_MAX_LEN = 200
_REPLY_LOCAL_SUMMARY_MAX_LEN = 180
_REPLY_CACHE_DOWNLOAD_TIMEOUT_SEC = 2.0
_FORWARD_SUMMARY_MAX_LEN = 300
_CARD_FIELD_MAX_LEN = 200
_QQ_MARKDOWN_MAX_LEN = 800
_QQ_MD_IMG_SENTINEL = "\x00QQMDIMG\x00"
_QQ_MD_META_ANCHOR_RE = re.compile(r"\[\]\(([^)\n]*)\)")
_QQ_MD_IMAGE_RE = re.compile(r"!\[[^\]\n]*\]\([^)\n]+\)")
_QQ_MD_IMG_RUN_RE = re.compile(
    rf"{re.escape(_QQ_MD_IMG_SENTINEL)}(?:[\s#]*{re.escape(_QQ_MD_IMG_SENTINEL)})*"
)
_QQ_MD_MQQAPI_LINK_RE = re.compile(
    r"\[([^\]\n]*)\]\((mqqapi://[^)\n]+)\)", re.IGNORECASE
)
_QQ_MD_BARE_MQQAPI_RE = re.compile(r"mqqapi://\S+", re.IGNORECASE)
_QQ_MD_HEADING_PREFIX_RE = re.compile(r"(?m)^[ \t]*#{1,6}(?:[ \t]+|$)")
_QQ_MD_TRAILING_WS_RE = re.compile(r"(?m)[ \t]+$")
_QQ_MD_MULTI_NL_RE = re.compile(r"\n{3,}")
_STICKER_SUB_TYPES = frozenset({1, 2, 3, 4, 7})
_GENERIC_STICKER_SUMMARIES = frozenset({"[动画表情]", "[表情]", "[表情包]", "[图片]"})
_HALLUCINATED_STICKER_RE = re.compile(r"\[(?:动画表情|已发表情包)(?:[:：][^\]\n]*)?\]")
_ECHOED_STICKER_TAG_RE = re.compile(r"\[表情包(?:[:：][^\]\n]*)?\]")
_HALLUCINATED_POKE_RE = re.compile(r"[\[【]\s*(?:拍一拍|拍了拍|戳一戳)[^\]】]*[\]】]")
_HALLUCINATED_ACTION_RE = re.compile(r"[\[【]\s*动作[:：][^\]】]*[\]】]")
_MUTE_RESULT_120_RE = re.compile(r'"result"\s*:\s*120\b')
VISION_PENDING_IMAGE_TAG = "[图片识别中]"
VISION_PENDING_STICKER_TAG = "[表情包识别中]"


@dataclass(slots=True, frozen=True)
class _DeferredVisionSlot:
    """One inbound media segment scheduled for background vision resolution."""

    token_index: int
    kind: Literal["sticker", "image", "mface"]
    source: str
    summary: str = ""


class GroupMutedError(RuntimeError):
    """Raised when sending to a group fails because the group or bot is muted."""

    def __init__(
        self,
        group_id: str,
        muted_until: float | None = None,
        message: str | None = None,
    ) -> None:
        self.group_id = str(group_id)
        self.muted_until = muted_until
        if message is None:
            if muted_until is not None:
                message = f"Group {self.group_id} is muted until {int(muted_until)}"
            else:
                message = f"Group {self.group_id} is muted"
        super().__init__(message)


@dataclass(slots=True, frozen=True)
class GroupMuteState:
    """Active mute state for a QQ group (bot self-ban or whole-group ban)."""

    group_id: str
    kind: Literal["self", "whole"]
    muted_until: float | None
    operator_id: str = ""
    operator_name: str = ""
    duration_sec: int = 0
    muted_at: float = 0.0
    source: str = "event"


MUTE_RECHECK_INTERVAL_SEC: float = 600.0


def _parse_napcat_bool_or_nonzero(val: Any) -> bool:
    """Safely parse NapCat int/str/bool flags (``group_all_shut``, ``whole_ban``)."""
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        s = val.strip().lower()
        if not s or s in {"0", "false", "no", "off", "none", "null"}:
            return False
        if s in {"true", "yes", "on"}:
            return True
        try:
            return float(s) != 0.0
        except ValueError:
            return False
    return False


def _is_group_info_whole_banned(group_info: Mapping[str, Any]) -> bool:
    """Return True if OneBot/NapCat ``get_group_info`` indicates whole-group mute."""
    if _parse_napcat_bool_or_nonzero(group_info.get("group_all_shut")):
        return True
    if _parse_napcat_bool_or_nonzero(group_info.get("whole_ban")):
        return True
    raw_whole_ts = group_info.get("shutup_time_whole")
    if raw_whole_ts is not None and not isinstance(raw_whole_ts, bool):
        try:
            if float(raw_whole_ts) > 0:
                return True
        except (TypeError, ValueError):
            pass
    return False


@dataclass(slots=True, frozen=True)
class UnmuteAnchor:
    """One-shot ephemeral context anchor created after bot self-ban is lifted."""

    group_id: str
    operator_name: str
    duration_sec: int
    unmuted_at: float
    expires_at: float


def _is_mute_action_error(exc: Exception) -> bool:
    """Return ``True`` if ``exc`` indicates a NapCat/OneBot group-mute send error."""
    retcode = getattr(exc, "retcode", None)
    result = getattr(exc, "result", None)
    parts: list[str] = [str(exc)]
    wording = ""
    if isinstance(result, Mapping):
        if retcode is None:
            retcode = result.get("retcode")
        for key in ("message", "wording", "msg"):
            val = result.get(key)
            if isinstance(val, str) and val:
                parts.append(val)
        raw_wording = result.get("wording")
        if isinstance(raw_wording, str):
            wording = raw_wording
    for attr in ("wording", "message", "msg"):
        val = getattr(exc, attr, None)
        if isinstance(val, str) and val:
            parts.append(val)
            if attr == "wording" and not wording:
                wording = val

    combined = " ".join(parts)
    if retcode == 120:
        return True
    if "禁言" in wording or "禁言" in combined:
        return True
    if retcode == 1200 and _MUTE_RESULT_120_RE.search(combined):
        return True
    return False


def sanitize_outbound_reply_text(
    text: str,
    *,
    has_stickers: bool = False,
) -> str:
    """Strip leaked markup and hallucinated sticker/poke/action tags from a reply."""
    cleaned = clean_assistant_text(text)
    if cleaned:
        cleaned = _HALLUCINATED_STICKER_RE.sub("", cleaned)
        cleaned = _HALLUCINATED_POKE_RE.sub("", cleaned)
        cleaned = _HALLUCINATED_ACTION_RE.sub("", cleaned)
        if has_stickers:
            cleaned = _ECHOED_STICKER_TAG_RE.sub("", cleaned)
        cleaned = clean_assistant_text(cleaned)
    return cleaned


@dataclass(slots=True, frozen=True)
class OutboundSticker:
    """Outbound sticker attachment sent alongside or instead of text bubbles."""

    file_uri: str
    description: str = ""
    summary: str = "[动画表情]"
    sticker_id: int | None = None


@dataclass(slots=True, frozen=True)
class SendResult:
    """Structured delivery outcome returned by ``send_reply``."""

    message_db_id: int | None = None
    sent_text: bool = False
    sent_sticker_ids: tuple[int, ...] = ()
    failed_sticker_ids: tuple[int, ...] = ()
    sent_sticker_indices: tuple[int, ...] = ()
    failed_sticker_indices: tuple[int, ...] = ()
    dry_run: bool = False
    platform_message_ids: tuple[str, ...] = ()

    @property
    def delivered(self) -> bool:
        """Return ``True`` iff at least text or one sticker was actually sent."""
        return (
            self.sent_text
            or bool(self.sent_sticker_indices)
            or bool(self.sent_sticker_ids)
        )


def _estimate_sticker_uri_bytes(file_uri: str) -> int:
    if file_uri.startswith("base64://"):
        return max(0, (len(file_uri) - 9) * 3 // 4)
    return len(file_uri.encode("utf-8", errors="ignore"))


def _send_fn_accepts_return_result(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == "return_result" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


async def send_reply_with_result(
    adapter: Any,
    text: str,
    *,
    stickers: Sequence[OutboundSticker] = (),
    **kwargs: Any,
) -> SendResult:
    """Invoke ``adapter.send_reply`` and return a normalized :class:`SendResult`."""
    sticker_list = list(stickers)
    call_kwargs = dict(kwargs)
    if sticker_list:
        call_kwargs["stickers"] = sticker_list
    send_fn = adapter.send_reply
    if _send_fn_accepts_return_result(send_fn):
        call_kwargs["return_result"] = True
    res = await send_fn(text, **call_kwargs)
    if isinstance(res, SendResult):
        return res
    db_id = res if isinstance(res, int) and not isinstance(res, bool) else None
    cleaned = sanitize_outbound_reply_text(text, has_stickers=bool(sticker_list))
    return SendResult(
        message_db_id=db_id,
        sent_text=bool(cleaned),
        sent_sticker_ids=tuple(
            int(s.sticker_id) for s in sticker_list if s.sticker_id is not None
        ),
        failed_sticker_ids=(),
        sent_sticker_indices=tuple(range(len(sticker_list))),
        failed_sticker_indices=(),
    )


@dataclass(slots=True, frozen=True)
class InboundPokeEvent:
    """Normalized inbound OneBot v11 poke notice event."""

    self_id: str
    group_id: str | None
    user_id: str
    target_id: str
    timestamp: int


@dataclass(slots=True, frozen=True)
class GroupRecallEvent:
    """Normalized inbound OneBot v11 ``group_recall`` notice event."""

    self_id: str
    group_id: str
    user_id: str
    operator_id: str
    message_id: str
    timestamp: int


@dataclass(slots=True, frozen=True)
class InboundMessage:
    """Normalized inbound OneBot v11 message persisted in :class:`MessageStore`.

    Attributes:
        db_id: Auto-incremented ``messages.id`` assigned upon persistence.
        message_id: OneBot v11 platform message ID.
        self_id: Bot's own QQ ID.
        group_id: Group QQ ID for group messages, or ``None`` for private chat.
        user_id: Sender QQ ID.
        sender_name: Sender's group card or nickname at receive time.
        content: Flattened text content with resolved mentions, replies, and media.
        is_mentioned_bot: ``True`` if the message explicitly ``@Bot`` or replies
            to a message sent by the bot.
        starts_with_at_other: ``True`` if the first substantive (non-empty,
            non-reply) segment ``@``-mentions another user (neither bot nor all).
        timestamp: Unix timestamp in seconds.
        reply_to_message_id: Quoted OneBot platform message ID from the first
            ``reply`` segment, if present.
        is_pure_sticker: ``True`` if the message contains no human text or
            non-sticker segments, and every media segment is either a native
            sticker or an inbound image classified as ``category="sticker"``.
        sender_role: Normalized OneBot v11 group member role (``"owner"`` or
            ``"admin"`` for group messages; ``""`` for regular members,
            private chats, or missing/unknown roles).
    """

    db_id: int
    message_id: str
    self_id: str
    group_id: str | None
    user_id: str
    sender_name: str
    content: str
    is_mentioned_bot: bool
    starts_with_at_other: bool
    timestamp: int
    reply_to_message_id: str | None = None
    is_pure_sticker: bool = False
    vision_call_ids: tuple[int, ...] = ()
    sender_role: str = ""


def _normalize_sender_role(raw: Any) -> str:
    """Normalize OneBot v11 ``sender.role`` to ``'owner'``, ``'admin'``, or ``''``."""
    if not isinstance(raw, str):
        return ""
    norm = raw.strip().lower()
    if norm in ("owner", "admin"):
        return norm
    return ""


def _parse_is_robot_flag(info: Mapping[str, Any] | None) -> bool | None:
    """Extract NapCat's optional ``is_robot`` boolean flag from member info."""
    if not isinstance(info, Mapping) or "is_robot" not in info:
        return None
    raw = info.get("is_robot")
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm == "true":
            return True
        if norm == "false":
            return False
        return None
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    return None


def _extract_inner_summary(summary: str) -> str:
    cleaned = summary.strip()
    if not cleaned or cleaned in _GENERIC_STICKER_SUMMARIES:
        return ""
    while len(cleaned) >= 2 and (
        (cleaned[0] == "[" and cleaned[-1] == "]")
        or (cleaned[0] == "【" and cleaned[-1] == "】")
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _normalize_custom_face_items(resp: Any) -> list[dict[str, Any]]:
    raw_items: Any = resp
    if isinstance(resp, Mapping):
        for key in ("data", "faces", "list", "items"):
            candidate = resp.get(key)
            if isinstance(candidate, list):
                raw_items = candidate
                break
    if not isinstance(raw_items, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, Mapping):
            out.append(dict(item))
        elif isinstance(item, str) and item.strip():
            out.append({"url": item.strip()})
    return out


def _extract_platform_message_id(resp: Any) -> str | None:
    if not isinstance(resp, Mapping):
        return None
    raw = resp.get("message_id")
    if raw is None or isinstance(raw, bool):
        return None
    cleaned = str(raw).strip()
    return cleaned or None


def _maybe_int(value: str | int) -> int | str:
    if isinstance(value, int):
        return value
    s = str(value).strip()
    if s and (s.isdigit() or (s[0] == "-" and s[1:].isdigit())):
        return int(s)
    return s


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def _strip_leading_reply_prefix(text: str) -> str:
    """Strip leading nested ``[回复 ...]`` blocks (supporting nested brackets)."""
    s = text.lstrip()
    while s.startswith("[回复"):
        if len(s) > 3 and s[3] not in (" ", "]", ":", "："):
            break
        depth = 0
        end_idx = -1
        for idx, ch in enumerate(s):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end_idx = idx
                    break
        if end_idx < 0:
            break
        s = s[end_idx + 1 :].lstrip()
    return s


def _join_tokens(tokens: list[tuple[bool, str]]) -> str:
    """Join ``(is_text, chunk)`` tokens without gluing non-text tags together."""
    out: list[str] = []
    prev_is_text: bool | None = None
    for is_text, chunk in tokens:
        if not chunk:
            continue
        if out and not (prev_is_text and is_text):
            if not out[-1][-1].isspace() and not chunk[0].isspace():
                out.append(" ")
        out.append(chunk)
        prev_is_text = is_text
    return "".join(out).strip()


def _format_json_card(raw_data: Any) -> str:
    """Extract a readable summary from an OneBot ``json`` share-card payload."""
    card_data: Any = raw_data
    if isinstance(card_data, str):
        try:
            card_data = json.loads(card_data)
        except json.JSONDecodeError:
            return "[分享卡片]"

    if isinstance(card_data, dict) and isinstance(card_data.get("data"), str):
        try:
            nested = json.loads(card_data["data"])
            if isinstance(nested, dict):
                card_data = nested
        except json.JSONDecodeError:
            pass
    elif isinstance(card_data, dict) and isinstance(card_data.get("data"), dict):
        card_data = card_data["data"]

    detail: dict[str, Any] = {}
    if isinstance(card_data, dict):
        meta = card_data.get("meta")
        if isinstance(meta, dict):
            candidate = meta.get("detail_1") or meta.get("news")
            if isinstance(candidate, dict):
                detail = candidate

    fields: list[str] = []
    for label, value in (
        ("标题", detail.get("title")),
        ("简介", detail.get("desc")),
        ("链接", detail.get("qqdocurl") or detail.get("jumpUrl")),
    ):
        if isinstance(value, str) and value.strip():
            normalized = " ".join(value.split())
            fields.append(f"{label}: {_truncate(normalized, _CARD_FIELD_MAX_LEN)}")

    if not fields:
        if isinstance(card_data, dict):
            prompt = card_data.get("prompt")
            if isinstance(prompt, str) and prompt.strip():
                normalized = " ".join(prompt.split())
                return f"[分享卡片: {_truncate(normalized, _CARD_FIELD_MAX_LEN)}]"
        return "[分享卡片]"
    return f"[分享卡片: {'; '.join(fields)}]"


def _normalize_markdown_dedup_text(text: str) -> str:
    """Normalize plain text for exact markdown fallback deduplication."""
    cleaned = _QQ_MD_HEADING_PREFIX_RE.sub("", text)
    cleaned = cleaned.replace("＠", "@")
    return " ".join(cleaned.split())


def _format_qq_markdown_details(
    raw_md: str,
    *,
    self_id: str = "",
    bot_name: str = "",
) -> tuple[str, set[str], str, str]:
    """Return ``(cleaned_body, mentions, plain_no_mentions, plain_with_labels)``."""
    if not raw_md or not raw_md.strip():
        return "", set(), "", ""

    text = raw_md.replace("\r\n", "\n").replace("\r", "\n")

    def _strip_meta_anchor(match: re.Match[str]) -> str:
        decoded = unquote(match.group(1)).strip()
        if decoded.startswith("{") and decoded.endswith("}"):
            return ""
        return match.group(0)

    text = _QQ_MD_META_ANCHOR_RE.sub(_strip_meta_anchor, text)
    text = _QQ_MD_IMAGE_RE.sub(_QQ_MD_IMG_SENTINEL, text)

    mention_targets: set[str] = set()
    self_id_norm = str(self_id or "").strip()

    body_parts: list[str] = []
    dedup_no_mention_parts: list[str] = []
    dedup_with_label_parts: list[str] = []
    cursor = 0

    for match in _QQ_MD_MQQAPI_LINK_RE.finditer(text):
        prefix = text[cursor : match.start()]
        body_parts.append(prefix)
        dedup_no_mention_parts.append(prefix)
        dedup_with_label_parts.append(prefix)
        cursor = match.end()

        raw_label = match.group(1)
        raw_url = match.group(2).strip()
        parsed = urlsplit(raw_url)
        qs = parse_qs(parsed.query, keep_blank_values=False)
        host = (parsed.netloc or "").lower()
        path = (parsed.path or "").lower()

        if host == "markdown" and path == "/mention":
            at_type = (qs.get("at_type") or [""])[0].strip().lower()
            at_tinyid = (qs.get("at_tinyid") or [""])[0].strip()
            at_uin = (qs.get("at_uin") or [""])[0].strip()
            display_name = raw_label.strip().lstrip("@＠").strip()
            is_all = (
                at_type == "all"
                or at_tinyid.lower() == "all"
                or at_uin.lower() == "all"
            )
            tinyid = at_tinyid if (at_tinyid and at_tinyid != "0") else ""
            uin = at_uin if (at_uin and at_uin != "0") else ""
            effective_id = tinyid or uin

            if is_all:
                mention_targets.add("all")
                body_parts.append("＠全体成员")
                dedup_with_label_parts.append(raw_label.strip() or "@全体成员")
            elif self_id_norm and (tinyid == self_id_norm or uin == self_id_norm):
                mention_targets.add(self_id_norm)
                self_label = str(bot_name or "").strip() or display_name or "自己"
                body_parts.append(f"＠{self_label}")
                dedup_with_label_parts.append(raw_label.strip() or f"@{self_label}")
            elif effective_id:
                if tinyid:
                    mention_targets.add(tinyid)
                if uin:
                    mention_targets.add(uin)
                if display_name:
                    body_parts.append(f"＠{display_name}({effective_id})")
                else:
                    body_parts.append(f"＠{effective_id}")
                dedup_with_label_parts.append(raw_label.strip())
            else:
                if at_tinyid == "0" or at_uin == "0":
                    mention_targets.add("0")
                if display_name:
                    body_parts.append(f"＠{display_name}")
                dedup_with_label_parts.append(raw_label.strip())
        elif host == "aio" and path == "/inlinecmd":
            cmd_label = raw_label.strip()
            if cmd_label:
                if cmd_label.startswith("[") and cmd_label.endswith("]"):
                    body_parts.append(cmd_label)
                else:
                    body_parts.append(f"[{cmd_label}]")
        else:
            label_text = raw_label.strip()
            if label_text:
                body_parts.append(label_text)
                dedup_no_mention_parts.append(label_text)
                dedup_with_label_parts.append(label_text)

    tail = text[cursor:]
    body_parts.append(tail)
    dedup_no_mention_parts.append(tail)
    dedup_with_label_parts.append(tail)

    body_text = "".join(body_parts)
    dedup_no_mention_text = "".join(dedup_no_mention_parts)
    dedup_with_label_text = "".join(dedup_with_label_parts)

    body_text = _QQ_MD_BARE_MQQAPI_RE.sub("", body_text)
    dedup_no_mention_text = _QQ_MD_BARE_MQQAPI_RE.sub("", dedup_no_mention_text)
    dedup_with_label_text = _QQ_MD_BARE_MQQAPI_RE.sub("", dedup_with_label_text)

    def _fold_img_run(match: re.Match[str]) -> str:
        count = match.group(0).count(_QQ_MD_IMG_SENTINEL)
        return f"[卡片图片×{count}]" if count > 1 else "[卡片图片]"

    body_text = _QQ_MD_IMG_RUN_RE.sub(_fold_img_run, body_text)
    dedup_no_mention_text = dedup_no_mention_text.replace(_QQ_MD_IMG_SENTINEL, " ")
    dedup_with_label_text = dedup_with_label_text.replace(_QQ_MD_IMG_SENTINEL, " ")

    body_text = _QQ_MD_HEADING_PREFIX_RE.sub("", body_text)
    body_text = _QQ_MD_TRAILING_WS_RE.sub("", body_text)
    body_text = _QQ_MD_MULTI_NL_RE.sub("\n\n", body_text).strip()
    if body_text:
        body_text = _truncate(body_text, _QQ_MARKDOWN_MAX_LEN)

    plain_no_mentions = _normalize_markdown_dedup_text(dedup_no_mention_text)
    plain_with_labels = _normalize_markdown_dedup_text(dedup_with_label_text)
    return body_text, mention_targets, plain_no_mentions, plain_with_labels


def _format_qq_markdown(
    raw_md: str,
    *,
    self_id: str = "",
    bot_name: str = "",
) -> tuple[str, set[str], str]:
    """Clean a QQ official-bot ``markdown`` card segment into readable text.

    Returns ``(cleaned_body, mention_targets, plain_text_for_dedup)``.
    All in-card mentions use full-width ``＠`` so they never trigger half-width
    ``@Bot`` or ``@user(qq)`` heuristics downstream.
    """
    cleaned_body, mention_targets, plain_no_mentions, _ = _format_qq_markdown_details(
        raw_md, self_id=self_id, bot_name=bot_name
    )
    return cleaned_body, mention_targets, plain_no_mentions


def _dedup_markdown_fallback_segments(
    raw_segments: Sequence[Mapping[str, Any]],
    *,
    self_id: str = "",
    bot_name: str = "",
) -> list[Mapping[str, Any]]:
    """Drop exact fallback ``text``/``at`` duplicates paired with QQ ``markdown`` cards.

    Runs before segment flag computation so redundant fallback ``at`` segments
    do not falsely trigger ``is_mentioned_bot`` or ``starts_with_at_other``.
    Preserves independent ``reply``, ``image``, and non-duplicate ``text``/``at``
    segments untouched.
    """
    segments = [seg for seg in raw_segments if isinstance(seg, Mapping)]
    md_candidates: list[tuple[set[str], set[str]]] = []
    for seg in segments:
        if str(seg.get("type") or "") != "markdown":
            continue
        data = seg.get("data")
        if not isinstance(data, Mapping):
            continue
        raw_md = str(data.get("content") or data.get("markdown") or "")
        if not raw_md.strip():
            continue
        cleaned_body, mentions, plain_no_mentions, plain_with_labels = (
            _format_qq_markdown_details(raw_md, self_id=self_id, bot_name=bot_name)
        )
        if not cleaned_body:
            continue
        plain_variants = {p for p in (plain_no_mentions, plain_with_labels) if p}
        if plain_variants:
            md_candidates.append((plain_variants, mentions))

    if not md_candidates:
        return segments

    def _is_exact_fallback_run(run: list[Mapping[str, Any]]) -> bool:
        text_chunks: list[str] = []
        at_targets: set[str] = set()
        for seg in run:
            seg_type = str(seg.get("type") or "")
            data = seg.get("data")
            if not isinstance(data, Mapping):
                data = {}
            if seg_type == "text":
                text_chunks.append(str(data.get("text") or ""))
            elif seg_type == "at":
                qq = str(data.get("qq") or "").strip()
                if qq.lower() == "all":
                    at_targets.add("all")
                elif qq:
                    at_targets.add(qq)
        run_plain = _normalize_markdown_dedup_text("".join(text_chunks))
        if not run_plain:
            return False
        for plain_variants, md_mentions in md_candidates:
            if run_plain not in plain_variants:
                continue
            if all(target == "0" or target in md_mentions for target in at_targets):
                return True
        return False

    result: list[Mapping[str, Any]] = []
    idx = 0
    total = len(segments)
    while idx < total:
        seg_type = str(segments[idx].get("type") or "")
        if seg_type in ("text", "at"):
            end = idx + 1
            while end < total and str(segments[end].get("type") or "") in (
                "text",
                "at",
            ):
                end += 1
            run = segments[idx:end]
            if not _is_exact_fallback_run(run):
                result.extend(run)
            idx = end
        else:
            result.append(segments[idx])
            idx += 1
    return result


def _summarize_segments(
    segments: Any,
    *,
    max_len: int,
    self_id: str = "",
    bot_name: str = "",
) -> str:
    """Non-recursive summary of OneBot message segments for quotes and forwards."""
    if isinstance(segments, str):
        return _truncate(" ".join(segments.split()), max_len)
    if not isinstance(segments, list):
        return ""

    deduped = _dedup_markdown_fallback_segments(
        segments, self_id=self_id, bot_name=bot_name
    )
    tokens: list[tuple[bool, str]] = []
    for seg in deduped:
        if not isinstance(seg, Mapping):
            continue
        seg_type = str(seg.get("type") or "")
        data = seg.get("data")
        if not isinstance(data, Mapping):
            data = {}

        if seg_type == "text":
            tokens.append((True, str(data.get("text") or "")))
        elif seg_type == "markdown":
            raw_md = str(data.get("content") or data.get("markdown") or "")
            cleaned_md, _, _ = _format_qq_markdown(
                raw_md, self_id=self_id, bot_name=bot_name
            )
            if cleaned_md:
                one_line = " ".join(cleaned_md.split())
                tokens.append((False, f"[卡片消息: {one_line}]"))
        elif seg_type == "image":
            tokens.append((False, "[图片]"))
        elif seg_type == "at":
            qq = str(data.get("qq") or "").strip()
            if qq.lower() == "all":
                tokens.append((False, "@全体成员"))
            elif qq:
                tokens.append((False, f"@{qq}"))
        elif seg_type == "reply":
            tokens.append((False, "[回复]"))
        elif seg_type in ("face", "mface"):
            tokens.append((False, "[表情]"))
        elif seg_type == "record":
            tokens.append((False, "[语音]"))
        elif seg_type == "video":
            tokens.append((False, "[视频]"))
        elif seg_type == "file":
            name = str(
                data.get("name") or data.get("file_name") or data.get("file") or ""
            ).strip()
            tokens.append((False, f"[文件: {name}]" if name else "[文件]"))
        elif seg_type == "json":
            tokens.append((False, _format_json_card(data)))
        elif seg_type == "forward":
            tokens.append((False, "[合并转发]"))

    joined = " ".join(_join_tokens(tokens).split())
    return _truncate(joined, max_len)


def _count_words(text: str) -> int:
    if all(ord(c) < 128 for c in text):
        return len(text.split())
    return sum(1 for c in text if c.isalnum())


def _resolve_log_base(value: float | str | None) -> float:
    """Return a finite log base > 1 accepted by ``math.log``, or the default."""
    try:
        log_base = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        logger.warning("Failed to parse segmented-reply log base: %s", exc)
        return _DEFAULT_LOG_BASE
    if not math.isfinite(log_base) or log_base <= 1.0:
        logger.warning(
            "Unusable segmented-reply log base %r; using default %s.",
            log_base,
            _DEFAULT_LOG_BASE,
        )
        return _DEFAULT_LOG_BASE
    return log_base


def _parse_random_interval(interval: str) -> tuple[float, float]:
    """Parse ``'low,high'`` interval string matching AstrBot's ``RespondStage``."""
    parts = interval.replace(" ", "").split(",")
    if len(parts) != 2:
        logger.warning(
            "Invalid segmented-reply interval %r; using default %s.",
            interval,
            _DEFAULT_INTERVAL,
        )
        return _DEFAULT_INTERVAL
    try:
        low, high = float(parts[0]), float(parts[1])
    except ValueError as exc:
        logger.warning("Failed to parse segmented-reply interval %r: %s", interval, exc)
        return _DEFAULT_INTERVAL
    if not (math.isfinite(low) and math.isfinite(high)) or low < 0 or high < 0:
        logger.warning(
            "Unusable segmented-reply interval %r; using default %s.",
            interval,
            _DEFAULT_INTERVAL,
        )
        return _DEFAULT_INTERVAL
    return (low, high)


def _calc_segment_interval(piece: str, seg_cfg: SegmentedReplyConfig) -> float:
    """Compute per-segment typing pause matching AstrBot's ``_calc_comp_interval``."""
    if seg_cfg.interval_method == "log":
        wc = _count_words(piece)
        base_delay = math.log(wc + 1, _resolve_log_base(seg_cfg.log_base))
        return random.uniform(base_delay, base_delay + 0.5)
    low, high = _parse_random_interval(seg_cfg.interval)
    return random.uniform(low, high)


def _split_text_by_words_with_raw(
    text: str, split_words: list[str]
) -> list[tuple[str, str]]:
    """Split text using delimiter words, preserving ``(raw, stripped)`` pairs."""
    words = [w for w in split_words if w]
    if not words:
        return [(text, text)]
    ordered = sorted(words, key=len, reverse=True)
    escaped = [re.escape(word) for word in ordered]
    pattern = re.compile(f"(.*?({'|'.join(escaped)})|.+$)", re.DOTALL)
    segments = pattern.findall(text)
    result: list[tuple[str, str]] = []
    for seg in segments:
        raw = seg[0] if isinstance(seg, tuple) else seg
        if not isinstance(raw, str):
            continue
        content = raw
        for word in ordered:
            if content.endswith(word):
                content = content[: -len(word)]
                break
        if content.strip():
            result.append((raw, content))
    return result or [(text, text)]


def _split_text_by_words(text: str, split_words: list[str]) -> list[str]:
    """Split text using delimiter words matching AstrBot's ``_split_text_by_words``."""
    return [content for _, content in _split_text_by_words_with_raw(text, split_words)]


def should_segment_reply_text(
    text: str,
    seg_cfg: SegmentedReplyConfig,
    *,
    forward_threshold: int | None = None,
) -> bool:
    """Return True iff ``text`` qualifies for segmented outbound delivery."""
    if forward_threshold is not None and len(text) > forward_threshold:
        return False
    return (
        bool(seg_cfg.enable)
        and len(text) <= seg_cfg.words_count_threshold
        and "```" not in text
    )


def _split_line_segments(
    line: str, seg_cfg: SegmentedReplyConfig
) -> list[tuple[str, str]]:
    """Split a single non-empty line (without ``re.DOTALL`` swallowing newlines)."""
    if seg_cfg.split_mode == "words":
        return _split_text_by_words_with_raw(line, seg_cfg.split_words)
    pattern = seg_cfg.regex
    try:
        matches = list(re.finditer(pattern, line))
    except re.error as exc:
        logger.warning(
            "Invalid segmented_regex %r (%s); falling back to default.",
            pattern,
            exc,
        )
        matches = list(re.finditer(_DEFAULT_SEGMENTED_REGEX, line))
    return [(m.group(0), m.group(0)) for m in matches if m.group(0)]


def split_reply_segments(
    text: str, seg_cfg: SegmentedReplyConfig
) -> list[tuple[str, str]]:
    """Split outbound reply text into ``(raw_piece, cleaned_piece)`` bubble pairs.

    Explicit newlines are always split into separate lines first (never
    swallowed by ``re.DOTALL``), and each non-empty line is then sub-split
    according to ``seg_cfg`` (``words`` or ``regex``).
    """
    cleanup_rule = seg_cfg.content_cleanup_rule
    cleanup_pattern: re.Pattern[str] | None = None
    if cleanup_rule:
        try:
            cleanup_pattern = re.compile(cleanup_rule)
        except re.error as exc:
            logger.warning(
                "Invalid content_cleanup_rule %r (%s); skipping cleanup.",
                cleanup_rule,
                exc,
            )

    pairs: list[tuple[str, str]] = []
    for line_with_nl in text.splitlines(keepends=True):
        line_body = line_with_nl.rstrip("\r\n")
        line_nl = line_with_nl[len(line_body) :]
        if not line_body.strip():
            continue
        line_raw_pairs = _split_line_segments(line_body, seg_cfg)
        line_pairs: list[tuple[str, str]] = []
        for raw_piece, piece in line_raw_pairs:
            if cleanup_pattern is not None:
                piece = cleanup_pattern.sub("", piece)
            stripped = piece.strip()
            if stripped:
                line_pairs.append((raw_piece, stripped))
        if line_pairs and line_nl:
            last_raw, last_clean = line_pairs[-1]
            line_pairs[-1] = (f"{last_raw}{line_nl}", last_clean)
        pairs.extend(line_pairs)
    return pairs or [(text, text)]


def resolve_outbound_reply_segments(
    text: str,
    seg_cfg: SegmentedReplyConfig,
    *,
    forward_threshold: int | None = None,
) -> list[tuple[str, str]]:
    """Return actual outbound bubble segments honoring ``enable`` and length caps."""
    if not text:
        return []
    if not should_segment_reply_text(
        text, seg_cfg, forward_threshold=forward_threshold
    ):
        return [(text, text.strip() or text)]
    return split_reply_segments(text, seg_cfg)


def split_reply_text(text: str, seg_cfg: SegmentedReplyConfig) -> list[str]:
    """Split outbound reply text into logical bubbles using ``seg_cfg``."""
    return [cleaned for _, cleaned in split_reply_segments(text, seg_cfg)]


class NapCatAdapter:
    """OneBot v11 reverse WebSocket adapter backed by :class:`aiocqhttp.CQHttp`.

    Args:
        config: Root :class:`spectra.config.AppConfig`.
        message_store: Initialized :class:`spectra.messages.MessageStore`.
        captioner: Optional :class:`spectra.vision.ImageCaptioner` for images.
        on_message: Optional async callback invoked after persisting each
            allowed inbound message.
        sleep_fn: Optional async sleep function override for segmented reply
            delays (defaults to :func:`asyncio.sleep`).
    """

    def __init__(
        self,
        config: AppConfig,
        message_store: MessageStore,
        captioner: ImageCaptioner | None = None,
        on_message: Callable[[InboundMessage], Awaitable[None]] | None = None,
        *,
        on_poke: Callable[[InboundPokeEvent], Awaitable[None]] | None = None,
        on_group_recall: Callable[[GroupRecallEvent], Awaitable[None]] | None = None,
        on_self_connected: Callable[[str], None] | None = None,
        recent_works_provider: (
            Callable[[str | None], Awaitable[Sequence[str]]] | None
        ) = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        wall_clock_fn: Callable[[], float] = time.time,
        defer_vision: bool = False,
        vision_concurrency: int = 4,
    ) -> None:
        self._config = config
        self._message_store = message_store
        self._captioner = captioner
        self._on_message = on_message
        self._on_poke = on_poke
        self._on_group_recall = on_group_recall
        self._on_self_connected = on_self_connected
        self._recent_works_provider = recent_works_provider
        self._sleep = sleep_fn or asyncio.sleep
        self._wall_clock = wall_clock_fn
        self._defer_vision: bool = bool(defer_vision)
        self._vision_semaphore = asyncio.Semaphore(max(1, int(vision_concurrency)))
        self._inflight_vision_tasks: dict[str, dict[int, asyncio.Task[None]]] = {}
        self._vision_call_ids_by_msg: dict[int, tuple[int, ...]] = {}
        self._pure_sticker_by_msg: dict[int, bool] = {}

        self._bot = CQHttp(
            use_ws_reverse=True,
            access_token=config.napcat.access_token or None,
            api_timeout_sec=60,
        )
        self._member_cache: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._member_robot_cache: OrderedDict[
            tuple[str, str], tuple[bool | None, float]
        ] = OrderedDict()
        self._group_name_cache: OrderedDict[str, str] = OrderedDict()
        self._group_list_cache: tuple[float, list[dict[str, str]]] | None = None
        self._user_name_cache: OrderedDict[str, str] = OrderedDict()
        self._self_muted_groups: dict[str, GroupMuteState] = {}
        self._whole_muted_groups: dict[str, GroupMuteState] = {}
        self._self_roles: dict[str, str] = {}
        self._unmute_anchors: dict[str, UnmuteAnchor] = {}
        self._mute_sync_due: bool = False
        self._last_mute_recheck_ts: float = 0.0
        self._db: Any | None = getattr(message_store, "_db", None)
        self._mute_table_ready: bool = False
        self._bg_mute_tasks: set[asyncio.Task[Any]] = set()
        self._shutdown_event = asyncio.Event()
        self._last_self_id: str | None = None
        self._last_heartbeat_at: float | None = None
        self._last_connected_at: float | None = None
        self._qq_online: bool | None = None
        self._last_lifecycle_event: str = ""
        self._reconnect_attempts: int = 0
        self._last_reconnect_at: float | None = None
        self._last_error: str = ""
        self._quick_login_attempted_in_outage: bool = False
        self._watchdog_task: asyncio.Task[None] | None = None
        self._watchdog_stop_event: asyncio.Event | None = None
        self._watchdog_webui: NapCatWebUIClient | None = None

        @self._bot.on_message("group")
        async def _on_group_message(event: Mapping[str, Any]) -> None:
            await self.handle_event(event)

        @self._bot.on_message("private")
        async def _on_private_message(event: Mapping[str, Any]) -> None:
            await self.handle_event(event)

        @self._bot.on_notice("notify")
        async def _on_notify(event: Mapping[str, Any]) -> None:
            await self.handle_poke_event(event)

        @self._bot.on_notice("group_ban")
        async def _on_group_ban(event: Mapping[str, Any]) -> None:
            await self.handle_group_ban_event(event)

        @self._bot.on_notice("group_recall")
        async def _on_group_recall(event: Mapping[str, Any]) -> None:
            await self.handle_group_recall_event(event)

        @self._bot.on_meta_event("heartbeat")
        async def _on_heartbeat(event: Mapping[str, Any]) -> None:
            await self.handle_heartbeat_event(event)

        @self._bot.on_meta_event("lifecycle")
        async def _on_lifecycle(event: Mapping[str, Any]) -> None:
            await self.handle_lifecycle_event(event)

    def _notify_self_connected(self, self_id: str) -> None:
        if not self_id:
            return
        prev = self._last_self_id
        self._last_self_id = self_id
        if self._on_self_connected is not None and self_id != prev:
            try:
                self._on_self_connected(self_id)
            except Exception:
                logger.exception(
                    "Unhandled exception in on_self_connected callback (self_id=%s)",
                    self_id,
                )

    @property
    def bot(self) -> CQHttp:
        """Return the underlying :class:`aiocqhttp.CQHttp` client."""
        return self._bot

    @property
    def self_id(self) -> str | None:
        """Return the last observed bot QQ ID, if connected."""
        return self._last_self_id

    async def get_group_name(self, group_id: str) -> str | None:
        """Return cached or live QQ group name via ``get_group_info``."""
        gid = str(group_id).strip()
        if not gid:
            return None
        cached = self._group_name_cache.get(gid)
        if cached is not None:
            self._group_name_cache.move_to_end(gid)
            return cached
        _, routing = self._build_routing(self._last_self_id)
        try:
            info = await self._call_action(
                "get_group_info",
                group_id=_maybe_int(gid),
                no_cache=False,
                **routing,
            )
        except Exception:
            return None
        if not isinstance(info, Mapping):
            return None
        name = str(info.get("group_name") or "").strip()
        if not name:
            return None
        self._group_name_cache[gid] = name
        self._group_name_cache.move_to_end(gid)
        while len(self._group_name_cache) > _MEMBER_CACHE_MAX_SIZE:
            self._group_name_cache.popitem(last=False)
        return name

    async def list_groups(self) -> list[dict[str, str]]:
        """Return joined QQ groups via OneBot ``get_group_list`` with ~60s cache."""
        now = float(self._wall_clock())
        if self._group_list_cache is not None:
            cached_at, cached_items = self._group_list_cache
            if (now - cached_at) < _GROUP_LIST_CACHE_TTL_SEC:
                return [dict(item) for item in cached_items]

        _, routing = self._build_routing(self._last_self_id)
        try:
            raw = await self._call_action("get_group_list", **routing)
        except Exception:
            logger.debug("Failed to query get_group_list", exc_info=True)
            return []

        if isinstance(raw, Mapping):
            raw_items: Any = raw.get("data")
        else:
            raw_items = raw
        if not isinstance(raw_items, list):
            return []

        seen: set[str] = set()
        groups: list[dict[str, str]] = []
        for entry in raw_items:
            if not isinstance(entry, Mapping):
                continue
            raw_gid = entry.get("group_id")
            if raw_gid is None or isinstance(raw_gid, bool):
                continue
            gid = str(raw_gid).strip()
            if not gid or gid == "0" or gid in seen:
                continue
            seen.add(gid)
            gname = str(entry.get("group_name") or "").strip()
            groups.append({"group_id": gid, "group_name": gname})
            if gname:
                self._group_name_cache[gid] = gname
                self._group_name_cache.move_to_end(gid)
                while len(self._group_name_cache) > _MEMBER_CACHE_MAX_SIZE:
                    self._group_name_cache.popitem(last=False)

        self._group_list_cache = (now, groups)
        return [dict(item) for item in groups]

    async def get_user_nickname(self, user_id: str) -> str | None:
        """Return cached or live QQ nickname via ``get_stranger_info``."""
        uid = str(user_id).strip()
        if not uid:
            return None
        cached = self._user_name_cache.get(uid)
        if cached is not None:
            self._user_name_cache.move_to_end(uid)
            return cached
        _, routing = self._build_routing(self._last_self_id)
        try:
            info = await self._call_action(
                "get_stranger_info",
                user_id=_maybe_int(uid),
                no_cache=False,
                **routing,
            )
        except Exception:
            return None
        if not isinstance(info, Mapping):
            return None
        name = str(info.get("remark") or info.get("nickname") or "").strip()
        if not name:
            return None
        self._user_name_cache[uid] = name
        self._user_name_cache.move_to_end(uid)
        while len(self._user_name_cache) > _MEMBER_CACHE_MAX_SIZE:
            self._user_name_cache.popitem(last=False)
        return name

    async def _call_action(self, action: str, **params: Any) -> Any:
        return await self._bot.call_action(action, **params)

    def _cache_member_name(self, group_id: str, user_id: str, name: str) -> None:
        key = (group_id, user_id)
        self._member_cache[key] = name
        self._member_cache.move_to_end(key)
        while len(self._member_cache) > _MEMBER_CACHE_MAX_SIZE:
            self._member_cache.popitem(last=False)

    def _cache_member_robot(
        self,
        group_id: str,
        user_id: str,
        is_robot: bool | None,
        *,
        now: float | None = None,
    ) -> None:
        key = (str(group_id).strip(), str(user_id).strip())
        if not key[0] or not key[1]:
            return
        cur = time.monotonic() if now is None else float(now)
        self._member_robot_cache[key] = (is_robot, cur + _MEMBER_ROBOT_CACHE_TTL_SEC)
        self._member_robot_cache.move_to_end(key)
        while len(self._member_robot_cache) > _MEMBER_CACHE_MAX_SIZE:
            self._member_robot_cache.popitem(last=False)

    def get_cached_member_is_robot(
        self,
        group_id: str | None,
        user_id: str,
        *,
        now: float | None = None,
    ) -> tuple[bool, bool | None]:
        """Return ``(hit, is_robot)`` from the 24h in-memory TTL cache."""
        if group_id is None:
            return False, None
        key = (str(group_id).strip(), str(user_id).strip())
        if not key[0] or not key[1]:
            return False, None
        entry = self._member_robot_cache.get(key)
        if entry is None:
            return False, None
        val, expires_at = entry
        cur = time.monotonic() if now is None else float(now)
        if expires_at <= cur:
            self._member_robot_cache.pop(key, None)
            return False, None
        self._member_robot_cache.move_to_end(key)
        return True, val

    async def probe_member_is_robot(
        self,
        group_id: str | None,
        user_id: str,
        *,
        self_id: str | None = None,
    ) -> bool | None:
        """Return cached or live ``is_robot`` flag via ``get_group_member_info``."""
        if group_id is None:
            return None
        gid = str(group_id).strip()
        uid = str(user_id).strip()
        if not gid or not uid:
            return None
        hit, cached_val = self.get_cached_member_is_robot(gid, uid)
        if hit:
            return cached_val
        _, routing = self._build_routing(self_id or self._last_self_id)
        try:
            info = await self._call_action(
                "get_group_member_info",
                group_id=_maybe_int(gid),
                user_id=_maybe_int(uid),
                no_cache=False,
                **routing,
            )
        except Exception as exc:
            logger.debug(
                "Failed to probe member is_robot for (%s, %s): %s", gid, uid, exc
            )
            return None
        if not isinstance(info, Mapping):
            return None
        name = str(info.get("card") or info.get("nickname") or "").strip()
        if name and (gid, uid) not in self._member_cache:
            self._cache_member_name(gid, uid, name)
        parsed = _parse_is_robot_flag(info)
        self._cache_member_robot(gid, uid, parsed)
        return parsed

    def get_cached_member_name(
        self,
        group_id: str | None,
        user_id: str,
    ) -> str | None:
        """Return a cached group display name for ``user_id``, if known."""
        if group_id is None:
            return None
        key = (str(group_id), str(user_id))
        cached = self._member_cache.get(key)
        if cached is not None:
            self._member_cache.move_to_end(key)
        return cached

    async def _resolve_member_name(
        self,
        group_id: str | None,
        qq: str,
        routing: dict[str, Any],
    ) -> str | None:
        if group_id is None:
            return None
        key = (group_id, qq)
        cached = self._member_cache.get(key)
        if cached is not None:
            self._member_cache.move_to_end(key)
            return cached

        try:
            info = await self._call_action(
                "get_group_member_info",
                group_id=_maybe_int(group_id),
                user_id=_maybe_int(qq),
                no_cache=False,
                **routing,
            )
        except Exception as exc:
            logger.warning(
                "Failed to resolve member name for (%s, %s): %s", group_id, qq, exc
            )
            return None

        if not isinstance(info, Mapping):
            return None
        self._cache_member_robot(group_id, qq, _parse_is_robot_flag(info))
        name = str(info.get("card") or info.get("nickname") or "").strip()
        if not name:
            return None
        self._cache_member_name(group_id, qq, name)
        return name

    async def _lookup_cached_media_tag_for_quote(
        self,
        source: str,
        *,
        is_sticker: bool,
    ) -> str | None:
        """Resolve an image/sticker tag from local ``image_cache`` (zero VLM)."""
        if not source or self._captioner is None:
            return None
        lookup_fn = getattr(self._captioner, "lookup_cached_tag", None)
        if callable(lookup_fn):
            try:
                return await lookup_fn(
                    source,
                    is_sticker=is_sticker,
                    nsfw_mode=self._config.vision.nsfw_mode,
                    download_timeout_sec=_REPLY_CACHE_DOWNLOAD_TIMEOUT_SEC,
                )
            except Exception:
                return None

        # Compatibility fallback for minimal test doubles with try_cached_*.
        if is_sticker:
            probe = getattr(self._captioner, "try_cached_caption_with_media", None)
            if callable(probe):
                try:
                    hit, caption, _, _ = await probe(source)
                    if hit and caption:
                        return f"[表情包: {caption}]"
                except Exception:
                    return None
            return None

        probe = getattr(self._captioner, "try_cached_analyze_with_media", None)
        if callable(probe):
            try:
                hit, typed_res, _, _ = await probe(source)
                if hit and typed_res is not None:
                    return typed_res.format_tag(nsfw_mode=self._config.vision.nsfw_mode)
            except Exception:
                return None
        return None

    async def _summarize_segments_with_cache(
        self,
        segments: Any,
        *,
        max_len: int,
        self_id: str = "",
    ) -> str:
        """Summarize segments, restoring cached vision tags without calling VLM."""
        effective_self_id = str(self_id or self._last_self_id or "").strip()
        if not isinstance(segments, list) or self._captioner is None:
            return _summarize_segments(
                segments,
                max_len=max_len,
                self_id=effective_self_id,
                bot_name=self._config.napcat.bot_name,
            )

        deduped = _dedup_markdown_fallback_segments(
            segments,
            self_id=effective_self_id,
            bot_name=self._config.napcat.bot_name,
        )
        tokens: list[tuple[bool, str]] = []
        for seg in deduped:
            if not isinstance(seg, Mapping):
                continue
            seg_type = str(seg.get("type") or "")
            data = seg.get("data")
            if not isinstance(data, Mapping):
                data = {}

            if seg_type == "text":
                tokens.append((True, str(data.get("text") or "")))
            elif seg_type == "markdown":
                raw_md = str(data.get("content") or data.get("markdown") or "")
                cleaned_md, _, _ = _format_qq_markdown(
                    raw_md,
                    self_id=effective_self_id,
                    bot_name=self._config.napcat.bot_name,
                )
                if cleaned_md:
                    one_line = " ".join(cleaned_md.split())
                    tokens.append((False, f"[卡片消息: {one_line}]"))
            elif seg_type == "image":
                raw_sub_type = data.get("sub_type", 0)
                try:
                    sub_type = (
                        int(raw_sub_type) if not isinstance(raw_sub_type, bool) else 0
                    )
                except (TypeError, ValueError):
                    sub_type = 0
                summary = str(data.get("summary") or "").strip()
                emoji_id = str(data.get("emoji_id") or "").strip()
                is_sticker = (
                    (sub_type in _STICKER_SUB_TYPES)
                    or bool(emoji_id)
                    or (summary == "[动画表情]")
                )
                source = str(data.get("url") or data.get("file") or "").strip()
                cached_tag = await self._lookup_cached_media_tag_for_quote(
                    source,
                    is_sticker=is_sticker,
                )
                if cached_tag:
                    tokens.append((False, cached_tag))
                else:
                    tokens.append((False, "[图片]"))
            elif seg_type == "mface":
                source = str(data.get("url") or "").strip()
                cached_tag = await self._lookup_cached_media_tag_for_quote(
                    source,
                    is_sticker=True,
                )
                if cached_tag:
                    tokens.append((False, cached_tag))
                else:
                    tokens.append((False, "[表情]"))
            elif seg_type == "at":
                qq = str(data.get("qq") or "").strip()
                if qq.lower() == "all":
                    tokens.append((False, "@全体成员"))
                elif qq:
                    tokens.append((False, f"@{qq}"))
            elif seg_type == "reply":
                tokens.append((False, "[回复]"))
            elif seg_type == "face":
                tokens.append((False, "[表情]"))
            elif seg_type == "record":
                tokens.append((False, "[语音]"))
            elif seg_type == "video":
                tokens.append((False, "[视频]"))
            elif seg_type == "file":
                name = str(
                    data.get("name") or data.get("file_name") or data.get("file") or ""
                ).strip()
                tokens.append((False, f"[文件: {name}]" if name else "[文件]"))
            elif seg_type == "json":
                tokens.append((False, _format_json_card(data)))
            elif seg_type == "forward":
                tokens.append((False, "[合并转发]"))

        joined = " ".join(_join_tokens(tokens).split())
        return _truncate(joined, max_len)

    async def _resolve_reply_segment(
        self,
        data: Mapping[str, Any],
        self_id: str,
        routing: dict[str, Any],
        *,
        group_id: str | None = None,
        user_id: str = "",
    ) -> tuple[str, bool]:
        reply_id = data.get("id")
        if reply_id is None or isinstance(reply_id, bool):
            return "[回复]", False
        reply_id_str = str(reply_id).strip()
        if not reply_id_str:
            return "[回复]", False

        # L1: Zero-latency local MessageStore lookup (restores already-captioned
        # image/sticker tags and enforces recalled-message privacy).
        if self._message_store is not None and (group_id is not None or user_id):
            try:
                db_id = await self._message_store.resolve_platform_message_id(
                    platform_message_id=reply_id_str,
                    group_id=group_id,
                    user_id=user_id,
                )
                local_rec = (
                    await self._message_store.get_message(db_id)
                    if db_id is not None
                    else None
                )
            except Exception:
                local_rec = None

            if local_rec is not None:
                is_reply_to_bot = (local_rec.role == "assistant") or bool(
                    self_id and str(local_rec.user_id) == self_id
                )
                reply_name = (
                    str(
                        local_rec.sender_name or local_rec.user_id or "未知用户"
                    ).strip()
                    or "未知用户"
                )
                if getattr(local_rec, "recalled", False):
                    return f"[回复 {reply_name}: [已撤回]]", is_reply_to_bot
                raw_local = (
                    render_assistant_history(local_rec.content, local_rec.media)
                    if local_rec.role == "assistant"
                    else str(local_rec.content or "")
                )
                has_pending_vision = (
                    VISION_PENDING_IMAGE_TAG in raw_local
                    or VISION_PENDING_STICKER_TAG in raw_local
                )
                if not has_pending_vision:
                    stripped = _strip_leading_reply_prefix(raw_local)
                    normalized = " ".join(stripped.split())
                    summary = _truncate(normalized, _REPLY_LOCAL_SUMMARY_MAX_LEN)
                    if summary:
                        return f"[回复 {reply_name}: {summary}]", is_reply_to_bot
                    return f"[回复 {reply_name}]", is_reply_to_bot

        # L2: Fallback to OneBot get_msg + local image_cache SHA-256 lookup (no VLM).
        try:
            resp = await self._call_action(
                "get_msg",
                message_id=_maybe_int(reply_id_str),
                **routing,
            )
        except Exception as exc:
            logger.warning("Failed to fetch quoted message %s: %s", reply_id_str, exc)
            return "[回复]", False

        if not isinstance(resp, Mapping):
            return "[回复]", False

        sender = resp.get("sender")
        sender_map = sender if isinstance(sender, Mapping) else {}
        reply_sender_id = str(
            sender_map.get("user_id") or resp.get("user_id") or ""
        ).strip()
        is_reply_to_bot = bool(reply_sender_id and reply_sender_id == self_id)
        reply_name = str(
            sender_map.get("card")
            or sender_map.get("nickname")
            or reply_sender_id
            or "未知用户"
        ).strip()
        summary = await self._summarize_segments_with_cache(
            resp.get("message"),
            max_len=_REPLY_SUMMARY_MAX_LEN,
            self_id=self_id,
        )
        if summary:
            return f"[回复 {reply_name}: {summary}]", is_reply_to_bot
        return f"[回复 {reply_name}]", is_reply_to_bot

    async def _resolve_forward_segment(
        self,
        data: Mapping[str, Any],
        routing: dict[str, Any],
    ) -> str:
        forward_id = data.get("id")
        if forward_id is None or str(forward_id).strip() == "":
            return "[合并转发]"

        try:
            resp = await self._call_action(
                "get_forward_msg",
                id=str(forward_id),
                **routing,
            )
        except Exception as exc:
            logger.warning("Failed to fetch forward message %s: %s", forward_id, exc)
            return "[合并转发]"

        if not isinstance(resp, Mapping):
            return "[合并转发]"

        nodes = resp.get("messages")
        if not isinstance(nodes, list):
            nodes = resp.get("message")
        if not isinstance(nodes, list):
            return "[合并转发]"

        entries: list[str] = []
        for node in nodes:
            if not isinstance(node, Mapping):
                continue
            node_data = node.get("data")
            payload = node_data if isinstance(node_data, Mapping) else node
            sender = payload.get("sender")
            sender_map = sender if isinstance(sender, Mapping) else {}
            name = str(
                sender_map.get("card")
                or sender_map.get("nickname")
                or payload.get("nickname")
                or payload.get("name")
                or sender_map.get("user_id")
                or payload.get("user_id")
                or payload.get("uin")
                or "未知用户"
            ).strip()
            body = payload.get("content")
            if body is None:
                body = payload.get("message")
            text = _summarize_segments(
                body,
                max_len=_FORWARD_SUMMARY_MAX_LEN,
                self_id=self._last_self_id or "",
            )
            if text:
                entries.append(f"{name}: {text}")

        if not entries:
            return "[合并转发]"
        summary = _truncate(" | ".join(entries), _FORWARD_SUMMARY_MAX_LEN)
        return f"[合并转发: {summary}]"

    async def fetch_message_segments(
        self,
        platform_message_id: str,
        self_id: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """Read-only OneBot ``get_msg`` lookup returning normalized segment dicts."""
        msg_id = str(platform_message_id or "").strip()
        if not msg_id:
            return None
        resolved_self_id = str(self_id or self._last_self_id or "").strip()
        routing: dict[str, Any] = (
            {"self_id": _maybe_int(resolved_self_id)} if resolved_self_id else {}
        )
        try:
            resp = await self._call_action(
                "get_msg",
                message_id=_maybe_int(msg_id),
                **routing,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(
                "fetch_message_segments failed (message_id=%s): %s", msg_id, exc
            )
            return None
        if not isinstance(resp, Mapping):
            return None
        raw_message = resp.get("message")
        if not isinstance(raw_message, list):
            return None
        return [dict(seg) for seg in raw_message if isinstance(seg, Mapping)]

    async def fetch_forward_segments(
        self,
        forward_id: str,
        self_id: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """Read-only OneBot ``get_forward_msg`` lookup returning forward node dicts."""
        fid = str(forward_id or "").strip()
        if not fid:
            return None
        resolved_self_id = str(self_id or self._last_self_id or "").strip()
        routing: dict[str, Any] = (
            {"self_id": _maybe_int(resolved_self_id)} if resolved_self_id else {}
        )
        try:
            resp = await self._call_action(
                "get_forward_msg",
                id=fid,
                **routing,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("fetch_forward_segments failed (forward_id=%s): %s", fid, exc)
            return None
        if not isinstance(resp, Mapping):
            return None
        nodes = resp.get("messages")
        if not isinstance(nodes, list):
            nodes = resp.get("message")
        if not isinstance(nodes, list):
            return None
        return [dict(node) for node in nodes if isinstance(node, Mapping)]

    async def handle_event(
        self,
        event: Mapping[str, Any],
        *,
        resolve_reply: bool = True,
    ) -> InboundMessage | None:
        """Process a raw OneBot v11 message event, persist it, and dispatch callback.

        Args:
            event: OneBot v11 message event mapping.
            resolve_reply: Whether ``reply`` segments should be resolved via
                ``get_msg`` (1 level only).

        Returns:
            Persisted :class:`InboundMessage`, or ``None`` if ignored or empty.
        """
        raw_self_id = event.get("self_id")
        raw_user_id = event.get("user_id")
        if raw_self_id is None or raw_user_id is None:
            return None

        self_id = str(raw_self_id).strip()
        user_id = str(raw_user_id).strip()
        if not self_id or not user_id:
            return None

        message_type = str(event.get("message_type") or "").strip().lower()
        raw_group_id = event.get("group_id")
        if message_type == "private" or raw_group_id is None:
            group_id: str | None = None
        else:
            gid_str = str(raw_group_id).strip()
            group_id = None if gid_str in ("", "0") else gid_str

        if not self._config.access.is_allowed(
            group_id=group_id,
            user_id=user_id,
            self_id=self_id,
        ):
            return None

        raw_segments = event.get("message")
        if not isinstance(raw_segments, list):
            return None

        self._notify_self_connected(self_id)
        routing: dict[str, Any] = {"self_id": _maybe_int(self_id)} if self_id else {}

        sender = event.get("sender")
        sender_map = sender if isinstance(sender, Mapping) else {}
        sender_name = (
            str(sender_map.get("card") or sender_map.get("nickname") or user_id).strip()
            or user_id
        )
        sender_role = (
            _normalize_sender_role(sender_map.get("role"))
            if group_id is not None
            else ""
        )
        message_id = str(event.get("message_id") or "")
        raw_time = event.get("time")
        try:
            timestamp = int(raw_time) if raw_time is not None else int(time.time())
        except (TypeError, ValueError):
            timestamp = int(time.time())

        is_mentioned_bot = False
        starts_with_at_other = False
        saw_substantive_segment = False
        saw_sticker = False
        has_non_sticker_content = False
        reply_to_message_id: str | None = None
        tokens: list[tuple[bool, str]] = []
        media_items: list[dict[str, Any]] = []
        now_dt = datetime.fromtimestamp(
            self._wall_clock(),
            tz=ZoneInfo(self._config.session.timezone),
        )
        sleep_blocked = self._config.sleep.should_sleep_block(
            "group" if group_id is not None else "private",
            self._config.access.is_owner(user_id),
            now=now_dt,
        )

        vision_call_ids: list[int] = []
        msg_session_key = (
            f"group:{group_id}" if group_id is not None else f"private:{user_id}"
        )
        recent_works_loaded = False
        recent_works_cache: tuple[str, ...] = ()

        async def _get_recent_works() -> tuple[str, ...]:
            nonlocal recent_works_loaded, recent_works_cache
            if not recent_works_loaded:
                recent_works_loaded = True
                if group_id is not None and self._recent_works_provider is not None:
                    try:
                        works = await self._recent_works_provider(group_id)
                        recent_works_cache = tuple(
                            str(w).strip() for w in works if str(w).strip()
                        )
                    except Exception:
                        logger.debug(
                            "Failed to fetch recent_works for group %s.",
                            group_id,
                            exc_info=True,
                        )
            return recent_works_cache

        async def _call_vision(coro: Any) -> Any:
            with (
                model_call_scope(session_key=msg_session_key),
                capture_model_call_ids(vision_call_ids),
            ):
                return await coro

        async def _call_caption_fn(fn: Any, src: str) -> Any:
            works = await _get_recent_works()
            if works:
                try:
                    coro = fn(src, recent_works=works)
                except TypeError:
                    coro = fn(src)
                return await _call_vision(coro)
            return await _call_vision(fn(src))

        vision_allowed = bool(
            self._captioner is not None
            and not sleep_blocked
            and (
                group_id is None
                or not (self.is_group_muted(group_id) and not self.is_dry_run(group_id))
            )
        )
        defer_vision = bool(self._defer_vision and vision_allowed)
        deferred_slots: list[_DeferredVisionSlot] = []
        has_non_deferred_non_sticker = False

        segments = _dedup_markdown_fallback_segments(
            raw_segments,
            self_id=self_id,
            bot_name=self._config.napcat.bot_name,
        )
        for seg in segments:
            if not isinstance(seg, Mapping):
                continue
            seg_type = str(seg.get("type") or "")
            data = seg.get("data")
            if not isinstance(data, Mapping):
                data = {}

            if not saw_substantive_segment and seg_type != "reply":
                if seg_type == "text":
                    if str(data.get("text") or "").strip():
                        saw_substantive_segment = True
                elif seg_type == "markdown":
                    md = str(data.get("content") or data.get("markdown") or "")
                    md_cleaned, _, _ = _format_qq_markdown(
                        md,
                        self_id=self_id,
                        bot_name=self._config.napcat.bot_name,
                    )
                    if md_cleaned:
                        saw_substantive_segment = True
                elif seg_type == "at":
                    qq_val = str(data.get("qq") or "").strip()
                    if qq_val:
                        saw_substantive_segment = True
                        if qq_val.lower() != "all" and qq_val != self_id:
                            starts_with_at_other = True
                elif seg_type in {
                    "image",
                    "json",
                    "forward",
                    "face",
                    "mface",
                    "record",
                    "video",
                    "file",
                }:
                    saw_substantive_segment = True

            if seg_type == "reply":
                has_non_sticker_content = True
                if reply_to_message_id is None:
                    raw_reply_id = data.get("id")
                    if raw_reply_id is not None and not isinstance(raw_reply_id, bool):
                        cleaned_reply_id = str(raw_reply_id).strip()
                        if cleaned_reply_id:
                            reply_to_message_id = cleaned_reply_id
                if resolve_reply:
                    reply_text, replied_to_bot = await self._resolve_reply_segment(
                        data,
                        self_id,
                        routing,
                        group_id=group_id,
                        user_id=user_id,
                    )
                    if replied_to_bot:
                        is_mentioned_bot = True
                    tokens.append((False, reply_text))
                else:
                    tokens.append((False, "[回复]"))
            elif seg_type == "at":
                has_non_sticker_content = True
                qq = str(data.get("qq") or "").strip()
                if qq.lower() == "all":
                    tokens.append((False, "@全体成员"))
                elif qq == self_id:
                    is_mentioned_bot = True
                    self_label = str(self._config.napcat.bot_name or "").strip()
                    if not self_label:
                        resolved_self = await self._resolve_member_name(
                            group_id,
                            self_id,
                            routing,
                        )
                        if resolved_self and resolved_self != self_id:
                            self_label = resolved_self
                    tokens.append((False, f"@{self_label or '自己'}"))
                elif qq:
                    member_name = await self._resolve_member_name(
                        group_id,
                        qq,
                        routing,
                    )
                    if member_name and member_name != qq:
                        tokens.append((False, f"@{member_name}({qq})"))
                    else:
                        tokens.append((False, f"@{qq}({qq})"))
            elif seg_type == "image":
                raw_sub_type = data.get("sub_type", 0)
                try:
                    sub_type = (
                        int(raw_sub_type) if not isinstance(raw_sub_type, bool) else 0
                    )
                except (TypeError, ValueError):
                    sub_type = 0
                summary = str(data.get("summary") or "").strip()
                emoji_id = str(data.get("emoji_id") or "").strip()
                is_sticker = (
                    (sub_type in _STICKER_SUB_TYPES)
                    or bool(emoji_id)
                    or (summary == "[动画表情]")
                )
                source = str(data.get("url") or data.get("file") or "").strip()
                if is_sticker:
                    saw_sticker = True
                    caption: str | None = None
                    media_sha = ""
                    media_mime = ""
                    if source and vision_allowed:
                        if defer_vision:
                            cache_probe = getattr(
                                self._captioner, "try_cached_caption_with_media", None
                            )
                            cache_hit = False
                            if callable(cache_probe):
                                (
                                    cache_hit,
                                    caption,
                                    media_sha,
                                    media_mime,
                                ) = await cache_probe(source)
                            if not cache_hit:
                                deferred_slots.append(
                                    _DeferredVisionSlot(
                                        token_index=len(tokens),
                                        kind="sticker",
                                        source=source,
                                        summary=summary,
                                    )
                                )
                                tokens.append((False, VISION_PENDING_STICKER_TAG))
                                continue
                        else:
                            cap_with_media = getattr(
                                self._captioner, "caption_with_media", None
                            )
                            if callable(cap_with_media):
                                caption, media_sha, media_mime = await _call_caption_fn(
                                    cap_with_media, source
                                )
                            else:
                                caption = await _call_vision(
                                    self._captioner.caption(source)
                                )
                    label = caption or _extract_inner_summary(summary)
                    if label:
                        tokens.append((False, f"[表情包: {label}]"))
                    else:
                        tokens.append((False, "[表情包]"))
                    if media_sha:
                        media_items.append(
                            {
                                "kind": "sticker",
                                "sha256": media_sha,
                                "caption": label,
                                "category": "sticker",
                                "mime_type": media_mime,
                            }
                        )
                else:
                    typed_tag: str | None = None
                    media_sha = ""
                    media_mime = ""
                    media_category = "other"
                    media_caption = ""
                    if source and vision_allowed:
                        if defer_vision:
                            cache_probe = getattr(
                                self._captioner, "try_cached_analyze_with_media", None
                            )
                            cache_hit = False
                            typed_res: Any = None
                            if callable(cache_probe):
                                (
                                    cache_hit,
                                    typed_res,
                                    media_sha,
                                    media_mime,
                                ) = await cache_probe(source)
                                if cache_hit and typed_res is not None:
                                    typed_tag = typed_res.format_tag(
                                        nsfw_mode=self._config.vision.nsfw_mode
                                    )
                                    media_category = typed_res.category
                                    media_caption = (
                                        typed_res.summary or typed_res.ocr_text
                                    )
                            if not cache_hit:
                                has_non_sticker_content = True
                                deferred_slots.append(
                                    _DeferredVisionSlot(
                                        token_index=len(tokens),
                                        kind="image",
                                        source=source,
                                        summary=summary,
                                    )
                                )
                                tokens.append((False, VISION_PENDING_IMAGE_TAG))
                                continue
                        else:
                            analyze_with_media = getattr(
                                self._captioner,
                                "analyze_inbound_image_with_media",
                                None,
                            )
                            analyze_fn = getattr(
                                self._captioner, "analyze_inbound_image", None
                            )
                            if callable(analyze_with_media):
                                (
                                    typed_res,
                                    media_sha,
                                    media_mime,
                                ) = await _call_caption_fn(analyze_with_media, source)
                                if typed_res is not None:
                                    typed_tag = typed_res.format_tag(
                                        nsfw_mode=self._config.vision.nsfw_mode
                                    )
                                    media_category = typed_res.category
                                    media_caption = (
                                        typed_res.summary or typed_res.ocr_text
                                    )
                            elif callable(analyze_fn):
                                typed_res = await _call_caption_fn(analyze_fn, source)
                                if typed_res is not None:
                                    typed_tag = typed_res.format_tag(
                                        nsfw_mode=self._config.vision.nsfw_mode
                                    )
                                    media_category = typed_res.category
                                    media_caption = (
                                        typed_res.summary or typed_res.ocr_text
                                    )
                            else:
                                caption = await _call_vision(
                                    self._captioner.caption(source)
                                )
                                if caption:
                                    typed_tag = f"[图片: {caption}]"
                                    media_caption = caption
                    if media_category == "sticker":
                        saw_sticker = True
                    else:
                        has_non_sticker_content = True
                        has_non_deferred_non_sticker = True
                    tokens.append((False, typed_tag or "[图片]"))
                    if media_sha:
                        if media_category == "sticker":
                            media_kind = "sticker"
                        elif media_category == "meme":
                            media_kind = "meme"
                        elif media_category == "nsfw":
                            media_kind = "nsfw"
                        else:
                            media_kind = "image"
                        media_items.append(
                            {
                                "kind": media_kind,
                                "sha256": media_sha,
                                "caption": media_caption,
                                "category": media_category,
                                "mime_type": media_mime,
                            }
                        )
            elif seg_type == "json":
                has_non_sticker_content = True
                tokens.append((False, _format_json_card(data)))
            elif seg_type == "forward":
                has_non_sticker_content = True
                tokens.append(
                    (False, await self._resolve_forward_segment(data, routing))
                )
            elif seg_type == "text":
                text_chunk = str(data.get("text") or "")
                if text_chunk.strip():
                    has_non_sticker_content = True
                tokens.append((True, text_chunk))
            elif seg_type == "markdown":
                md_chunk = str(data.get("content") or data.get("markdown") or "")
                md_cleaned, _, _ = _format_qq_markdown(
                    md_chunk,
                    self_id=self_id,
                    bot_name=self._config.napcat.bot_name,
                )
                if md_cleaned:
                    has_non_sticker_content = True
                    tokens.append((False, f"[卡片消息]\n{md_cleaned}"))
            elif seg_type == "mface":
                saw_sticker = True
                source = str(data.get("url") or "").strip()
                summary = str(data.get("summary") or "").strip()
                caption = None
                media_sha = ""
                media_mime = ""
                if source and vision_allowed:
                    if defer_vision:
                        cache_probe = getattr(
                            self._captioner, "try_cached_caption_with_media", None
                        )
                        cache_hit = False
                        if callable(cache_probe):
                            (
                                cache_hit,
                                caption,
                                media_sha,
                                media_mime,
                            ) = await cache_probe(source)
                        if not cache_hit:
                            deferred_slots.append(
                                _DeferredVisionSlot(
                                    token_index=len(tokens),
                                    kind="mface",
                                    source=source,
                                    summary=summary,
                                )
                            )
                            tokens.append((False, VISION_PENDING_STICKER_TAG))
                            continue
                    else:
                        cap_with_media = getattr(
                            self._captioner, "caption_with_media", None
                        )
                        if callable(cap_with_media):
                            caption, media_sha, media_mime = await _call_caption_fn(
                                cap_with_media, source
                            )
                        else:
                            caption = await _call_vision(
                                self._captioner.caption(source)
                            )
                label = caption or _extract_inner_summary(summary)
                if label:
                    tokens.append((False, f"[表情包: {label}]"))
                else:
                    tokens.append((False, "[表情包]"))
                if media_sha:
                    media_items.append(
                        {
                            "kind": "sticker",
                            "sha256": media_sha,
                            "caption": label,
                            "category": "sticker",
                            "mime_type": media_mime,
                        }
                    )
            elif seg_type == "face":
                has_non_sticker_content = True
                tokens.append((False, "[表情]"))
            elif seg_type == "record":
                has_non_sticker_content = True
                tokens.append((False, "[语音]"))
            elif seg_type == "video":
                has_non_sticker_content = True
                tokens.append((False, "[视频]"))
            elif seg_type == "file":
                has_non_sticker_content = True
                name = str(
                    data.get("name") or data.get("file_name") or data.get("file") or ""
                ).strip()
                tokens.append((False, f"[文件: {name}]" if name else "[文件]"))

        content = _join_tokens(tokens)
        if not content.strip():
            return None

        is_pure_sticker = saw_sticker and not has_non_sticker_content

        if hasattr(self._message_store, "append_message_record"):
            saved_record = await self._message_store.append_message_record(
                group_id=group_id,
                user_id=user_id,
                sender_name=sender_name,
                role="user",
                content=content,
                created_at=timestamp,
                platform_message_id=message_id.strip() or None,
                reply_to_message_id=reply_to_message_id,
                media=media_items or None,
                sender_role=sender_role,
            )
            db_id = saved_record.id
            if saved_record.recalled:
                logger.info(
                    "Skipped deferred vision and inbound dispatch for "
                    "recalled-before-save message (group=%s, message_id=%s, db_id=%d).",
                    group_id,
                    message_id,
                    db_id,
                )
                return None
        else:
            db_id = await self._message_store.append_message(
                group_id=group_id,
                user_id=user_id,
                sender_name=sender_name,
                role="user",
                content=content,
                created_at=timestamp,
                platform_message_id=message_id.strip() or None,
                reply_to_message_id=reply_to_message_id,
                media=media_items or None,
                sender_role=sender_role,
            )
        inbound = InboundMessage(
            db_id=db_id,
            message_id=message_id,
            self_id=self_id,
            group_id=group_id,
            user_id=user_id,
            sender_name=sender_name,
            content=content,
            is_mentioned_bot=is_mentioned_bot,
            starts_with_at_other=starts_with_at_other,
            timestamp=timestamp,
            reply_to_message_id=reply_to_message_id,
            is_pure_sticker=is_pure_sticker,
            vision_call_ids=tuple(vision_call_ids),
            sender_role=sender_role,
        )

        if deferred_slots:
            has_other_non_sticker = has_non_deferred_non_sticker or any(
                (is_txt and bool(chunk.strip()))
                or (
                    not is_txt
                    and chunk
                    not in (VISION_PENDING_IMAGE_TAG, VISION_PENDING_STICKER_TAG)
                    and not chunk.startswith("[表情包")
                )
                for is_txt, chunk in tokens
            )
            self._spawn_deferred_vision_task(
                group_id=group_id,
                db_id=db_id,
                msg_session_key=msg_session_key,
                tokens=list(tokens),
                base_media_items=list(media_items),
                slots=list(deferred_slots),
                base_saw_sticker=saw_sticker,
                base_has_non_sticker=has_other_non_sticker,
            )

        if self._on_message is not None:
            try:
                await self._on_message(inbound)
            except Exception:
                logger.exception(
                    "Unhandled exception in inbound message callback (db_id=%d)",
                    db_id,
                )

        return inbound

    async def handle_poke_event(
        self,
        event: Mapping[str, Any],
    ) -> InboundPokeEvent | None:
        """Process a raw OneBot v11 ``notify`` event and dispatch poke callbacks."""
        if str(event.get("sub_type") or "").strip().lower() != "poke":
            return None

        raw_self_id = event.get("self_id")
        raw_user_id = event.get("user_id")
        raw_target_id = event.get("target_id")
        if raw_self_id is None or raw_user_id is None or raw_target_id is None:
            return None

        self_id = str(raw_self_id).strip()
        user_id = str(raw_user_id).strip()
        target_id = str(raw_target_id).strip()
        if not self_id or not user_id or not target_id:
            return None

        raw_group_id = event.get("group_id")
        if raw_group_id is None:
            group_id: str | None = None
        else:
            gid_str = str(raw_group_id).strip()
            group_id = None if gid_str in ("", "0") else gid_str

        if not self._config.access.is_allowed(
            group_id=group_id,
            user_id=user_id,
            self_id=self_id,
        ):
            return None

        self._notify_self_connected(self_id)

        raw_time = event.get("time")
        try:
            timestamp = int(raw_time) if raw_time is not None else int(time.time())
        except (TypeError, ValueError):
            timestamp = int(time.time())

        poke_event = InboundPokeEvent(
            self_id=self_id,
            group_id=group_id,
            user_id=user_id,
            target_id=target_id,
            timestamp=timestamp,
        )
        if self._on_poke is not None:
            try:
                await self._on_poke(poke_event)
            except Exception:
                logger.exception(
                    "Unhandled exception in inbound poke callback (user_id=%s)",
                    user_id,
                )
        return poke_event

    def _is_mute_db_read_only(self) -> bool:
        return bool(self._db is not None and getattr(self._db, "read_only", False))

    async def _ensure_mute_table(self) -> bool:
        if self._db is None or self._is_mute_db_read_only():
            return False
        if not self._mute_table_ready:
            await self._db.execute(
                "CREATE TABLE IF NOT EXISTS group_mutes ("
                "group_id TEXT NOT NULL, kind TEXT NOT NULL, muted_until REAL, "
                "duration_sec INTEGER NOT NULL DEFAULT 0, "
                "muted_at REAL NOT NULL DEFAULT 0, "
                "operator_id TEXT NOT NULL DEFAULT '', "
                "operator_name TEXT NOT NULL DEFAULT '', "
                "source TEXT NOT NULL DEFAULT 'event', "
                "PRIMARY KEY (group_id, kind))"
            )
            cols = await self._db.fetchall("PRAGMA table_info(group_mutes)")
            col_names = {str(r["name"]) for r in cols}
            if "source" not in col_names:
                await self._db.execute(
                    "ALTER TABLE group_mutes "
                    "ADD COLUMN source TEXT NOT NULL DEFAULT 'event'"
                )
            self._mute_table_ready = True
        return True

    async def init_mute_store(self) -> None:
        """Initialize ``group_mutes`` table and restore unexpired mute states."""
        if self._db is None:
            return
        read_only = self._is_mute_db_read_only()
        now = float(self._wall_clock())
        if read_only:
            try:
                cols = await self._db.fetchall("PRAGMA table_info(group_mutes)")
            except Exception:
                return
            col_names = {str(r["name"]) for r in cols}
            if not col_names:
                return
            has_source = "source" in col_names
        else:
            if not await self._ensure_mute_table():
                return
            await self._db.execute(
                "DELETE FROM group_mutes "
                "WHERE kind = 'self' AND muted_until IS NOT NULL AND muted_until <= ?",
                (now,),
            )
            has_source = True

        select_sql = (
            "SELECT group_id, kind, muted_until, duration_sec, muted_at, "
            "operator_id, operator_name, source FROM group_mutes"
            if has_source
            else "SELECT group_id, kind, muted_until, duration_sec, muted_at, "
            "operator_id, operator_name FROM group_mutes"
        )
        rows = await self._db.fetchall(select_sql)
        for row in rows:
            gid, kind = str(row["group_id"] or "").strip(), str(row["kind"] or "")
            if not gid or kind not in ("self", "whole"):
                continue
            raw_until = row["muted_until"]
            muted_until = float(raw_until) if raw_until is not None else None
            if kind == "self" and muted_until is not None and muted_until <= now:
                continue
            raw_source = str(row["source"] or "").strip() if has_source else "event"
            source = raw_source or "event"
            state = GroupMuteState(
                group_id=gid,
                kind="whole" if kind == "whole" else "self",
                muted_until=muted_until,
                operator_id=str(row["operator_id"] or ""),
                operator_name=str(row["operator_name"] or ""),
                duration_sec=int(row["duration_sec"] or 0),
                muted_at=float(row["muted_at"] or 0.0),
                source=source,
            )
            target = (
                self._whole_muted_groups
                if state.kind == "whole"
                else self._self_muted_groups
            )
            target[gid] = state

    async def _persist_group_mute(self, state: GroupMuteState) -> None:
        if self._db is None or self._is_mute_db_read_only():
            return
        try:
            if not await self._ensure_mute_table():
                return
            await self._db.execute(
                "INSERT OR REPLACE INTO group_mutes ("
                "group_id, kind, muted_until, duration_sec, muted_at, "
                "operator_id, operator_name, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    state.group_id,
                    state.kind,
                    state.muted_until,
                    int(state.duration_sec),
                    float(state.muted_at),
                    state.operator_id,
                    state.operator_name,
                    state.source or "event",
                ),
            )
        except Exception:
            logger.warning(
                "Failed to persist group mute (%s)", state.group_id, exc_info=True
            )

    async def _delete_group_mute(self, group_id: str, kind: str) -> None:
        if self._db is None or self._is_mute_db_read_only():
            return
        try:
            if await self._ensure_mute_table():
                await self._db.execute(
                    "DELETE FROM group_mutes WHERE group_id = ? AND kind = ?",
                    (group_id, kind),
                )
        except Exception:
            logger.warning("Failed to delete group mute (%s)", group_id, exc_info=True)

    def _schedule_delete_group_mute(self, group_id: str, kind: str) -> None:
        if self._db is None or self._is_mute_db_read_only():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._delete_group_mute(group_id, kind))
        self._bg_mute_tasks.add(task)
        task.add_done_callback(self._bg_mute_tasks.discard)

    def _clear_self_mute(
        self,
        gid: str,
        now: float,
        *,
        emit_anchor: bool = True,
    ) -> GroupMuteState | None:
        """Clear self-mute for ``gid`` and emit an unmute anchor iff one existed."""
        existing = self._self_muted_groups.pop(gid, None)
        if existing is not None and emit_anchor:
            ttl = self._config.napcat.unmute_anchor_ttl_sec
            if ttl > 0:
                self._unmute_anchors[gid] = UnmuteAnchor(
                    group_id=gid,
                    operator_name=existing.operator_name,
                    duration_sec=existing.duration_sec,
                    unmuted_at=now,
                    expires_at=now + ttl,
                )
        return existing

    async def force_clear_group_mute(self, group_id: str) -> bool:
        """Force-clear both self and whole mute states in memory & DB without anchor."""
        gid = str(group_id or "").strip()
        if not gid or gid == "0":
            return False
        had_self = self._self_muted_groups.pop(gid, None) is not None
        had_whole = self._whole_muted_groups.pop(gid, None) is not None
        await self._delete_group_mute(gid, "self")
        await self._delete_group_mute(gid, "whole")
        logger.warning(
            "Force-cleared group mute state (group=%s, had_self=%s, had_whole=%s)",
            gid,
            had_self,
            had_whole,
        )
        return had_self or had_whole

    async def handle_group_ban_event(
        self,
        event: Mapping[str, Any],
    ) -> GroupMuteState | None:
        """Process OneBot v11 ``group_ban`` notices for whole-ban and bot self-ban."""
        raw_group_id = event.get("group_id")
        if raw_group_id is None:
            return None
        group_id = str(raw_group_id).strip()
        if not group_id or group_id == "0":
            return None

        raw_self_id = event.get("self_id")
        self_id = (
            str(raw_self_id).strip()
            if raw_self_id is not None
            else (self._last_self_id or "")
        )
        raw_user_id = event.get("user_id")
        user_id = str(raw_user_id).strip() if raw_user_id is not None else ""
        raw_operator_id = event.get("operator_id")
        operator_id = (
            str(raw_operator_id).strip() if raw_operator_id is not None else ""
        )
        sub_type = str(event.get("sub_type") or "").strip().lower()

        raw_duration = event.get("duration", 0)
        try:
            duration = (
                max(0, int(raw_duration))
                if raw_duration is not None and not isinstance(raw_duration, bool)
                else 0
            )
        except (TypeError, ValueError):
            duration = 0

        allowed = self._config.access.is_group_allowed(group_id)
        is_self = bool(self_id and user_id == self_id)

        def _log_ban(decision: str) -> None:
            logger.info(
                "Inbound group_ban (group_id=%s, sub_type=%s, is_self=%s, "
                "duration=%d, allowed=%s, decision=%s)",
                group_id,
                sub_type or "unknown",
                is_self,
                duration,
                allowed,
                decision,
            )

        if not allowed:
            _log_ban("ignored_not_allowed")
            return None

        if self_id:
            self._notify_self_connected(self_id)

        now = self._wall_clock()

        if sub_type in {"ban", "whole_ban"}:
            if user_id == "0" or sub_type == "whole_ban":
                self._unmute_anchors.pop(group_id, None)
                state = GroupMuteState(
                    group_id=group_id,
                    kind="whole",
                    muted_until=None,
                    operator_id=operator_id,
                    operator_name="",
                    duration_sec=0,
                    muted_at=now,
                    source="event",
                )
                self._whole_muted_groups[group_id] = state
                await self._persist_group_mute(state)
                if self._whole_muted_groups.get(group_id) is not state:
                    await self._delete_group_mute(group_id, "whole")
                    _log_ban("discarded_stale_whole_ban")
                    return None
                if group_id not in self._self_roles and self_id:
                    _, routing = self._build_routing(self_id)
                    try:
                        member_info = await self._call_action(
                            "get_group_member_info",
                            group_id=_maybe_int(group_id),
                            user_id=_maybe_int(self_id),
                            no_cache=True,
                            **routing,
                        )
                        if isinstance(member_info, Mapping):
                            role = str(member_info.get("role") or "").strip().lower()
                            if role:
                                self._self_roles[group_id] = role
                    except Exception as exc:
                        logger.debug(
                            "Failed to query bot role on whole_ban (group=%s): %s",
                            group_id,
                            exc,
                        )
                _log_ban(
                    "whole_ban_exempt_admin"
                    if self._self_roles.get(group_id) in {"owner", "admin"}
                    else "recorded_whole_ban"
                )
                return state

            if is_self:
                if duration <= 0:
                    _log_ban("self_ban_duration_non_positive_sync")
                    return await self.sync_group_mute(
                        group_id,
                        self_id=self_id,
                        on_send_failure=False,
                    )
                muted_until = now + duration
                self._unmute_anchors.pop(group_id, None)
                state = GroupMuteState(
                    group_id=group_id,
                    kind="self",
                    muted_until=muted_until,
                    operator_id=operator_id,
                    operator_name="",
                    duration_sec=duration,
                    muted_at=now,
                    source="event",
                )
                # Write mute state synchronously before any await so a quick
                # lift_ban arriving while resolving operator_name cannot be
                # overwritten by a stale ban write.
                self._self_muted_groups[group_id] = state
                await self._persist_group_mute(state)
                if self._self_muted_groups.get(group_id) is not state:
                    await self._delete_group_mute(group_id, "self")
                    _log_ban("discarded_stale_self_ban")
                    return None
                if operator_id:
                    _, routing = self._build_routing(self_id)
                    resolved = await self._resolve_member_name(
                        group_id,
                        operator_id,
                        routing,
                    )
                    current = self._self_muted_groups.get(group_id)
                    if resolved and current is not None and current.muted_at == now:
                        updated = GroupMuteState(
                            group_id=current.group_id,
                            kind=current.kind,
                            muted_until=current.muted_until,
                            operator_id=current.operator_id,
                            operator_name=resolved,
                            duration_sec=current.duration_sec,
                            muted_at=current.muted_at,
                            source=current.source,
                        )
                        self._self_muted_groups[group_id] = updated
                        await self._persist_group_mute(updated)
                        if self._self_muted_groups.get(group_id) is not updated:
                            await self._delete_group_mute(group_id, "self")
                            _log_ban("discarded_stale_self_ban")
                            return None
                        state = updated
                current = self._self_muted_groups.get(group_id)
                if current is None or current.muted_at != now:
                    _log_ban("discarded_stale_self_ban")
                    return None
                _log_ban("recorded_self_ban")
                return state

            _log_ban("ignored_other_member")
            return None

        if sub_type in {"lift_ban", "whole_lift_ban"}:
            if user_id == "0" or sub_type == "whole_lift_ban":
                self._whole_muted_groups.pop(group_id, None)
                await self._delete_group_mute(group_id, "whole")
                _log_ban("cleared_whole_ban")
                return None

            if is_self:
                self._clear_self_mute(group_id, now, emit_anchor=True)
                await self._delete_group_mute(group_id, "self")
                _log_ban("cleared_self_ban")
                return None

            _log_ban("ignored_other_member")
            return None

        _log_ban("ignored_unknown_subtype")
        return None

    async def handle_group_recall_event(
        self,
        event: Mapping[str, Any],
    ) -> GroupRecallEvent | None:
        """Process OneBot v11 ``group_recall`` notice events (supports negative IDs)."""
        post_type = str(event.get("post_type") or "").strip().lower()
        if post_type and post_type != "notice":
            return None
        notice_type = str(event.get("notice_type") or "").strip().lower()
        if notice_type and notice_type != "group_recall":
            return None

        raw_group_id = event.get("group_id")
        if raw_group_id is None or isinstance(raw_group_id, bool):
            return None
        group_id = str(raw_group_id).strip()
        if not group_id or group_id == "0":
            return None
        if not self._config.access.is_group_allowed(group_id):
            return None

        raw_msg_id = event.get("message_id")
        if raw_msg_id is None or isinstance(raw_msg_id, bool):
            return None
        message_id = str(raw_msg_id).strip()
        if not message_id:
            return None

        raw_self_id = event.get("self_id")
        self_id = (
            str(raw_self_id).strip()
            if raw_self_id is not None and not isinstance(raw_self_id, bool)
            else (self._last_self_id or "")
        )
        if self_id:
            self._notify_self_connected(self_id)

        raw_user_id = event.get("user_id")
        user_id = (
            str(raw_user_id).strip()
            if raw_user_id is not None and not isinstance(raw_user_id, bool)
            else ""
        )
        raw_operator_id = event.get("operator_id")
        operator_id = (
            str(raw_operator_id).strip()
            if raw_operator_id is not None and not isinstance(raw_operator_id, bool)
            else ""
        )
        raw_time = event.get("time")
        try:
            timestamp = (
                int(raw_time)
                if raw_time is not None and not isinstance(raw_time, bool)
                else int(self._wall_clock())
            )
        except (TypeError, ValueError):
            timestamp = int(self._wall_clock())

        recall_event = GroupRecallEvent(
            self_id=self_id,
            group_id=group_id,
            user_id=user_id,
            operator_id=operator_id,
            message_id=message_id,
            timestamp=timestamp,
        )
        if self._on_group_recall is not None:
            try:
                await self._on_group_recall(recall_event)
            except Exception:
                logger.exception(
                    "Unhandled exception in on_group_recall callback "
                    "(group=%s, message_id=%s)",
                    group_id,
                    message_id,
                )
        return recall_event

    def _expire_self_mute(self, gid: str) -> GroupMuteState | None:
        state = self._self_muted_groups.get(gid)
        if state is None:
            return None
        now = self._wall_clock()
        if state.muted_until is not None and now >= state.muted_until:
            self._clear_self_mute(gid, now, emit_anchor=True)
            self._schedule_delete_group_mute(gid, "self")
            return None
        return state

    def _active_mute_state(self, gid: str) -> GroupMuteState | None:
        self_state = self._expire_self_mute(gid)
        if self_state is not None:
            return self_state
        whole_state = self._whole_muted_groups.get(gid)
        if whole_state is not None:
            if self._self_roles.get(gid) in {"owner", "admin"}:
                return None
            return whole_state
        return None

    def _ensure_group_not_muted(self, group_id: str | None) -> None:
        if group_id is None:
            return
        gid = str(group_id).strip()
        if not gid:
            return
        active = self._active_mute_state(gid)
        if active is not None:
            raise GroupMutedError(gid, active.muted_until)

    def is_group_muted(self, group_id: str | None) -> bool:
        """Return whether ``group_id`` is currently muted (auto-expiring stale bans)."""
        if group_id is None:
            return False
        gid = str(group_id).strip()
        if not gid:
            return False
        return self._active_mute_state(gid) is not None

    def consume_unmute_anchor(self, group_id: str | None) -> UnmuteAnchor | None:
        """Pop and return an unexpired one-shot self-unmute anchor for ``group_id``."""
        if group_id is None:
            return None
        gid = str(group_id).strip()
        if not gid:
            return None
        if self.is_group_muted(gid):
            return None
        anchor = self._unmute_anchors.pop(gid, None)
        if anchor is None:
            return None
        if self._wall_clock() > anchor.expires_at:
            return None
        return anchor

    def get_muted_groups(self) -> dict[str, GroupMuteState]:
        """Return a snapshot of all currently active (non-expired) muted groups."""
        gids = set(self._whole_muted_groups.keys()) | set(
            self._self_muted_groups.keys()
        )
        active_map: dict[str, GroupMuteState] = {}
        for gid in gids:
            active = self._active_mute_state(gid)
            if active is not None:
                active_map[gid] = active
        return active_map

    def get_muted_groups_summary(
        self,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return read-only JSON-serializable summary of active muted groups."""
        ts = float(now) if now is not None else float(self._wall_clock())
        muted = self.get_muted_groups()
        summary: list[dict[str, Any]] = []
        for gid in sorted(muted):
            state = muted[gid]
            if (
                state.kind == "self"
                and state.muted_until is not None
                and ts >= state.muted_until
            ):
                whole = self._whole_muted_groups.get(gid)
                if whole is None or self._self_roles.get(gid) in {"owner", "admin"}:
                    continue
                state = whole
            if state.kind == "self" and state.muted_until is not None:
                remaining_sec: int | None = max(0, int(state.muted_until - ts))
            else:
                remaining_sec = None
            summary.append(
                {
                    "group_id": state.group_id,
                    "group_name": self._group_name_cache.get(gid, ""),
                    "kind": state.kind,
                    "remaining_sec": remaining_sec,
                    "duration_sec": state.duration_sec,
                    "muted_at": state.muted_at,
                    "muted_until": state.muted_until,
                    "operator_id": state.operator_id,
                    "operator_name": state.operator_name,
                    "source": state.source,
                }
            )
        return summary

    async def sync_group_mute(
        self,
        group_id: str,
        self_id: str | None = None,
        *,
        on_send_failure: bool = False,
    ) -> GroupMuteState | None:
        """Bidirectionally probe NapCat APIs to synchronize self & whole mute state.

        Queries both ``get_group_member_info`` (for ``role`` and
        ``shut_up_timestamp``) and ``get_group_info`` (for ``group_all_shut`` /
        ``whole_ban`` / ``shutup_time_whole``) without short-circuiting.
        Uses object-identity snapshots so concurrent inbound ``group_ban`` /
        ``lift_ban`` events are never clobbered by stale API responses.
        """
        gid = str(group_id or "").strip()
        if not gid or gid == "0":
            return None
        resolved_self_id, routing = self._build_routing(self_id)
        prev_self = self._self_muted_groups.get(gid)
        prev_whole = self._whole_muted_groups.get(gid)

        # 1. Probe bot's own member info (role + shut_up_timestamp)
        if resolved_self_id:
            try:
                member_info = await self._call_action(
                    "get_group_member_info",
                    group_id=_maybe_int(gid),
                    user_id=_maybe_int(resolved_self_id),
                    no_cache=True,
                    **routing,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to query get_group_member_info for mute sync "
                    "(group=%s): %s",
                    gid,
                    exc,
                )
                member_info = None
            if isinstance(member_info, Mapping):
                raw_role = str(member_info.get("role") or "").strip().lower()
                if raw_role:
                    self._self_roles[gid] = raw_role
                if (
                    "shut_up_timestamp" in member_info
                    and member_info.get("shut_up_timestamp") is not None
                ):
                    raw_ts = member_info.get("shut_up_timestamp")
                    shut_up_ts: float | None = None
                    if not isinstance(raw_ts, bool):
                        try:
                            shut_up_ts = float(raw_ts)
                        except (TypeError, ValueError):
                            shut_up_ts = None
                    if (
                        shut_up_ts is not None
                        and self._self_muted_groups.get(gid) is prev_self
                    ):
                        now = self._wall_clock()
                        if shut_up_ts > now:
                            state = GroupMuteState(
                                group_id=gid,
                                kind="self",
                                muted_until=shut_up_ts,
                                duration_sec=max(0, int(shut_up_ts - now)),
                                muted_at=now,
                                source="api_sync",
                            )
                            self._unmute_anchors.pop(gid, None)
                            self._self_muted_groups[gid] = state
                            await self._persist_group_mute(state)
                            if self._self_muted_groups.get(gid) is None:
                                await self._delete_group_mute(gid, "self")
                        else:
                            cleared = self._clear_self_mute(gid, now, emit_anchor=True)
                            if cleared is not None:
                                await self._delete_group_mute(gid, "self")

        # 2. Probe group info for whole-group mute (always run, no short-circuit)
        try:
            group_info = await self._call_action(
                "get_group_info",
                group_id=_maybe_int(gid),
                no_cache=True,
                **routing,
            )
        except Exception as exc:
            logger.warning(
                "Failed to query get_group_info for mute sync (group=%s): %s",
                gid,
                exc,
            )
            group_info = None
        if isinstance(group_info, Mapping):
            has_whole_field = any(
                k in group_info and group_info.get(k) is not None
                for k in ("group_all_shut", "whole_ban", "shutup_time_whole")
            )
            if self._whole_muted_groups.get(gid) is prev_whole:
                now = self._wall_clock()
                if _is_group_info_whole_banned(group_info):
                    whole_state = GroupMuteState(
                        group_id=gid,
                        kind="whole",
                        muted_until=None,
                        muted_at=now,
                        source="api_sync",
                    )
                    self._unmute_anchors.pop(gid, None)
                    self._whole_muted_groups[gid] = whole_state
                    await self._persist_group_mute(whole_state)
                    if self._whole_muted_groups.get(gid) is None:
                        await self._delete_group_mute(gid, "whole")
                elif has_whole_field and prev_whole is not None:
                    self._whole_muted_groups.pop(gid, None)
                    await self._delete_group_mute(gid, "whole")

        active = self._active_mute_state(gid)
        if active is not None:
            return active

        if on_send_failure:
            now = self._wall_clock()
            cooldown = self._config.napcat.mute_fallback_cooldown_sec
            fallback = GroupMuteState(
                group_id=gid,
                kind="self",
                muted_until=now + cooldown,
                duration_sec=cooldown,
                muted_at=now,
                source="fallback",
            )
            self._unmute_anchors.pop(gid, None)
            self._self_muted_groups[gid] = fallback
            await self._persist_group_mute(fallback)
            if self._self_muted_groups.get(gid) is None:
                await self._delete_group_mute(gid, "self")
            return fallback

        return None

    async def _sync_group_mute_from_api(
        self,
        group_id: str,
        self_id: str | None,
    ) -> GroupMuteState:
        """Backward-compatible send-failure sync wrapper."""
        state = await self.sync_group_mute(
            group_id,
            self_id=self_id,
            on_send_failure=True,
        )
        assert state is not None
        return state

    def _build_routing(self, self_id: str | None) -> tuple[str | None, dict[str, Any]]:
        resolved = self_id or self._last_self_id
        routing: dict[str, Any] = {"self_id": _maybe_int(resolved)} if resolved else {}
        return resolved, routing

    @staticmethod
    def build_sticker_segment(
        file_uri: str,
        *,
        summary: str = "[动画表情]",
    ) -> dict[str, Any]:
        """Build an OneBot v11 sticker image segment (``sub_type=1``)."""
        return {
            "type": "image",
            "data": {
                "file": file_uri,
                "sub_type": 1,
                "summary": summary,
            },
        }

    def is_dry_run(
        self,
        group_id: str | None = None,
        *,
        user_id: str | None = None,
        session_key: str | None = None,
    ) -> bool:
        """Return whether outbound QQ actions are suppressed for a session."""
        return self._config.napcat.is_dry_run(
            group_id,
            user_id=user_id,
            session_key=session_key,
        )

    async def send_sticker(
        self,
        file_uri: str,
        *,
        group_id: str | None,
        user_id: str,
        summary: str = "[动画表情]",
        self_id: str | None = None,
    ) -> str | None:
        """Send a single sticker segment and return its platform message ID."""
        if self.is_dry_run(group_id, user_id=None if group_id is not None else user_id):
            logger.info(
                "[DRY-RUN] Suppressed send_sticker (group=%s, user=%s, summary=%s)",
                group_id,
                user_id,
                summary,
            )
            return None
        self._ensure_group_not_muted(group_id)
        _, routing = self._build_routing(self_id)
        return await self._send_segments(
            group_id=group_id,
            user_id=user_id,
            segments=[self.build_sticker_segment(file_uri, summary=summary)],
            routing=routing,
        )

    async def send_poke(
        self,
        *,
        user_id: str,
        group_id: str | None = None,
        self_id: str | None = None,
    ) -> bool:
        """Send a OneBot v11 poke (group or friend)."""
        if self.is_dry_run(group_id, user_id=None if group_id is not None else user_id):
            logger.info(
                "[DRY-RUN] Suppressed send_poke (group=%s, user=%s)",
                group_id,
                user_id,
            )
            return True
        if group_id is not None and self.is_group_muted(group_id):
            logger.debug(
                "Suppressed send_poke in muted group (group=%s, user=%s)",
                group_id,
                user_id,
            )
            return False
        _, routing = self._build_routing(self_id)
        params: dict[str, Any] = {"user_id": _maybe_int(user_id), **routing}
        if group_id is not None:
            params["group_id"] = _maybe_int(group_id)
        try:
            await self._call_action("send_poke", **params)
            return True
        except Exception as exc:
            logger.warning("Failed to send poke to user %s: %s", user_id, exc)
            return False

    async def set_self_longnick(
        self,
        signature: str,
        *,
        self_id: str | None = None,
    ) -> bool:
        """Update the bot account's QQ signature via ``set_self_longnick``."""
        cleaned_sig = signature.strip()
        if self._config.napcat.dry_run:
            logger.info(
                "[DRY-RUN] Suppressed set_self_longnick (chars=%d): %s",
                len(cleaned_sig),
                cleaned_sig[:80],
            )
            return True
        _, routing = self._build_routing(self_id)
        try:
            await self._call_action(
                "set_self_longnick",
                longNick=cleaned_sig,
                **routing,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to set self longnick: %s", exc)
            return False

    async def fetch_custom_face_detail(
        self,
        count: int = 64,
        *,
        self_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch custom stickers via ``fetch_custom_face_detail`` with fallback."""
        _, routing = self._build_routing(self_id)
        try:
            resp = await self._call_action(
                "fetch_custom_face_detail",
                count=int(count),
                **routing,
            )
            return _normalize_custom_face_items(resp)
        except Exception as exc:
            logger.warning(
                "fetch_custom_face_detail failed (%s); falling back.",
                exc,
            )
        try:
            resp = await self._call_action(
                "fetch_custom_face",
                count=int(count),
                **routing,
            )
            return _normalize_custom_face_items(resp)
        except Exception as exc:
            logger.warning("fetch_custom_face fallback failed: %s", exc)
            return []

    async def _send_segments(
        self,
        *,
        group_id: str | None,
        user_id: str,
        segments: list[dict[str, Any]],
        routing: dict[str, Any],
    ) -> str | None:
        if group_id is not None:
            try:
                resp = await self._call_action(
                    "send_group_msg",
                    group_id=_maybe_int(group_id),
                    message=segments,
                    **routing,
                )
            except Exception as exc:
                if _is_mute_action_error(exc):
                    raw_self = routing.get("self_id")
                    resolved_self_id = (
                        str(raw_self).strip()
                        if raw_self is not None
                        else self._last_self_id
                    )
                    state = await self._sync_group_mute_from_api(
                        group_id,
                        resolved_self_id,
                    )
                    raise GroupMutedError(group_id, state.muted_until) from exc
                raise
        else:
            resp = await self._call_action(
                "send_private_msg",
                user_id=_maybe_int(user_id),
                message=segments,
                **routing,
            )
        return _extract_platform_message_id(resp)

    @staticmethod
    def _build_text_segments(
        text: str,
        *,
        reply_to_msg_id: str | None,
    ) -> list[dict[str, Any]]:
        segments: list[dict[str, Any]] = []
        if reply_to_msg_id:
            segments.append({"type": "reply", "data": {"id": str(reply_to_msg_id)}})
        segments.append({"type": "text", "data": {"text": text}})
        return segments

    def _split_reply_text(self, text: str) -> list[str]:
        return split_reply_text(text, self._config.napcat.segmented_reply)

    async def send_reply(
        self,
        text: str,
        *,
        group_id: str | None,
        user_id: str,
        reply_to_msg_id: str | None = None,
        self_id: str | None = None,
        segmented: bool | None = None,
        stickers: Sequence[OutboundSticker] = (),
        persist: bool = True,
        platform_ids_out: list[str] | None = None,
        return_result: bool = False,
    ) -> int | None | SendResult:
        """Send an outbound reply via NapCat and optionally persist one assistant row.

        Args:
            text: Full reply text to send.
            group_id: Target group QQ ID, or ``None`` for private chat.
            user_id: Target peer QQ ID (always required; persisted as
                ``messages.user_id`` for private chats).
            reply_to_msg_id: Optional OneBot message ID to quote on the first
                normal message segment.
            self_id: Optional bot QQ ID for multi-account routing and group
                persistence.
            segmented: Optional override for
                ``config.napcat.segmented_reply.enable``.
            stickers: Optional sequence of :class:`OutboundSticker` attachments
                sent after text bubbles (or standalone when text is empty).
            persist: When ``True`` (default), persists one merged assistant row
                to :class:`MessageStore`. Set ``False`` when an outer layer
                (such as :class:`spectra.owner_channel.OwnerChannel`) handles
                persistence centrally.
            platform_ids_out: Optional list populated with sent OneBot platform
                message IDs.

        Returns:
            Inserted ``messages.id`` for the persisted assistant row, or
            ``None`` if both cleaned text and ``stickers`` are empty or
            ``persist`` is ``False``.
        """
        sticker_list = list(stickers)
        cleaned = sanitize_outbound_reply_text(text, has_stickers=bool(sticker_list))
        if not cleaned and not sticker_list:
            return SendResult() if return_result else None

        resolved_self_id, routing = self._build_routing(self_id)
        napcat_cfg = self._config.napcat
        collected_ids: list[str] = []

        async def _persist_outbound(
            persisted_text: str,
            persisted_stickers: Sequence[OutboundSticker],
        ) -> int | None:
            if not persist or (not persisted_text and not persisted_stickers):
                return None
            persisted_content = persisted_text
            persisted_user_id = (
                (resolved_self_id or "bot") if group_id is not None else str(user_id)
            )
            outbound_media: list[dict[str, Any]] = []
            for s in persisted_stickers:
                media_entry: dict[str, Any] = {
                    "kind": "sticker",
                    "caption": (s.description or s.summary or "").strip(),
                    "category": "sticker",
                }
                if s.sticker_id is not None:
                    media_entry["sticker_id"] = int(s.sticker_id)
                outbound_media.append(media_entry)
            return await self._message_store.append_message(
                group_id=group_id,
                user_id=persisted_user_id,
                sender_name=napcat_cfg.bot_name,
                role="assistant",
                content=persisted_content,
                created_at=int(self._wall_clock()),
                platform_message_id=collected_ids[0] if collected_ids else None,
                extra_platform_ids=collected_ids,
                media=outbound_media or None,
                is_dry_run=self.is_dry_run(
                    group_id, user_id=None if group_id is not None else user_id
                ),
            )

        if self.is_dry_run(group_id, user_id=None if group_id is not None else user_id):
            preview = cleaned.replace("\n", "\\n")
            if len(preview) > 80:
                preview = f"{preview[:80]}..."
            logger.info(
                "[DRY-RUN] Suppressed send_reply "
                "(group=%s, user=%s, chars=%d, stickers=%d): %s",
                group_id,
                user_id,
                len(cleaned),
                len(sticker_list),
                preview,
            )
            persisted_id = await _persist_outbound(cleaned, sticker_list)
            if return_result:
                return SendResult(
                    message_db_id=persisted_id,
                    sent_text=bool(cleaned),
                    sent_sticker_ids=tuple(
                        int(s.sticker_id)
                        for s in sticker_list
                        if s.sticker_id is not None
                    ),
                    failed_sticker_ids=(),
                    sent_sticker_indices=tuple(range(len(sticker_list))),
                    failed_sticker_indices=(),
                    dry_run=True,
                    platform_message_ids=tuple(collected_ids),
                )
            return persisted_id

        self._ensure_group_not_muted(group_id)
        seg_cfg = napcat_cfg.segmented_reply
        use_segmented = seg_cfg.enable if segmented is None else segmented
        sent_any = False
        sent_text = False
        sent_pieces: list[str] = []
        sent_stickers: list[OutboundSticker] = []
        failed_sticker_ids: list[int] = []
        sent_sticker_indices: list[int] = []
        failed_sticker_indices: list[int] = []

        try:
            if cleaned:
                if len(cleaned) > napcat_cfg.forward_threshold:
                    uin = (
                        resolved_self_id
                        if resolved_self_id and resolved_self_id.isdigit()
                        else "10000"
                    )
                    nodes = [
                        {
                            "type": "node",
                            "data": {
                                "name": napcat_cfg.bot_name,
                                "uin": uin,
                                "content": [
                                    {"type": "text", "data": {"text": cleaned}}
                                ],
                            },
                        }
                    ]
                    try:
                        if group_id is not None:
                            resp = await self._call_action(
                                "send_group_forward_msg",
                                group_id=_maybe_int(group_id),
                                messages=nodes,
                                **routing,
                            )
                        else:
                            resp = await self._call_action(
                                "send_private_forward_msg",
                                user_id=_maybe_int(user_id),
                                messages=nodes,
                                **routing,
                            )
                        sent_id = _extract_platform_message_id(resp)
                        if sent_id is not None:
                            collected_ids.append(sent_id)
                    except Exception as exc:
                        if group_id is not None and _is_mute_action_error(exc):
                            state = await self._sync_group_mute_from_api(
                                group_id,
                                resolved_self_id,
                            )
                            raise GroupMutedError(
                                group_id,
                                state.muted_until,
                            ) from exc
                        logger.warning(
                            "Forward message failed (%s); "
                            "falling back to single message.",
                            exc,
                        )
                        fallback_id = await self._send_segments(
                            group_id=group_id,
                            user_id=user_id,
                            segments=self._build_text_segments(
                                cleaned,
                                reply_to_msg_id=reply_to_msg_id,
                            ),
                            routing=routing,
                        )
                        if fallback_id is not None:
                            collected_ids.append(fallback_id)
                    sent_pieces.append(cleaned)
                elif (
                    should_segment_reply_text(cleaned, seg_cfg)
                    if segmented is None
                    else (
                        bool(use_segmented)
                        and len(cleaned) <= seg_cfg.words_count_threshold
                        and "```" not in cleaned
                    )
                ):
                    pieces = self._split_reply_text(cleaned)
                    for idx, piece in enumerate(pieces):
                        if idx > 0:
                            delay = _calc_segment_interval(piece, seg_cfg)
                            await self._sleep(delay)
                            self._ensure_group_not_muted(group_id)
                        sent_id = await self._send_segments(
                            group_id=group_id,
                            user_id=user_id,
                            segments=self._build_text_segments(
                                piece,
                                reply_to_msg_id=reply_to_msg_id if idx == 0 else None,
                            ),
                            routing=routing,
                        )
                        if sent_id is not None:
                            collected_ids.append(sent_id)
                        sent_pieces.append(piece)
                else:
                    sent_id = await self._send_segments(
                        group_id=group_id,
                        user_id=user_id,
                        segments=self._build_text_segments(
                            cleaned,
                            reply_to_msg_id=reply_to_msg_id,
                        ),
                        routing=routing,
                    )
                    if sent_id is not None:
                        collected_ids.append(sent_id)
                    sent_pieces.append(cleaned)
                sent_text = True
                sent_any = True

            for s_idx, sticker in enumerate(sticker_list):
                if use_segmented and sent_any:
                    delay = _calc_segment_interval(
                        sticker.description or sticker.summary,
                        seg_cfg,
                    )
                    await self._sleep(delay)
                self._ensure_group_not_muted(group_id)
                started_at = time.monotonic()
                approx_bytes = _estimate_sticker_uri_bytes(sticker.file_uri)
                try:
                    sent_id = await self._send_segments(
                        group_id=group_id,
                        user_id=user_id,
                        segments=[
                            self.build_sticker_segment(
                                sticker.file_uri,
                                summary=sticker.summary,
                            )
                        ],
                        routing=routing,
                    )
                except asyncio.CancelledError:
                    raise
                except GroupMutedError:
                    raise
                except Exception as exc:
                    if group_id is not None and _is_mute_action_error(exc):
                        state = await self._sync_group_mute_from_api(
                            group_id,
                            resolved_self_id,
                        )
                        raise GroupMutedError(
                            group_id,
                            state.muted_until,
                        ) from exc
                    elapsed_ms = (time.monotonic() - started_at) * 1000.0
                    logger.warning(
                        "Failed to send sticker "
                        "(group=%s, user=%s, sticker_id=%s, bytes=%d, "
                        "latency_ms=%.1f, error_type=%s): %s",
                        group_id,
                        user_id,
                        sticker.sticker_id,
                        approx_bytes,
                        elapsed_ms,
                        type(exc).__name__,
                        exc,
                    )
                    if sticker.sticker_id is not None:
                        failed_sticker_ids.append(int(sticker.sticker_id))
                    failed_sticker_indices.append(s_idx)
                    continue
                elapsed_ms = (time.monotonic() - started_at) * 1000.0
                logger.debug(
                    "Sent sticker (group=%s, user=%s, sticker_id=%s, "
                    "bytes=%d, latency_ms=%.1f).",
                    group_id,
                    user_id,
                    sticker.sticker_id,
                    approx_bytes,
                    elapsed_ms,
                )
                if sent_id is not None:
                    collected_ids.append(sent_id)
                sent_stickers.append(sticker)
                sent_sticker_indices.append(s_idx)
                sent_any = True
        except Exception as exc:
            if sent_pieces or sent_stickers:
                if platform_ids_out is not None and collected_ids:
                    platform_ids_out.extend(collected_ids)
                partial_persisted_id: int | None = None
                try:
                    partial_persisted_id = await _persist_outbound(
                        "\n".join(sent_pieces),
                        sent_stickers,
                    )
                except Exception:
                    logger.warning(
                        "Failed to persist partially sent outbound reply "
                        "(group=%s, user=%s).",
                        group_id,
                        user_id,
                        exc_info=True,
                    )
                with contextlib.suppress(Exception):
                    exc.partial_sent = True  # type: ignore[attr-defined]
                    exc.partial_result = SendResult(  # type: ignore[attr-defined]
                        message_db_id=partial_persisted_id,
                        sent_text=bool(sent_pieces),
                        sent_sticker_ids=tuple(
                            int(s.sticker_id)
                            for s in sent_stickers
                            if s.sticker_id is not None
                        ),
                        failed_sticker_ids=tuple(failed_sticker_ids),
                        sent_sticker_indices=tuple(sent_sticker_indices),
                        failed_sticker_indices=tuple(failed_sticker_indices),
                        dry_run=False,
                        platform_message_ids=tuple(collected_ids),
                    )
            raise

        if platform_ids_out is not None and collected_ids:
            platform_ids_out.extend(collected_ids)
        persisted_text = cleaned if sent_text else ""
        persisted_id = await _persist_outbound(persisted_text, sent_stickers)
        if return_result:
            return SendResult(
                message_db_id=persisted_id,
                sent_text=sent_text,
                sent_sticker_ids=tuple(
                    int(s.sticker_id) for s in sent_stickers if s.sticker_id is not None
                ),
                failed_sticker_ids=tuple(failed_sticker_ids),
                sent_sticker_indices=tuple(sent_sticker_indices),
                failed_sticker_indices=tuple(failed_sticker_indices),
                dry_run=False,
                platform_message_ids=tuple(collected_ids),
            )
        return persisted_id

    async def handle_heartbeat_event(self, event: Mapping[str, Any]) -> None:
        """Process OneBot v11 ``meta_event.heartbeat`` payloads."""
        self._last_heartbeat_at = self._wall_clock()
        raw_self_id = event.get("self_id")
        if raw_self_id is not None:
            sid = str(raw_self_id).strip()
            if sid:
                self._notify_self_connected(sid)

        status = event.get("status")
        if isinstance(status, Mapping):
            raw_online = status.get("online")
            if isinstance(raw_online, bool):
                self._qq_online = raw_online
            else:
                raw_good = status.get("good")
                if isinstance(raw_good, bool):
                    self._qq_online = raw_good

        if self._qq_online is not False:
            self._quick_login_attempted_in_outage = False
            self._last_error = ""

    async def handle_lifecycle_event(self, event: Mapping[str, Any]) -> None:
        """Process OneBot v11 ``meta_event.lifecycle`` payloads."""
        sub_type = str(event.get("sub_type") or "").strip()
        if sub_type:
            self._last_lifecycle_event = sub_type
        self._last_connected_at = self._wall_clock()
        raw_self_id = event.get("self_id")
        if raw_self_id is not None:
            sid = str(raw_self_id).strip()
            if sid:
                self._notify_self_connected(sid)
        if sub_type in ("connect", "enable", ""):
            self._quick_login_attempted_in_outage = False
            self._last_error = ""
            self._mute_sync_due = True

    def mark_mute_sync_due(self) -> None:
        """Schedule a full allowed-group mute probe on the next watchdog tick."""
        self._mute_sync_due = True

    async def _sync_groups_bounded(self, group_ids: Sequence[str]) -> None:
        if not group_ids:
            return
        sem = asyncio.Semaphore(4)

        async def _probe_one(gid: str) -> None:
            async with sem:
                try:
                    await asyncio.wait_for(
                        self.sync_group_mute(
                            gid,
                            self_id=self._last_self_id,
                            on_send_failure=False,
                        ),
                        timeout=5.0,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Bounded mute sync failed (group=%s): %s",
                        gid,
                        exc,
                    )

        await asyncio.gather(*(_probe_one(gid) for gid in group_ids))

    async def run_mute_sync_tick(self) -> None:
        """Run proactive connect/hot-reload mute sync and periodic self-heal."""
        if (
            not self._has_ws_clients()
            or self._qq_online is False
            or not self._last_self_id
        ):
            return

        if self._mute_sync_due:
            try:
                groups = await asyncio.wait_for(self.list_groups(), timeout=5.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Proactive mute sync list_groups failed: %s", exc)
                groups = []
            if groups:
                self._mute_sync_due = False
                target_gids = [
                    gid
                    for item in groups
                    if (gid := str(item.get("group_id") or "").strip())
                    and gid != "0"
                    and self._config.access.is_group_allowed(gid)
                    and self._config.access.is_session_allowed(f"group:{gid}")
                ]
                await self._sync_groups_bounded(target_gids)
                self._last_mute_recheck_ts = float(self._wall_clock())
                return

        muted_gids = sorted(
            set(self._self_muted_groups.keys()) | set(self._whole_muted_groups.keys())
        )
        if not muted_gids:
            return
        now = float(self._wall_clock())
        if (now - self._last_mute_recheck_ts) < MUTE_RECHECK_INTERVAL_SEC:
            return
        self._last_mute_recheck_ts = now
        await self._sync_groups_bounded(muted_gids)

    def _has_ws_clients(self) -> bool:
        api_clients = getattr(self._bot, "_wsr_api_clients", None)
        event_clients = getattr(self._bot, "_wsr_event_clients", None)
        return bool(api_clients) or bool(event_clients)

    def get_connection_status(self) -> dict[str, Any]:
        """Return a snapshot of reverse WS connection and heartbeat health."""
        now = self._wall_clock()
        heartbeat_age_sec: float | None = None
        if self._last_heartbeat_at is not None:
            heartbeat_age_sec = round(max(0.0, now - self._last_heartbeat_at), 1)
        return {
            "ws_connected": self._has_ws_clients(),
            "qq_online": self._qq_online,
            "self_id": self._last_self_id,
            "last_heartbeat_at": self._last_heartbeat_at,
            "heartbeat_age_sec": heartbeat_age_sec,
            "last_lifecycle_event": self._last_lifecycle_event,
            "reconnect_attempts": self._reconnect_attempts,
            "last_reconnect_at": self._last_reconnect_at,
            "last_error": self._last_error,
            "auto_reconnect_enabled": bool(self._config.napcat.auto_reconnect),
        }

    def reset_outage_reconnect_flag(self) -> None:
        """Reset the one-shot quick-login outage guard (e.g. for manual reconnect)."""
        self._quick_login_attempted_in_outage = False

    async def kick_stale_connections(self) -> int:
        """Close active reverse WS clients to force NapCat to reconnect."""
        return await self._close_reverse_ws_connections(reason="Stale connection reset")

    def start_watchdog(
        self,
        napcat_webui: NapCatWebUIClient | None = None,
    ) -> None:
        """Start the background heartbeat and auto-reconnect watchdog task."""
        if napcat_webui is not None:
            self._watchdog_webui = napcat_webui
        if self._watchdog_task is not None and not self._watchdog_task.done():
            return
        self._watchdog_stop_event = asyncio.Event()
        self._watchdog_task = asyncio.create_task(
            self._watchdog_loop(),
            name="spectra-napcat-watchdog",
        )

    async def stop_watchdog(self) -> None:
        """Stop the background heartbeat watchdog task if running."""
        if self._watchdog_stop_event is not None:
            self._watchdog_stop_event.set()
        task = self._watchdog_task
        self._watchdog_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _watchdog_loop(self) -> None:
        stop_event = self._watchdog_stop_event
        assert stop_event is not None
        while not stop_event.is_set():
            interval = max(5.0, float(self._config.napcat.health_check_interval_sec))
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
                break
            except TimeoutError:
                pass
            try:
                await self.run_health_check_once(self._watchdog_webui)
                await self.run_mute_sync_tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error in NapCat health watchdog tick.")

    async def run_health_check_once(
        self,
        napcat_webui: NapCatWebUIClient | None = None,
    ) -> str:
        """Execute one heartbeat/connection health check and optional auto-reconnect."""
        now = self._wall_clock()
        napcat_cfg = self._config.napcat
        timeout_sec = float(napcat_cfg.heartbeat_timeout_sec)
        auto_reconnect = bool(napcat_cfg.auto_reconnect)
        ws_connected = self._has_ws_clients()

        if ws_connected:
            stale = (
                self._last_heartbeat_at is not None
                and (now - self._last_heartbeat_at) > timeout_sec
            ) or (
                self._last_heartbeat_at is None
                and self._last_connected_at is not None
                and (now - self._last_connected_at) > timeout_sec
            )
            if stale:
                _, routing = self._build_routing(self._last_self_id)
                probe_online: bool | None = None
                probe_exc: Exception | None = None
                try:
                    resp = await asyncio.wait_for(
                        self._call_action("get_status", **routing),
                        timeout=5.0,
                    )
                    if isinstance(resp, Mapping):
                        raw_online = resp.get("online")
                        if isinstance(raw_online, bool):
                            probe_online = raw_online
                        elif isinstance(resp.get("good"), bool):
                            probe_online = bool(resp["good"])
                except Exception as exc:
                    probe_exc = exc

                if probe_online is True:
                    self._last_heartbeat_at = self._wall_clock()
                    self._qq_online = True
                    self._last_error = ""
                    self._quick_login_attempted_in_outage = False
                    return "probe_ok"

                if probe_online is False:
                    self._qq_online = False
                    self._last_error = "心跳超时且 NapCat 上报 QQ 离线"
                else:
                    self._last_error = (
                        f"心跳超时且探活失败：{probe_exc}"
                        if probe_exc is not None
                        else "心跳超时且探活返回无效状态"
                    )
                    if auto_reconnect:
                        await self.kick_stale_connections()
                        self._reconnect_attempts += 1
                        self._last_reconnect_at = self._wall_clock()
                        return "kicked_stale_ws"
                    return "heartbeat_timeout"

        if not self._has_ws_clients() or self._qq_online is False:
            if not auto_reconnect:
                return "offline_no_auto_reconnect"
            webui = napcat_webui if napcat_webui is not None else self._watchdog_webui
            if webui is None or not webui.is_configured():
                return "offline_no_webui"
            if self._quick_login_attempted_in_outage:
                return "quick_login_already_attempted"

            try:
                status = await webui.check_login_status()
            except Exception as exc:
                self._last_error = f"查询 NapCat 登录状态失败：{exc}"
                return "webui_unreachable"

            if status.get("isLogin") and not status.get("isOffline"):
                return "napcat_already_online"

            login_error = str(status.get("loginError") or "").strip()
            phase = str(status.get("loginPhase") or "").strip().lower()
            if login_error:
                self._last_error = login_error
                self._quick_login_attempted_in_outage = True
                return "aborted_login_error"
            if phase in {"qrcode_scanned", "reconnecting", "initializing"}:
                if phase == "qrcode_scanned":
                    self._quick_login_attempted_in_outage = True
                return "aborted_transitional_phase"

            target_uin = napcat_cfg.auto_quick_login_account.strip()
            if not target_uin:
                try:
                    target_uin = (await webui.get_auto_login_qq()).strip()
                except Exception:
                    target_uin = ""
            if not target_uin and self._last_self_id:
                target_uin = self._last_self_id.strip()

            self._quick_login_attempted_in_outage = True
            if not target_uin:
                return "no_quick_login_account"

            try:
                await webui.set_quick_login(target_uin)
                self._reconnect_attempts += 1
                self._last_reconnect_at = self._wall_clock()
                self._last_error = ""
                return "quick_login_triggered"
            except Exception as exc:
                self._last_error = f"自动快速登录失败：{exc}"
                return "quick_login_failed"

        return "healthy"

    async def run(self) -> None:
        """Start the reverse WebSocket server until :meth:`shutdown` is called."""
        try:
            await self._bot.run_task(
                host=self._config.napcat.host,
                port=self._config.napcat.port,
                shutdown_trigger=self._shutdown_event.wait,
            )
        finally:
            self._shutdown_event.clear()

    def _spawn_deferred_vision_task(
        self,
        *,
        group_id: str | None = None,
        db_id: int,
        msg_session_key: str,
        tokens: list[tuple[bool, str]],
        base_media_items: list[dict[str, Any]],
        slots: list[_DeferredVisionSlot],
        base_saw_sticker: bool,
        base_has_non_sticker: bool,
    ) -> asyncio.Task[None]:
        task = asyncio.create_task(
            self._run_deferred_vision(
                group_id=group_id,
                db_id=db_id,
                msg_session_key=msg_session_key,
                tokens=tokens,
                base_media_items=base_media_items,
                slots=slots,
                base_saw_sticker=base_saw_sticker,
                base_has_non_sticker=base_has_non_sticker,
            ),
            name=f"vision-bg:{msg_session_key}:{db_id}",
        )
        session_map = self._inflight_vision_tasks.setdefault(msg_session_key, {})
        session_map[db_id] = task
        return task

    async def _run_deferred_vision(
        self,
        *,
        group_id: str | None = None,
        db_id: int,
        msg_session_key: str,
        tokens: list[tuple[bool, str]],
        base_media_items: list[dict[str, Any]],
        slots: list[_DeferredVisionSlot],
        base_saw_sticker: bool,
        base_has_non_sticker: bool,
    ) -> None:
        vision_call_ids: list[int] = []
        updated_tokens = list(tokens)
        media_items = list(base_media_items)
        saw_sticker = base_saw_sticker
        has_non_sticker = base_has_non_sticker
        backfilled = False

        async def _backfill_fallback() -> None:
            nonlocal backfilled
            if backfilled:
                return
            for slot in slots:
                if 0 <= slot.token_index < len(updated_tokens):
                    cur_txt = updated_tokens[slot.token_index][1]
                    if cur_txt in (
                        VISION_PENDING_IMAGE_TAG,
                        VISION_PENDING_STICKER_TAG,
                    ):
                        if slot.kind in ("sticker", "mface"):
                            label = _extract_inner_summary(slot.summary)
                            tag = f"[表情包: {label}]" if label else "[表情包]"
                        else:
                            tag = "[图片]"
                        updated_tokens[slot.token_index] = (False, tag)
            try:
                await self._message_store.update_message_content(
                    db_id,
                    content=_join_tokens(updated_tokens),
                    media=media_items,
                )
                backfilled = True
            except Exception:
                logger.debug(
                    "Best-effort fallback backfill skipped (session=%s, db_id=%d).",
                    msg_session_key,
                    db_id,
                    exc_info=True,
                )

        try:
            recent_works: tuple[str, ...] = ()
            if self._recent_works_provider is not None and group_id is not None:
                try:
                    works = await self._recent_works_provider(group_id)
                    recent_works = tuple(
                        str(w).strip() for w in works if str(w).strip()
                    )
                except Exception:
                    logger.debug(
                        "Failed to fetch recent_works in bg vision (group=%s).",
                        group_id,
                        exc_info=True,
                    )

            async def _resolve_slot(
                slot: _DeferredVisionSlot,
            ) -> tuple[str, dict[str, Any] | None, bool, bool]:
                captioner = self._captioner
                if captioner is None:
                    fallback = (
                        "[表情包]" if slot.kind in ("sticker", "mface") else "[图片]"
                    )
                    return (
                        fallback,
                        None,
                        slot.kind in ("sticker", "mface"),
                        slot.kind == "image",
                    )

                async def _invoke(fn: Any) -> Any:
                    with (
                        model_call_scope(session_key=msg_session_key),
                        capture_model_call_ids(vision_call_ids),
                    ):
                        if recent_works:
                            try:
                                coro = fn(slot.source, recent_works=recent_works)
                            except TypeError:
                                coro = fn(slot.source)
                            return await coro
                        return await fn(slot.source)

                async with self._vision_semaphore:
                    try:
                        if slot.kind in ("sticker", "mface"):
                            caption: str | None = None
                            media_sha = ""
                            media_mime = ""
                            cap_with_media = getattr(
                                captioner, "caption_with_media", None
                            )
                            if callable(cap_with_media):
                                caption, media_sha, media_mime = await _invoke(
                                    cap_with_media
                                )
                            else:
                                caption = await _invoke(captioner.caption)
                            label = caption or _extract_inner_summary(slot.summary)
                            tag = f"[表情包: {label}]" if label else "[表情包]"
                            item = (
                                {
                                    "kind": "sticker",
                                    "sha256": media_sha,
                                    "caption": label,
                                    "category": "sticker",
                                    "mime_type": media_mime,
                                }
                                if media_sha
                                else None
                            )
                            return tag, item, True, False

                        typed_tag: str | None = None
                        media_sha = ""
                        media_mime = ""
                        media_category = "other"
                        media_caption = ""
                        analyze_with_media = getattr(
                            captioner, "analyze_inbound_image_with_media", None
                        )
                        analyze_fn = getattr(captioner, "analyze_inbound_image", None)
                        if callable(analyze_with_media):
                            typed_res, media_sha, media_mime = await _invoke(
                                analyze_with_media
                            )
                            if typed_res is not None:
                                typed_tag = typed_res.format_tag(
                                    nsfw_mode=self._config.vision.nsfw_mode
                                )
                                media_category = typed_res.category
                                media_caption = typed_res.summary or typed_res.ocr_text
                        elif callable(analyze_fn):
                            typed_res = await _invoke(analyze_fn)
                            if typed_res is not None:
                                typed_tag = typed_res.format_tag(
                                    nsfw_mode=self._config.vision.nsfw_mode
                                )
                                media_category = typed_res.category
                                media_caption = typed_res.summary or typed_res.ocr_text
                        else:
                            caption = await _invoke(captioner.caption)
                            if caption:
                                typed_tag = f"[图片: {caption}]"
                                media_caption = caption
                        item = None
                        if media_sha:
                            if media_category == "sticker":
                                media_kind = "sticker"
                            elif media_category == "meme":
                                media_kind = "meme"
                            elif media_category == "nsfw":
                                media_kind = "nsfw"
                            else:
                                media_kind = "image"
                            item = {
                                "kind": media_kind,
                                "sha256": media_sha,
                                "caption": media_caption,
                                "category": media_category,
                                "mime_type": media_mime,
                            }
                        is_stk = media_category == "sticker"
                        return typed_tag or "[图片]", item, is_stk, (not is_stk)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.warning(
                            "Deferred vision resolution failed (session=%s, db_id=%d).",
                            msg_session_key,
                            db_id,
                            exc_info=True,
                        )
                        if slot.kind in ("sticker", "mface"):
                            label = _extract_inner_summary(slot.summary)
                            tag = f"[表情包: {label}]" if label else "[表情包]"
                            return tag, None, True, False
                        return "[图片]", None, False, True

            results = await asyncio.gather(*(_resolve_slot(s) for s in slots))
            for slot, (tag, item, is_stk, is_non_stk) in zip(
                slots, results, strict=True
            ):
                if 0 <= slot.token_index < len(updated_tokens):
                    updated_tokens[slot.token_index] = (False, tag)
                if item is not None:
                    media_items.append(item)
                if is_stk:
                    saw_sticker = True
                if is_non_stk:
                    has_non_sticker = True

            final_content = _join_tokens(updated_tokens)
            await self._message_store.update_message_content(
                db_id,
                content=final_content,
                media=media_items,
            )
            backfilled = True
            if vision_call_ids:
                self._vision_call_ids_by_msg[db_id] = tuple(vision_call_ids)
                if len(self._vision_call_ids_by_msg) > 4096:
                    self._vision_call_ids_by_msg.pop(
                        next(iter(self._vision_call_ids_by_msg))
                    )
            self._pure_sticker_by_msg[db_id] = saw_sticker and not has_non_sticker
            if len(self._pure_sticker_by_msg) > 4096:
                self._pure_sticker_by_msg.pop(next(iter(self._pure_sticker_by_msg)))
        except asyncio.CancelledError:
            if not backfilled:
                await _backfill_fallback()
            raise
        except Exception:
            logger.exception(
                "Unhandled error in deferred vision backfill (session=%s, db_id=%d).",
                msg_session_key,
                db_id,
            )
            if not backfilled:
                await _backfill_fallback()
        finally:
            smap = self._inflight_vision_tasks.get(msg_session_key)
            if smap is not None:
                if smap.get(db_id) is asyncio.current_task():
                    smap.pop(db_id, None)
                if not smap:
                    self._inflight_vision_tasks.pop(msg_session_key, None)

    async def wait_session_vision(
        self,
        session_key: str,
        *,
        up_to_msg_id: int | None = None,
        timeout_sec: float = 8.0,
    ) -> bool:
        """Wait up to ``timeout_sec`` for in-flight vision tasks in ``session_key``."""
        smap = self._inflight_vision_tasks.get(str(session_key))
        if not smap:
            return True
        tasks = [
            task
            for mid, task in list(smap.items())
            if not task.done() and (up_to_msg_id is None or mid <= up_to_msg_id)
        ]
        if not tasks:
            return True
        timeout = max(0.0, float(timeout_sec))
        if timeout == 0.0:
            return all(t.done() for t in tasks)
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        return len(pending) == 0

    def pop_vision_call_ids(self, msg_id: int) -> tuple[int, ...]:
        """Pop and return background vision model-call IDs captured for ``msg_id``."""
        return self._vision_call_ids_by_msg.pop(int(msg_id), ())

    def pop_pure_sticker_override(self, msg_id: int) -> bool | None:
        """Pop and return updated ``is_pure_sticker`` classification for ``msg_id``."""
        return self._pure_sticker_by_msg.pop(int(msg_id), None)

    async def shutdown(self) -> None:
        """Signal server shutdown and close all active reverse WebSocket clients."""
        self._shutdown_event.set()
        await self.stop_watchdog()
        vision_tasks = [
            task
            for gmap in self._inflight_vision_tasks.values()
            for task in gmap.values()
        ]
        for task in vision_tasks:
            if not task.done():
                task.cancel()
        if vision_tasks:
            await asyncio.gather(*vision_tasks, return_exceptions=True)
        self._inflight_vision_tasks.clear()
        self._vision_call_ids_by_msg.clear()
        self._pure_sticker_by_msg.clear()
        if self._bg_mute_tasks:
            await asyncio.gather(*list(self._bg_mute_tasks), return_exceptions=True)
            self._bg_mute_tasks.clear()
        await self._close_reverse_ws_connections()

    async def _close_reverse_ws_connections(
        self,
        *,
        reason: str = "Adapter shutdown",
    ) -> int:
        api_clients = getattr(self._bot, "_wsr_api_clients", None)
        event_clients = getattr(self._bot, "_wsr_event_clients", None)

        ws_clients: set[Any] = set()
        if isinstance(api_clients, dict):
            ws_clients.update(api_clients.values())
        if isinstance(event_clients, set):
            ws_clients.update(event_clients)

        close_tasks: list[Awaitable[Any]] = []
        for ws in ws_clients:
            close_func = getattr(ws, "close", None)
            if not callable(close_func):
                continue
            try:
                result = close_func(code=1000, reason=reason)
            except TypeError:
                result = close_func()
            except Exception:
                continue
            if inspect.isawaitable(result):
                close_tasks.append(result)

        if close_tasks:
            await asyncio.gather(*close_tasks, return_exceptions=True)

        if isinstance(api_clients, dict):
            api_clients.clear()
        if isinstance(event_clients, set):
            event_clients.clear()
        return len(ws_clients)
