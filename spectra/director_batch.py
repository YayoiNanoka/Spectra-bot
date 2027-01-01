"""Pure 3-lane Director debounce scheduling and low-signal message classification.

Shared by :mod:`spectra.bot` (live per-group worker) and
:mod:`spectra.eval_replay` (both single-group and multi-group DES loops) so
live runtime and offline replay stay strictly bit-for-bit identical.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from spectra.messages import (
    _AT_MENTION_QQ_RE,
    _PURE_STICKER_TAG_RE,
    _is_sticker_media_item,
    _strip_leading_reply_prefix,
    is_pure_sticker_content,
)
from spectra.napcat import InboundMessage

if TYPE_CHECKING:
    from spectra.gate import EntryGate

DirectorLane = Literal["fast", "slow", "cold"]

_LANE_PRIORITY: dict[DirectorLane, int] = {
    "cold": 0,
    "slow": 1,
    "fast": 2,
}

# Non-sticker rich-content markers produced by NapCat / vision formatting.
# Any message containing one of these markers carries non-trivial visual,
# audio, or structured-card signal and must never be treated as low-signal.
_NON_STICKER_MEDIA_MARKER_RE = re.compile(
    r"\[(?:图片|梗图|擦边/色图|视频|语音|分享卡片|卡片消息|卡片图片|转发|合并转发|文件)"
)
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


def _compile_identity_pattern(term: str) -> re.Pattern[str]:
    """Compile an ASCII-word-boundary-safe, case-insensitive pattern for ``term``."""
    escaped = re.escape(term)
    prefix = (
        r"(?<![A-Za-z0-9_])"
        if (term[0].isascii() and (term[0].isalnum() or term[0] == "_"))
        else ""
    )
    suffix = (
        r"(?![A-Za-z0-9_])"
        if (term[-1].isascii() and (term[-1].isalnum() or term[-1] == "_"))
        else ""
    )
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


def higher_priority_lane(a: DirectorLane, b: DirectorLane) -> DirectorLane:
    """Return the higher-priority lane (``fast`` > ``slow`` > ``cold``)."""
    return a if _LANE_PRIORITY[a] >= _LANE_PRIORITY[b] else b


def resolve_lane_window(
    lane: DirectorLane,
    cfg_fast: tuple[float, float],
    cfg_slow: tuple[float, float],
    cfg_cold: tuple[float, float],
) -> tuple[float, float]:
    """Return validated ``(debounce_sec, max_wait_sec)`` for ``lane``."""
    raw_deb, raw_max = (
        cfg_fast if lane == "fast" else cfg_slow if lane == "slow" else cfg_cold
    )
    deb = max(0.0, float(raw_deb))
    max_w = max(0.0, float(raw_max))
    if deb > 0.0 and max_w > 0.0:
        max_w = max(deb, max_w)
    return deb, max_w


def message_mentions_bot_name(
    content: str,
    *,
    bot_name: str,
    bot_aliases: Sequence[str] = (),
    starts_with_at_other: bool = False,
) -> bool:
    """Return ``True`` if ``content`` hits ``bot_name`` or any alias.

    Strips leading ``[回复 ...]`` quote headers and non-bot ``@name(qq)`` tokens
    first, and applies ASCII word boundaries for Latin identifiers so words like
    ``both`` / ``robot`` / ``main`` do not false-match ``Bot`` / ``ai``.
    """
    if starts_with_at_other or not content:
        return False
    stripped = _strip_leading_reply_prefix(str(content))
    cleaned_text = _AT_MENTION_QQ_RE.sub(" ", stripped)
    if not cleaned_text.strip():
        return False
    seen_cf: set[str] = set()
    for raw in (bot_name, *bot_aliases):
        cleaned = str(raw or "").strip()
        if not cleaned:
            continue
        cf = cleaned.casefold()
        if cf in seen_cf:
            continue
        seen_cf.add(cf)
        if _compile_identity_pattern(cleaned).search(cleaned_text):
            return True
    return False


def classify_director_lane(
    msg: InboundMessage,
    *,
    gate: EntryGate | None,
    group_id: str,
    now: float,
    bot_name: str,
    bot_aliases: Sequence[str] = (),
    post_reply_fast_messages: int = 6,
    dry_run: bool = False,
) -> tuple[DirectorLane, float | None]:
    """Classify an arriving group message into ``(lane, cold_block_end)``."""
    if msg.is_mentioned_bot or message_mentions_bot_name(
        msg.content,
        bot_name=bot_name,
        bot_aliases=bot_aliases,
        starts_with_at_other=msg.starts_with_at_other,
    ):
        return "fast", None
    if gate is not None and gate.is_fast_continuation(
        group_id,
        msg.user_id,
        now=now,
        post_reply_fast_messages=post_reply_fast_messages,
    ):
        return "fast", None
    if gate is not None:
        block_end = gate.initiation_block_until(
            group_id,
            now=now,
            dry_run=dry_run,
        )
        if block_end is not None and block_end > now:
            return "cold", block_end
    return "slow", None


def advance_director_deadline(
    *,
    arr_ts: float,
    incoming_lane: DirectorLane,
    cold_block_end: float | None,
    pending_count_after_append: int,
    cur_lane: DirectorLane | None,
    cur_first_arrival: float | None,
    cur_deadline: float | None,
    cur_max_deadline: float | None,
    cfg_fast: tuple[float, float],
    cfg_slow: tuple[float, float],
    cfg_cold: tuple[float, float],
    max_batch_messages: int,
    debounce_enabled: bool,
) -> tuple[DirectorLane, float, float, float]:
    """Pure 3-lane deadline state transition.

    Returns ``(lane, first_arrival, deadline, max_deadline)``.
    Within a pending batch, lane can only escalate (``cold -> slow -> fast``)
    and never de-escalate.
    """
    if not debounce_enabled:
        lane = (
            incoming_lane
            if cur_lane is None
            else higher_priority_lane(cur_lane, incoming_lane)
        )
        first_arrival = arr_ts if cur_first_arrival is None else cur_first_arrival
        return lane, first_arrival, arr_ts, arr_ts

    is_first = (
        cur_first_arrival is None
        or cur_max_deadline is None
        or cur_deadline is None
        or cur_lane is None
    )

    if is_first:
        lane = incoming_lane
        first_arrival = arr_ts
        deb, max_w = resolve_lane_window(lane, cfg_fast, cfg_slow, cfg_cold)
        if deb <= 0.0 or max_w <= 0.0:
            max_deadline = arr_ts
            deadline = arr_ts
        else:
            max_deadline = first_arrival + max_w
            if (
                lane == "cold"
                and cold_block_end is not None
                and math.isfinite(cold_block_end)
            ):
                max_deadline = min(max_deadline, max(arr_ts, cold_block_end))
            deadline = min(max_deadline, arr_ts + deb)
    else:
        assert cur_lane is not None
        assert cur_first_arrival is not None
        assert cur_deadline is not None
        assert cur_max_deadline is not None
        first_arrival = cur_first_arrival
        lane = higher_priority_lane(cur_lane, incoming_lane)
        escalated = _LANE_PRIORITY[lane] > _LANE_PRIORITY[cur_lane]
        deb, max_w = resolve_lane_window(lane, cfg_fast, cfg_slow, cfg_cold)
        if deb <= 0.0 or max_w <= 0.0:
            max_deadline = min(cur_max_deadline, arr_ts) if escalated else arr_ts
            deadline = arr_ts
        elif escalated:
            max_deadline = min(cur_max_deadline, arr_ts + max_w)
            deadline = min(cur_deadline, max_deadline, arr_ts + deb)
        else:
            max_deadline = cur_max_deadline
            if (
                lane == "cold"
                and cold_block_end is not None
                and math.isfinite(cold_block_end)
            ):
                max_deadline = min(max_deadline, max(arr_ts, cold_block_end))
            deadline = min(max_deadline, arr_ts + deb)

    if max_batch_messages > 0 and pending_count_after_append >= max_batch_messages:
        deadline = arr_ts
        max_deadline = min(max_deadline, arr_ts)

    return lane, first_arrival, deadline, max_deadline


def _strip_low_signal_noise(text: str) -> str:
    """Strip sticker tags, whitespace, punctuation, symbols/emoji, and control chars."""
    cleaned = _PURE_STICKER_TAG_RE.sub("", text)
    kept: list[str] = []
    for ch in cleaned:
        if ch.isspace() or ch in ("\ufe0e", "\ufe0f", "\u200d"):
            continue
        cat = unicodedata.category(ch)
        if cat and cat[0] in ("P", "S", "C"):
            continue
        kept.append(ch)
    return "".join(kept)


def is_low_signal_message(
    content: str,
    *,
    media: Sequence[Any] = (),
    is_pure_sticker: bool = False,
    max_chars: int = 4,
) -> bool:
    """Return ``True`` if a message is a pure sticker, bare URL, or ultra-short noise.

    Non-sticker rich media (images, memes, videos, voice, share cards, forwards,
    files) and URLs accompanied by a title or caption are never classified as
    low-signal.
    """
    if is_pure_sticker or is_pure_sticker_content(content, media=media):
        return True
    if media and any(not _is_sticker_media_item(item) for item in media):
        return False
    text = str(content or "")
    if _NON_STICKER_MEDIA_MARKER_RE.search(text):
        return False
    if _URL_RE.search(text):
        without_urls = _URL_RE.sub("", text)
        return len(_strip_low_signal_noise(without_urls)) == 0
    stripped = _strip_low_signal_noise(text)
    return len(stripped) <= max(0, int(max_chars))
