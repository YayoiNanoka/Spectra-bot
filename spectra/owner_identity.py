"""Unified owner identity resolution, caching, and prompt anchor formatting.

Owner authentication and privilege checks ALWAYS rely solely on
``access.owner_qq`` (never on nicknames or aliases). This module resolves the
human-friendly display name and historical aliases of the configured owner so
diary generation, morning briefs, memory consolidation, profile synthesis, and
online chat snapshots consistently recognize the owner as the same person.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spectra.config import AccessConfig

logger = logging.getLogger(__name__)

_DEFAULT_OWNER_DISPLAY_NAME = "主人"
_MAX_OWNER_ALIASES = 8
_HISTORY_SCAN_LIMIT = 64
_DEFAULT_NICKNAME_TIMEOUT_SEC = 2.0
_DEFAULT_CACHE_TTL_SEC = 300.0


@dataclass(slots=True, frozen=True)
class OwnerIdentity:
    """Resolved owner identity metadata for prompt anchoring and disambiguation."""

    owner_qq: str = ""
    display_name: str = ""
    aliases: tuple[str, ...] = ()

    @property
    def is_configured(self) -> bool:
        """Return whether a non-empty ``owner_qq`` is configured."""
        return bool(self.owner_qq.strip())

    @property
    def effective_name(self) -> str:
        """Return ``display_name`` or fallback ``'主人'`` when configured."""
        return self.display_name.strip() or _DEFAULT_OWNER_DISPLAY_NAME

    def format_summary_line(self) -> str:
        """Format a compact one-line summary of the owner's name and aliases."""
        if not self.is_configured:
            return ""
        name = self.effective_name
        if self.aliases:
            return f"称呼：{name}；常用群名/别名：{'、'.join(self.aliases)}"
        return f"称呼：{name}"


def format_owner_identity_anchor(
    identity: OwnerIdentity,
    *,
    guidance: str = "",
) -> str:
    """Format a top-of-prompt ``【主人身份】`` anchor block.

    Returns an empty string when ``identity`` has no configured ``owner_qq``.
    """
    if not identity.is_configured:
        return ""
    lines = [
        "【主人身份】",
        f"- 我的主人：{identity.format_summary_line()}",
    ]
    extra = guidance.strip()
    if extra:
        for raw_line in extra.splitlines():
            line = raw_line.strip()
            if line:
                lines.append(line if line.startswith("-") else f"- {line}")
    return "\n".join(lines)


def _clean_auto_name(
    raw: Any,
    *,
    owner_qq: str,
    excluded_cf: set[str],
) -> str:
    """Validate an automatically discovered nickname/sender_name."""
    text = str(raw or "").strip()
    if not text:
        return ""
    if text == owner_qq or text.isdigit():
        return ""
    if text.casefold() in excluded_cf:
        return ""
    return text


async def _fetch_historical_owner_names(
    db: Any,
    owner_qq: str,
    *,
    excluded_cf: set[str],
) -> list[str]:
    """Query recent distinct non-empty ``messages.sender_name`` for ``owner_qq``."""
    if db is None or not owner_qq:
        return []
    handle = db if hasattr(db, "fetchall") else getattr(db, "_db", None)
    if handle is None or not hasattr(handle, "fetchall"):
        return []
    try:
        rows = await handle.fetchall(
            "SELECT TRIM(sender_name) AS sender_name FROM messages "
            "WHERE user_id = ? AND role = 'user' AND recalled = 0 "
            "AND sender_name IS NOT NULL AND TRIM(sender_name) != '' "
            "GROUP BY TRIM(sender_name) "
            "ORDER BY MAX(created_at) DESC, MAX(id) DESC LIMIT ?",
            (owner_qq, _HISTORY_SCAN_LIMIT),
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug(
            "Failed to query historical sender_name for owner_qq=%s",
            owner_qq,
            exc_info=True,
        )
        return []

    seen: set[str] = set()
    names: list[str] = []
    for row in rows or ():
        raw_val = row["sender_name"] if hasattr(row, "keys") else row[0]
        cleaned = _clean_auto_name(raw_val, owner_qq=owner_qq, excluded_cf=excluded_cf)
        if not cleaned:
            continue
        cf = cleaned.casefold()
        if cf in seen:
            continue
        seen.add(cf)
        names.append(cleaned)
    return names


async def _fetch_adapter_nickname(
    adapter: Any,
    owner_qq: str,
    *,
    excluded_cf: set[str],
    timeout_sec: float,
) -> str:
    """Fetch QQ nickname from ``adapter.get_user_nickname`` with safe timeout."""
    if adapter is None or not owner_qq:
        return ""
    getter = getattr(adapter, "get_user_nickname", None)
    if not callable(getter):
        return ""
    try:
        result = getter(owner_qq)
        if inspect.isawaitable(result):
            result = await asyncio.wait_for(
                result, timeout=max(0.05, float(timeout_sec))
            )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug(
            "Adapter get_user_nickname failed or timed out for owner_qq=%s",
            owner_qq,
            exc_info=True,
        )
        return ""
    return _clean_auto_name(result, owner_qq=owner_qq, excluded_cf=excluded_cf)


async def resolve_owner_identity(
    access_cfg: AccessConfig,
    *,
    adapter: Any = None,
    db: Any = None,
    excluded_names: Sequence[str] = (),
    nickname_timeout_sec: float = _DEFAULT_NICKNAME_TIMEOUT_SEC,
) -> OwnerIdentity:
    """Resolve owner display name and aliases with 4-tier priority.

    Priority for ``display_name``:
    1. Explicit ``access_cfg.owner_name`` (stripped, non-empty).
    2. Live/cached QQ nickname via ``adapter.get_user_nickname(owner_qq)``.
    3. Most recent valid ``messages.sender_name`` for ``owner_qq``.
    4. Fallback literal ``"主人"``.

    Aliases combine ``access_cfg.owner_aliases`` followed by recent historical
    ``messages.sender_name`` values, deduplicated preserving order, excluding
    ``display_name``, blanks, ``owner_qq``, and ``excluded_names``, capped at 8.
    """
    owner_qq = str(getattr(access_cfg, "owner_qq", "") or "").strip()
    if not owner_qq:
        return OwnerIdentity("", "", ())

    excluded_cf: set[str] = {owner_qq.casefold()}
    for raw in excluded_names:
        norm = str(raw or "").strip()
        if norm:
            excluded_cf.add(norm.casefold())

    explicit_name = str(getattr(access_cfg, "owner_name", "") or "").strip()
    historical_names = await _fetch_historical_owner_names(
        db, owner_qq, excluded_cf=excluded_cf
    )

    display_name = explicit_name
    if not display_name:
        display_name = await _fetch_adapter_nickname(
            adapter,
            owner_qq,
            excluded_cf=excluded_cf,
            timeout_sec=nickname_timeout_sec,
        )
    if not display_name and historical_names:
        display_name = historical_names[0]
    if not display_name:
        display_name = _DEFAULT_OWNER_DISPLAY_NAME

    seen_cf: set[str] = {display_name.casefold(), *excluded_cf}
    aliases: list[str] = []

    def _add_alias(raw_alias: Any) -> None:
        if len(aliases) >= _MAX_OWNER_ALIASES:
            return
        cleaned = str(raw_alias or "").strip()
        if not cleaned:
            return
        cf = cleaned.casefold()
        if cf in seen_cf:
            return
        seen_cf.add(cf)
        aliases.append(cleaned)

    for configured_alias in getattr(access_cfg, "owner_aliases", ()) or ():
        _add_alias(configured_alias)
    for hist_name in historical_names:
        _add_alias(hist_name)

    return OwnerIdentity(
        owner_qq=owner_qq,
        display_name=display_name,
        aliases=tuple(aliases),
    )


class OwnerIdentityCache:
    """Short-TTL in-memory cache for :func:`resolve_owner_identity`."""

    def __init__(
        self,
        *,
        ttl_sec: float = _DEFAULT_CACHE_TTL_SEC,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_sec = max(1.0, float(ttl_sec))
        self._clock_fn = clock_fn
        self._signature: tuple[str, str, tuple[str, ...], tuple[str, ...]] | None = None
        self._expires_at: float = 0.0
        self._value: OwnerIdentity | None = None

    def invalidate(self) -> None:
        """Clear any cached identity entry."""
        self._signature = None
        self._expires_at = 0.0
        self._value = None

    async def get(
        self,
        access_cfg: AccessConfig,
        *,
        adapter: Any = None,
        db: Any = None,
        excluded_names: Sequence[str] = (),
        nickname_timeout_sec: float = _DEFAULT_NICKNAME_TIMEOUT_SEC,
        force_refresh: bool = False,
    ) -> OwnerIdentity:
        """Return a cached or freshly resolved :class:`OwnerIdentity`."""
        owner_qq = str(getattr(access_cfg, "owner_qq", "") or "").strip()
        if not owner_qq:
            self.invalidate()
            return OwnerIdentity("", "", ())

        sig = (
            owner_qq,
            str(getattr(access_cfg, "owner_name", "") or "").strip(),
            tuple(
                str(a).strip()
                for a in (getattr(access_cfg, "owner_aliases", ()) or ())
                if str(a).strip()
            ),
            tuple(str(n).strip() for n in excluded_names if str(n).strip()),
        )
        now = self._clock_fn()
        if (
            not force_refresh
            and self._value is not None
            and self._signature == sig
            and now < self._expires_at
        ):
            return self._value

        resolved = await resolve_owner_identity(
            access_cfg,
            adapter=adapter,
            db=db,
            excluded_names=excluded_names,
            nickname_timeout_sec=nickname_timeout_sec,
        )
        self._signature = sig
        self._value = resolved
        self._expires_at = self._clock_fn() + self._ttl_sec
        return resolved
