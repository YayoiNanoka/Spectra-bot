"""Unified owner communication abstraction layer (OwnerChannel / OwnerTransport).

Provides a transport-agnostic channel for all bot <-> owner communications:
replies, diary morning briefs, proactive check-ins, alerts, reports, and
system messages. Supports multi-transport registration with primary/fallback
routing, dry-run compliance, unified message/session/trace persistence, and
agent-mediated notification with automatic fallback.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from spectra.config import AppConfig, call_adapter_is_dry_run
from spectra.messages import MessageStore
from spectra.napcat import (
    NapCatAdapter,
    OutboundSticker,
    SendResult,
    sanitize_outbound_reply_text,
)
from spectra.sessions import SessionStore
from spectra.trace import (
    TraceEntry,
    TraceLogger,
    TracePayloadStore,
    new_trace_id,
)

logger = logging.getLogger(__name__)

OwnerMessageKind = Literal[
    "reply",
    "diary_brief",
    "proactive_checkin",
    "alert",
    "report",
    "system",
]
OwnerPriority = Literal["low", "normal", "high"]


@dataclass(slots=True, frozen=True)
class OwnerOutboundMessage:
    """Normalized outbound message destined for the bot owner."""

    kind: OwnerMessageKind
    text: str
    stickers: tuple[OutboundSticker, ...] = ()
    priority: OwnerPriority = "normal"
    channel_hint: str | None = None
    persist_to_history: bool = True
    sync_session: bool = True
    record_trace: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.stickers, tuple):
            object.__setattr__(self, "stickers", tuple(self.stickers))


@dataclass(slots=True, frozen=True)
class OwnerDeliveryResult:
    """Outcome of a single outbound delivery attempt to the owner."""

    ok: bool
    transport: str
    platform_message_ids: tuple[str, ...] = ()
    message_db_id: int | None = None
    error: str | None = None
    dry_run: bool = False
    skipped: bool = False
    used_fallback: bool = False
    sent_text: bool = False
    sent_sticker_ids: tuple[int, ...] = ()
    failed_sticker_ids: tuple[int, ...] = ()
    sent_sticker_indices: tuple[int, ...] | None = None
    failed_sticker_indices: tuple[int, ...] = ()


@dataclass(slots=True, frozen=True)
class OwnerInboundEvent:
    """Normalized inbound message event arriving from any owner transport."""

    transport: str
    sender_id: str
    content: str
    timestamp: float
    reply_to: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class OwnerTransportStatus:
    """Read-only status snapshot of a registered :class:`OwnerTransport`."""

    name: str
    supports_inbound: bool
    available: bool
    is_primary: bool


@runtime_checkable
class OwnerTransport(Protocol):
    """Protocol implemented by concrete owner delivery transports."""

    name: str
    supports_inbound: bool

    def is_available(self) -> bool:
        """Return whether this transport is currently configured and usable."""
        ...

    async def send(self, msg: OwnerOutboundMessage) -> OwnerDeliveryResult:
        """Deliver ``msg`` over the underlying physical transport."""
        ...


OwnerAgentTurnHandler = Callable[
    [str, dict[str, Any] | str, OwnerMessageKind, dict[str, Any]],
    Awaitable[OwnerDeliveryResult],
]
OwnerInboundDispatcher = Callable[[OwnerInboundEvent], Awaitable[Any]]


def _format_facts_fallback(event_type: str, facts: dict[str, Any] | str) -> str:
    """Render ``facts`` into a concise fallback text when no agent turn ran."""
    if isinstance(facts, str):
        cleaned = facts.strip()
        return cleaned or f"[{event_type}]"
    if isinstance(facts, Mapping):
        for preferred_key in ("draft_brief", "summary", "message", "text", "content"):
            val = facts.get(preferred_key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        parts: list[str] = []
        for key, val in facts.items():
            if val is None or val == "":
                continue
            rendered = (
                val.strip()
                if isinstance(val, str)
                else json.dumps(val, ensure_ascii=False)
            )
            if rendered:
                parts.append(f"{key}: {rendered}")
        if parts:
            return "\n".join(parts)
    return f"[{event_type}]"


def _accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    """Return whether ``fn`` accepts keyword argument ``kwarg`` (or ``**kwargs``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


class QQOwnerTransport:
    """Primary owner transport delivering private QQ messages via NapCat."""

    name: str = "qq"
    supports_inbound: bool = True

    def __init__(
        self,
        adapter: NapCatAdapter | None,
        config: AppConfig,
    ) -> None:
        self._adapter = adapter
        self._config = config

    def _owner_qq(self) -> str:
        return self._config.access.owner_qq.strip()

    def is_available(self) -> bool:
        """Return ``True`` when both ``access.owner_qq`` and ``adapter`` are set."""
        return bool(self._owner_qq()) and self._adapter is not None

    def _is_dry_run(self) -> bool:
        owner_qq = self._owner_qq() or None
        return call_adapter_is_dry_run(
            self._adapter, self._config, None, user_id=owner_qq
        )

    async def send(self, msg: OwnerOutboundMessage) -> OwnerDeliveryResult:
        """Send ``msg`` to the owner's QQ private chat without double-persisting."""
        owner_qq = self._owner_qq()
        if not owner_qq or self._adapter is None:
            return OwnerDeliveryResult(
                ok=False,
                transport=self.name,
                error="qq owner transport is unavailable",
                skipped=True,
            )

        dry_run = self._is_dry_run()
        platform_ids: list[str] = []
        send_fn = self._adapter.send_reply

        kwargs: dict[str, Any] = {
            "group_id": None,
            "user_id": owner_qq,
        }
        if msg.stickers:
            kwargs["stickers"] = list(msg.stickers)
        reply_to = msg.metadata.get("reply_to_msg_id")
        if isinstance(reply_to, str) and reply_to.strip():
            kwargs["reply_to_msg_id"] = reply_to.strip()
        self_id = msg.metadata.get("self_id")
        if isinstance(self_id, str) and self_id.strip():
            kwargs["self_id"] = self_id.strip()
        if _accepts_kwarg(send_fn, "persist"):
            kwargs["persist"] = False
        if _accepts_kwarg(send_fn, "platform_ids_out"):
            kwargs["platform_ids_out"] = platform_ids
        use_send_result = _accepts_kwarg(send_fn, "return_result")
        if use_send_result:
            kwargs["return_result"] = True

        try:
            sent_res = await send_fn(msg.text, **kwargs)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return OwnerDeliveryResult(
                ok=False,
                transport=self.name,
                error=str(exc) or type(exc).__name__,
                dry_run=dry_run,
            )

        if isinstance(sent_res, SendResult):
            if not sent_res.delivered:
                return OwnerDeliveryResult(
                    ok=False,
                    transport=self.name,
                    platform_message_ids=sent_res.platform_message_ids
                    or tuple(platform_ids),
                    message_db_id=sent_res.message_db_id,
                    error="sticker delivery failed",
                    dry_run=sent_res.dry_run,
                    sent_text=False,
                    sent_sticker_ids=(),
                    failed_sticker_ids=sent_res.failed_sticker_ids,
                    sent_sticker_indices=(),
                    failed_sticker_indices=sent_res.failed_sticker_indices,
                )
            return OwnerDeliveryResult(
                ok=True,
                transport=self.name,
                platform_message_ids=sent_res.platform_message_ids
                or tuple(platform_ids),
                message_db_id=sent_res.message_db_id,
                dry_run=sent_res.dry_run,
                sent_text=sent_res.sent_text,
                sent_sticker_ids=sent_res.sent_sticker_ids,
                failed_sticker_ids=sent_res.failed_sticker_ids,
                sent_sticker_indices=sent_res.sent_sticker_indices,
                failed_sticker_indices=sent_res.failed_sticker_indices,
            )

        db_id = (
            sent_res
            if isinstance(sent_res, int) and not isinstance(sent_res, bool)
            else None
        )
        return OwnerDeliveryResult(
            ok=True,
            transport=self.name,
            platform_message_ids=tuple(platform_ids),
            message_db_id=db_id,
            dry_run=dry_run,
            sent_text=bool(
                sanitize_outbound_reply_text(msg.text, has_stickers=bool(msg.stickers))
            ),
            sent_sticker_ids=tuple(
                int(s.sticker_id) for s in msg.stickers if s.sticker_id is not None
            ),
            sent_sticker_indices=tuple(range(len(msg.stickers))),
        )


class OwnerChannel:
    """High-level orchestrator for all bot <-> owner communications."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        message_store: MessageStore | None = None,
        session_store: SessionStore | None = None,
        trace_logger: TraceLogger | None = None,
        trace_payload_store: TracePayloadStore | None = None,
        consolidator_enqueue: Callable[[Any], Any] | None = None,
        wall_clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self._config = config
        self._message_store = message_store
        self._session_store = session_store
        self._trace_logger = trace_logger
        self._trace_payload_store = trace_payload_store
        self._consolidator_enqueue = consolidator_enqueue
        self._wall_clock_fn = wall_clock_fn

        self._transports: dict[str, OwnerTransport] = {}
        self._primary_name: str | None = None
        self._agent_turn_handler: OwnerAgentTurnHandler | None = None
        self._inbound_dispatcher: OwnerInboundDispatcher | None = None

    def configure(
        self,
        *,
        config: AppConfig | None = None,
        message_store: MessageStore | None = None,
        session_store: SessionStore | None = None,
        trace_logger: TraceLogger | None = None,
        trace_payload_store: TracePayloadStore | None = None,
        consolidator_enqueue: Callable[[Any], Any] | None = None,
    ) -> None:
        """Bind or update runtime store/logger dependencies after construction."""
        if config is not None:
            self._config = config
        if message_store is not None:
            self._message_store = message_store
        if session_store is not None:
            self._session_store = session_store
        if trace_logger is not None:
            self._trace_logger = trace_logger
        if trace_payload_store is not None:
            self._trace_payload_store = trace_payload_store
        if consolidator_enqueue is not None:
            self._consolidator_enqueue = consolidator_enqueue

    def register_transport(
        self,
        transport: OwnerTransport,
        *,
        primary: bool = False,
    ) -> None:
        """Register an :class:`OwnerTransport` by name, optionally as primary."""
        name = str(transport.name).strip()
        if not name:
            raise ValueError("OwnerTransport.name must be a non-empty string.")
        self._transports[name] = transport
        if primary or self._primary_name is None:
            self._primary_name = name

    def unregister_transport(self, name: str) -> bool:
        """Remove a registered transport by ``name`` and promote a fallback primary."""
        if name not in self._transports:
            return False
        del self._transports[name]
        if self._primary_name == name:
            self._primary_name = next(iter(self._transports), None)
        return True

    def list_transports(self) -> list[OwnerTransportStatus]:
        """Return status snapshots for all registered transports."""
        return [
            OwnerTransportStatus(
                name=t.name,
                supports_inbound=bool(t.supports_inbound),
                available=bool(t.is_available()),
                is_primary=(t.name == self._primary_name),
            )
            for t in self._transports.values()
        ]

    def get_primary_transport(self) -> OwnerTransport | None:
        """Return the current primary transport, or ``None`` if none registered."""
        if self._primary_name is None:
            return None
        return self._transports.get(self._primary_name)

    def set_agent_turn_handler(
        self,
        handler: OwnerAgentTurnHandler | None,
    ) -> None:
        """Mount the async handler used by :meth:`notify` for agent-mediated turns."""
        self._agent_turn_handler = handler

    def set_inbound_dispatcher(
        self,
        dispatcher: OwnerInboundDispatcher | None,
    ) -> None:
        """Mount the async handler used by :meth:`dispatch_inbound`."""
        self._inbound_dispatcher = dispatcher

    def _owner_qq(self) -> str:
        if self._config is None:
            return ""
        return self._config.access.owner_qq.strip()

    def _is_dry_run(self) -> bool:
        if self._config is None:
            return False
        owner_qq = self._owner_qq() or None
        return self._config.napcat.is_dry_run(None, user_id=owner_qq)

    def _select_transport(
        self,
        channel_hint: str | None = None,
    ) -> OwnerTransport | None:
        if channel_hint:
            hinted = self._transports.get(channel_hint)
            if hinted is not None and hinted.is_available():
                return hinted
        primary = self.get_primary_transport()
        if primary is not None and primary.is_available():
            return primary
        for transport in self._transports.values():
            if transport is primary:
                continue
            if transport.is_available():
                return transport
        return None

    async def _write_trace(
        self,
        *,
        msg: OwnerOutboundMessage,
        result: OwnerDeliveryResult,
        cleaned_text: str,
        now_ts: int,
    ) -> None:
        if self._trace_logger is None and self._trace_payload_store is None:
            return
        owner_qq = self._owner_qq()
        session_key = f"private:{owner_qq}" if owner_qq else "owner"
        capture = bool(
            self._config is not None
            and self._config.trace.capture_payloads
            and self._trace_payload_store is not None
        )
        entry = TraceEntry(
            timestamp=datetime.fromtimestamp(now_ts, tz=UTC).isoformat(
                timespec="milliseconds"
            ),
            session_key=session_key,
            group_id=None,
            user_id=owner_qq or "owner",
            batch_size=0,
            batch_db_ids=[],
            batch_mentioned=False,
            should_reply=True,
            shadow=False,
            reason=msg.kind,
            effort="default",
            decision_latency_ms=0.0,
            reply_chars=len(cleaned_text),
            reply_sent=result.ok,
            total_latency_ms=0.0,
            error=result.error,
            dry_run=result.dry_run,
            trace_id=new_trace_id(),
            reply_db_id=result.message_db_id,
            has_payload=capture,
            source="owner_channel",
        )
        if self._trace_logger is not None:
            await self._trace_logger.write(entry)
        if capture and self._trace_payload_store is not None:
            payload = {
                "gate": {
                    "source": "owner_channel",
                    "reason": msg.kind,
                    "transport": result.transport,
                    "priority": msg.priority,
                    "metadata": msg.metadata,
                },
                "delivery": {
                    "dry_run": result.dry_run,
                    "reply_db_id": result.message_db_id,
                    "transport": result.transport,
                    "platform_message_ids": list(result.platform_message_ids),
                    "skipped": result.skipped,
                    "used_fallback": result.used_fallback,
                    "error": result.error,
                },
            }
            try:
                max_entries = (
                    self._config.trace.payload_max_entries
                    if self._config is not None
                    else 500
                )
                await self._trace_payload_store.save_payload(
                    entry,
                    payload,
                    max_entries=max_entries,
                    created_at=now_ts,
                )
            except Exception:
                logger.warning(
                    "Failed to save owner_channel trace payload.",
                    exc_info=True,
                )

    async def send_direct(
        self,
        msg: OwnerOutboundMessage,
    ) -> OwnerDeliveryResult:
        """Send an outbound message directly through the best available transport."""
        sticker_list: Sequence[OutboundSticker] = msg.stickers
        cleaned = sanitize_outbound_reply_text(
            msg.text,
            has_stickers=bool(sticker_list),
        )
        if not cleaned and not sticker_list:
            return OwnerDeliveryResult(
                ok=False,
                transport="",
                error="empty owner outbound message",
                skipped=True,
            )

        now_ts = int(self._wall_clock_fn())
        transport = self._select_transport(msg.channel_hint)
        if transport is None:
            skipped_res = OwnerDeliveryResult(
                ok=False,
                transport="",
                error="no available owner transport",
                skipped=True,
            )
            if msg.record_trace:
                await self._write_trace(
                    msg=msg,
                    result=skipped_res,
                    cleaned_text=cleaned,
                    now_ts=now_ts,
                )
            return skipped_res

        dry_run = self._is_dry_run()
        if dry_run:
            preview = cleaned.replace("\n", "\\n")
            if len(preview) > 80:
                preview = f"{preview[:80]}..."
            logger.info(
                "[DRY-RUN] Suppressed owner_channel send_direct "
                "(transport=%s, kind=%s, chars=%d, stickers=%d): %s",
                transport.name,
                msg.kind,
                len(cleaned),
                len(sticker_list),
                preview,
            )
            delivery = OwnerDeliveryResult(
                ok=True,
                transport=transport.name,
                dry_run=True,
                sent_text=bool(cleaned),
                sent_sticker_ids=tuple(
                    int(s.sticker_id) for s in sticker_list if s.sticker_id is not None
                ),
                sent_sticker_indices=tuple(range(len(sticker_list))),
            )
        else:
            try:
                delivery = await transport.send(msg)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                delivery = OwnerDeliveryResult(
                    ok=False,
                    transport=transport.name,
                    error=str(exc) or type(exc).__name__,
                    dry_run=False,
                )

        if delivery.ok:
            owner_qq = self._owner_qq()
            db_id = delivery.message_db_id
            if (
                msg.persist_to_history
                and self._message_store is not None
                and db_id is None
            ):
                if delivery.sent_sticker_indices is not None:
                    sent_idx_set = set(delivery.sent_sticker_indices)
                    persisted_stickers = [
                        s for idx, s in enumerate(sticker_list) if idx in sent_idx_set
                    ]
                elif delivery.failed_sticker_ids:
                    sent_id_set = set(delivery.sent_sticker_ids)
                    persisted_stickers = [
                        s
                        for s in sticker_list
                        if s.sticker_id is not None and int(s.sticker_id) in sent_id_set
                    ]
                else:
                    persisted_stickers = list(sticker_list)
                if cleaned or persisted_stickers:
                    persisted_content = (
                        cleaned
                        if cleaned
                        else " ".join(
                            f"[动画表情: {s.description}]"
                            if s.description
                            else "[动画表情]"
                            for s in persisted_stickers
                        )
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
                    bot_name = (
                        self._config.napcat.bot_name
                        if self._config is not None
                        else "Spectra"
                    )
                    collected_ids = list(delivery.platform_message_ids)
                    db_id = await self._message_store.append_message(
                        group_id=None,
                        user_id=owner_qq or "owner",
                        sender_name=bot_name,
                        role="assistant",
                        content=persisted_content,
                        created_at=now_ts,
                        platform_message_id=collected_ids[0] if collected_ids else None,
                        extra_platform_ids=collected_ids,
                        media=outbound_media or None,
                        is_dry_run=delivery.dry_run,
                    )
                    delivery = replace(delivery, message_db_id=db_id)

            if msg.sync_session and self._session_store is not None and owner_qq:
                await self._session_store.record_proactive_turn(
                    f"private:{owner_qq}",
                    message_id=db_id,
                    now=now_ts,
                    consolidator_enqueue=self._consolidator_enqueue,
                )

        if msg.record_trace:
            await self._write_trace(
                msg=msg,
                result=delivery,
                cleaned_text=cleaned,
                now_ts=now_ts,
            )

        return delivery

    async def notify(
        self,
        event_type: str,
        facts: dict[str, Any] | str,
        *,
        kind: OwnerMessageKind = "report",
        fallback_text: str = "",
        priority: OwnerPriority = "normal",
        channel_hint: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> OwnerDeliveryResult:
        """Notify the owner via the mounted agent handler, falling back on error."""
        if self._select_transport(channel_hint) is None:
            return OwnerDeliveryResult(
                ok=False,
                transport="",
                error="no available owner transport",
                skipped=True,
            )

        merged_meta: dict[str, Any] = dict(metadata or {})
        merged_meta.setdefault("event_type", event_type)
        merged_meta.setdefault("priority", priority)
        if channel_hint is not None:
            merged_meta.setdefault("channel_hint", channel_hint)

        if self._agent_turn_handler is not None:
            try:
                res = await self._agent_turn_handler(
                    event_type,
                    facts,
                    kind,
                    merged_meta,
                )
                if isinstance(res, OwnerDeliveryResult) and (res.ok or res.transport):
                    return res
                logger.warning(
                    "Owner agent_turn_handler returned non-ok for %s (%s); "
                    "falling back to direct send.",
                    event_type,
                    getattr(res, "error", None),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Owner agent_turn_handler failed for %s (%s); "
                    "falling back to direct send.",
                    event_type,
                    exc,
                )

        text = fallback_text.strip() or _format_facts_fallback(event_type, facts)
        fallback_res = await self.send_direct(
            OwnerOutboundMessage(
                kind=kind,
                text=text,
                priority=priority,
                channel_hint=channel_hint,
                metadata={**merged_meta, "used_fallback": True},
            )
        )
        return replace(fallback_res, used_fallback=True)

    async def dispatch_inbound(self, event: OwnerInboundEvent) -> Any:
        """Forward an inbound owner event to the registered inbound dispatcher."""
        if self._inbound_dispatcher is None:
            logger.warning(
                "OwnerChannel.dispatch_inbound called without a registered dispatcher "
                "(transport=%s, sender=%s).",
                event.transport,
                event.sender_id,
            )
            return None
        return await self._inbound_dispatcher(event)
