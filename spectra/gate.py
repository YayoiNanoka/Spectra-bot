"""Private-chat session debounce / Jev effort gate and shared group guardrails.

Coordinates per-session message batching and Jev effort routing for private
chats, while providing shared group-chat hard guardrails (mute, refusal
cooldown, estranged affinity avoidance, density/hourly caps) and reply-density
tracking reused by the group Director pipeline.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import random
import re
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Self

from spectra.affinity import AffinitySnapshot
from spectra.config import AppConfig
from spectra.jev import EffortLevel, JevClient, JevDecision
from spectra.messages import MessageRecord, MessageStore, render_assistant_history
from spectra.model_transport import model_call_scope
from spectra.napcat import (
    VISION_PENDING_IMAGE_TAG,
    VISION_PENDING_STICKER_TAG,
    InboundMessage,
)
from spectra.usage import UsageCallback

logger = logging.getLogger(__name__)

ReplyKind = Literal["mentioned", "continuation", "initiation"]

_HOUR_SECONDS = 3600.0
_CONTINUATION_REGULAR_WINDOW_SEC = 120.0
_CONTINUATION_BYSTANDER_WINDOW_SEC = 60.0
_CONTINUATION_MAX_USERS = 2
_RECENT_SHARE_WINDOW_MESSAGES = 10
_RECENT_SHARE_WINDOW_SEC = 900.0
_REFUSAL_NEGATIONS: tuple[str, ...] = ("不要", "不用", "别")
_PRIVATE_IMAGE_REQUEST_FLOOR_SEC = 4.0
_IMAGE_PRESENT_MARKERS: tuple[str, ...] = (
    "[图片",
    "[梗图",
    "[表情包",
    "[动画表情",
    "[擦边",
    VISION_PENDING_IMAGE_TAG,
    VISION_PENDING_STICKER_TAG,
    "VISION_PENDING_",
)
_PENDING_IMAGE_REQUEST_RE = re.compile(
    r"(?:这张图|这图|这个图|上面.{0,4}图|下面.{0,4}图|解释.{0,6}图|"
    r"看.{0,4}这张|看看.{0,4}图|发.{0,4}图|看下.{0,4}图|帮我.{0,6}图|截图)"
)


def _looks_like_pending_image_request(batch: Sequence[InboundMessage]) -> bool:
    """Return ``True`` if a private batch explicitly expects a follow-up image.

    Returns ``False`` immediately once any message in ``batch`` already carries
    an image/sticker/attachment/pending marker or a quoted image.
    """
    if not batch:
        return False
    for msg in batch:
        text = msg.content or ""
        if (
            msg.is_pure_sticker
            or bool(getattr(msg, "has_media", False))
            or bool(getattr(msg, "media", None))
            or any(marker in text for marker in _IMAGE_PRESENT_MARKERS)
        ):
            return False
    return any(
        bool(_PENDING_IMAGE_REQUEST_RE.search(msg.content or "")) for msg in batch
    )


def _make_session_key(group_id: str | None, user_id: str) -> str:
    if group_id is not None:
        return f"group:{group_id}"
    return f"private:{user_id}"


def _contains_refusal_keyword(
    batch: Sequence[InboundMessage],
    keywords: Sequence[str],
) -> bool:
    """Return ``True`` if any message contains a non-negated refusal keyword."""
    cleaned_keywords = [kw.strip() for kw in keywords if kw and kw.strip()]
    if not cleaned_keywords:
        return False
    for msg in batch:
        text = msg.content
        if not text:
            continue
        for kw in cleaned_keywords:
            start = 0
            while True:
                idx = text.find(kw, start)
                if idx == -1:
                    break
                prefix = text[:idx].rstrip()
                if not any(prefix.endswith(neg) for neg in _REFUSAL_NEGATIONS):
                    return True
                start = idx + len(kw)
    return False


@dataclass(slots=True, frozen=True)
class GateDecision:
    """Immutable outcome produced by :class:`EntryGate` for a message batch."""

    session_key: str
    group_id: str | None
    user_id: str
    self_id: str
    reply_to_msg_id: str
    messages: tuple[InboundMessage, ...]
    batch_mentioned: bool
    should_reply: bool
    shadow: bool
    effort: EffortLevel
    reason: str
    jev: JevDecision | None = None
    decision_latency_ms: float = 0.0
    effective_threshold: float | None = None
    trace_id: str = ""


@dataclass
class _SessionState:
    pending: list[InboundMessage] = field(default_factory=list)
    first_arrival: float | None = None
    deadline: float | None = None
    max_deadline: float | None = None
    debounce_task: asyncio.Task[None] | None = None
    evaluating_task: asyncio.Task[None] | None = None
    generating: bool = False
    state_changed: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def evaluating(self) -> bool:
        return self.evaluating_task is not None

    def notify_state_changed(self) -> None:
        old = self.state_changed
        self.state_changed = asyncio.Event()
        old.set()


class EntryGate:
    """Async entry gate sitting between :class:`NapCatAdapter` and reply generation.

    Args:
        config: Root :class:`spectra.config.AppConfig`.
        message_store: Initialized :class:`spectra.messages.MessageStore`.
        jev_client: Optional externally managed :class:`JevClient`. When
            omitted, ``EntryGate`` creates and owns one from ``config.jev``.
        on_trigger: Async callback invoked under the per-session generation
            lock whenever ``decision.should_reply`` is ``True``. Returning
            ``False`` indicates no reply was sent and skips bot-reply /
            proactive quota updates.
        on_decision: Optional sync or async observer invoked on every completed
            decision (triggered, shadow, or filtered).
        clock_fn: Monotonic clock function in seconds (injectable for tests).
        sleep_fn: Async sleep function (injectable for tests).
        rand_fn: Uniform ``[0.0, 1.0)`` random generator (injectable for tests).
    """

    def __init__(
        self,
        config: AppConfig,
        message_store: MessageStore,
        jev_client: JevClient | None = None,
        on_trigger: Callable[[GateDecision], Awaitable[bool | None]] | None = None,
        *,
        on_decision: Callable[[GateDecision], Awaitable[None] | None] | None = None,
        prepare_batch: (
            Callable[
                [str, tuple[InboundMessage, ...]],
                Awaitable[tuple[InboundMessage, ...]],
            ]
            | None
        ) = None,
        is_group_muted: Callable[[str], bool] | None = None,
        affinity_resolver: (
            Callable[[str], Awaitable[AffinitySnapshot] | AffinitySnapshot] | None
        ) = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rand_fn: Callable[[], float] = random.random,
        shadow_backoff_only: bool = False,
        usage_callback: UsageCallback | None = None,
    ) -> None:
        self._config = config
        self._message_store = message_store
        self._jev_client = (
            jev_client
            if jev_client is not None
            else JevClient(config.jev, usage_callback=usage_callback)
        )
        self._owns_jev_client = jev_client is None
        self._on_trigger = on_trigger
        self._on_decision = on_decision
        self._prepare_batch = prepare_batch
        self._is_group_muted = is_group_muted
        self._affinity_resolver = affinity_resolver
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._rand = rand_fn
        self._shadow_backoff_only = bool(shadow_backoff_only)

        self._sessions: dict[str, _SessionState] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._last_bot_reply_at: dict[str, float] = {}
        self._last_proactive_at: dict[str, float] = {}
        self._proactive_timestamps: dict[str, deque[float]] = defaultdict(deque)
        self._bot_reply_timestamps: dict[str, deque[float]] = defaultdict(deque)
        self._refusal_until: dict[str, float] = {}
        self._unanswered_streak: dict[str, int] = {}
        self._backoff_until: dict[str, float] = {}
        self._dry_run_unanswered_streak: dict[str, int] = {}
        self._dry_run_backoff_until: dict[str, float] = {}
        self._dropped_targets: dict[str, dict[int, float]] = {}
        self._dry_run_dropped_targets: dict[str, dict[int, float]] = {}
        self._dropped_media_shas: dict[str, dict[str, float]] = {}
        self._dry_run_dropped_media_shas: dict[str, dict[str, float]] = {}
        self._drop_user_streak: dict[str, dict[str, int]] = {}
        self._drop_user_backoff_until: dict[str, dict[str, float]] = {}
        self._drop_group_streak: dict[str, int] = {}
        self._drop_group_freeze_until: dict[str, float] = {}
        self._dry_run_drop_user_streak: dict[str, dict[str, int]] = {}
        self._dry_run_drop_user_backoff_until: dict[str, dict[str, float]] = {}
        self._dry_run_drop_group_streak: dict[str, int] = {}
        self._dry_run_drop_group_freeze_until: dict[str, float] = {}
        self._last_replied_users: dict[str, list[str]] = {}
        self._continuation_anchor_at: dict[str, float] = {}
        self._last_bot_reply_db_id: dict[str, int] = {}
        self._post_reply_inbound_count: dict[str, int] = {}
        self._closed = False

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Cancel all pending debounce/dispatch tasks and close owned resources."""
        self._closed = True
        current = asyncio.current_task()
        tasks = [task for task in self._tasks if task is not current]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.difference_update(tasks)
        self._sessions.clear()
        if self._owns_jev_client:
            await self._jev_client.close()

    def _track_task(self, task: asyncio.Task[None]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._on_task_done)

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.error(
                    "Unhandled exception in EntryGate task %s",
                    task.get_name(),
                    exc_info=exc,
                )

    def _maybe_cleanup_session(self, session_key: str) -> None:
        state = self._sessions.get(session_key)
        if state is None:
            return
        if (
            not state.pending
            and not state.evaluating
            and not state.generating
            and (state.debounce_task is None or state.debounce_task.done())
        ):
            self._sessions.pop(session_key, None)

    async def _resolve_affinity(self, user_id: str) -> AffinitySnapshot | None:
        if not self._config.affinity.enabled or self._affinity_resolver is None:
            return None
        try:
            res = self._affinity_resolver(user_id)
            if inspect.isawaitable(res):
                res = await res
            return res
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Failed to resolve affinity for user %s in EntryGate.",
                user_id,
                exc_info=True,
            )
            return None

    async def _emit_decision(self, decision: GateDecision) -> None:
        if self._on_decision is None:
            return
        try:
            res = self._on_decision(decision)
            if inspect.isawaitable(res):
                await res
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Unhandled exception in gate on_decision hook (session=%s, reason=%s)",
                decision.session_key,
                decision.reason,
            )

    async def submit(self, msg: InboundMessage) -> None:
        """Submit a persisted private-chat inbound message to the entry gate."""
        if self._closed:
            return
        if msg.group_id is not None:
            logger.warning(
                "EntryGate.submit received group message (group=%s, db_id=%d); "
                "group chats are handled by Director, ignoring.",
                msg.group_id,
                msg.db_id,
            )
            return

        session_key = _make_session_key(None, msg.user_id)
        state = self._sessions.setdefault(session_key, _SessionState())

        now = self._clock()
        debounce_sec = self._config.gate.private_debounce_sec
        max_wait = self._config.gate.max_batch_wait_sec

        if not state.pending:
            state.first_arrival = now
            state.max_deadline = now + max_wait
        assert state.first_arrival is not None
        assert state.max_deadline is not None

        state.pending.append(msg)

        if debounce_sec <= 0.0 or max_wait <= 0.0:
            state.deadline = now
        else:
            normal_deadline = min(state.max_deadline, now + debounce_sec)
            if _looks_like_pending_image_request(state.pending):
                floor_deadline = min(
                    state.max_deadline,
                    state.first_arrival
                    + max(debounce_sec, _PRIVATE_IMAGE_REQUEST_FLOOR_SEC),
                )
                if state.deadline is None:
                    state.deadline = max(normal_deadline, floor_deadline)
                else:
                    state.deadline = max(
                        state.deadline, normal_deadline, floor_deadline
                    )
            else:
                state.deadline = (
                    normal_deadline
                    if state.deadline is None
                    else max(state.deadline, normal_deadline)
                )

        if state.debounce_task is None or state.debounce_task.done():
            task = asyncio.create_task(
                self._run_debounce(session_key),
                name=f"gate-debounce:{session_key}",
            )
            state.debounce_task = task
            self._track_task(task)

    async def _run_debounce(self, session_key: str) -> None:
        state = self._sessions.get(session_key)
        if state is None:
            return
        current_task = asyncio.current_task()
        try:
            if not state.pending or state.first_arrival is None:
                return

            slept_until = state.first_arrival
            while True:
                if self._closed or not state.pending:
                    return
                now = self._clock()
                effective_now = max(now, slept_until)
                target = state.deadline
                if target is None:
                    return
                remaining = target - effective_now
                if remaining > 0.0:
                    await self._sleep(remaining)
                    slept_until = max(slept_until, target)
                    continue

                if state.evaluating or state.generating:
                    wait_event = state.state_changed
                    await wait_event.wait()
                    continue

                break

            if self._closed or not state.pending:
                return

            batch = tuple(state.pending)
            state.pending.clear()
            state.first_arrival = None
            state.deadline = None
            state.max_deadline = None
            if state.debounce_task is current_task:
                state.debounce_task = None

            state.evaluating_task = current_task
            await self._evaluate_and_dispatch(session_key, state, batch)
        finally:
            if state.evaluating_task is current_task:
                state.evaluating_task = None
                state.notify_state_changed()
            if state.debounce_task is current_task:
                state.debounce_task = None
            self._maybe_cleanup_session(session_key)

    def density_factor(
        self,
        group_id: str,
        now: float | None = None,
    ) -> tuple[float, int]:
        """Compute sliding-window reply density fatigue factor and reply count."""
        gate_cfg = self._config.gate
        ts_now = self._clock() if now is None else now
        window = gate_cfg.density_window_sec
        dq = self._bot_reply_timestamps[group_id]
        while dq and (ts_now - dq[0]) >= window:
            dq.popleft()
        count = len(dq)
        if not gate_cfg.density_limit_enabled:
            return 1.0, count
        max_replies = gate_cfg.density_max_replies
        if count >= max_replies:
            return 0.0, count
        soft_limit = int(max_replies * gate_cfg.density_soft_ratio)
        if count < soft_limit:
            return 1.0, count
        progress = (count - soft_limit) / max(1, max_replies - soft_limit)
        return max(0.1, 1.0 - progress * 0.9), count

    async def _build_jev_state(
        self,
        *,
        user_id: str,
        batch: tuple[InboundMessage, ...],
    ) -> dict[str, Any]:
        bot_name = self._config.napcat.bot_name
        limit = self._config.gate.state_message_limit
        min_batch_db_id = min(m.db_id for m in batch)
        max_fetch_limit = max(256, limit * 16)
        fetch_limit = limit + len(batch)
        prior_rows: list[MessageRecord] = []

        while True:
            rows = await self._message_store.get_private_messages(
                user_id,
                limit=fetch_limit,
                include_dry_run=self._config.napcat.is_dry_run(None, user_id=user_id),
            )

            prior_rows = [rec for rec in rows if rec.id < min_batch_db_id]
            if (
                len(prior_rows) >= limit
                or len(rows) < fetch_limit
                or fetch_limit >= max_fetch_limit
            ):
                break
            fetch_limit = min(max_fetch_limit, fetch_limit * 2)

        recent_rows = prior_rows[-limit:]
        recent_messages: list[str] = []
        for rec in recent_rows:
            if rec.role == "assistant":
                rendered = render_assistant_history(rec.content, rec.media)
                if rendered:
                    recent_messages.append(f"[{bot_name}(你)]: {rendered}")
            else:
                content = rec.content
                if VISION_PENDING_IMAGE_TAG in content:
                    content = content.replace(VISION_PENDING_IMAGE_TAG, "[图片]")
                if VISION_PENDING_STICKER_TAG in content:
                    content = content.replace(VISION_PENDING_STICKER_TAG, "[表情包]")
                recent_messages.append(f"[{rec.sender_name}]: {content}")
        latest_batch = [f"[{m.sender_name}]: {m.content}" for m in batch]
        return {
            "chat_type": "private",
            "bot_name": bot_name,
            "recent_messages": recent_messages,
            "latest_batch": latest_batch,
            "in_hot_window": False,
        }

    def _is_locked_owner(
        self,
        user_id: str,
        affinity: AffinitySnapshot | None,
    ) -> bool:
        owner_qq = self._config.access.owner_qq.strip()
        return bool(
            affinity is not None
            and affinity.locked
            and owner_qq
            and str(user_id).strip() == owner_qq
        )

    def _is_estranged(
        self,
        user_id: str,
        affinity: AffinitySnapshot | None,
    ) -> bool:
        return bool(
            affinity is not None
            and affinity.tier == "estranged"
            and not self._is_locked_owner(user_id, affinity)
        )

    def _group_is_muted(self, group_id: str | None) -> bool:
        return bool(
            group_id is not None
            and self._is_group_muted is not None
            and self._is_group_muted(group_id)
        )

    async def _select_target_and_affinity(
        self,
        group_id: str | None,
        batch: tuple[InboundMessage, ...],
        batch_mentioned: bool,
    ) -> tuple[InboundMessage, AffinitySnapshot | None]:
        if group_id is None:
            target = batch[-1]
            return target, await self._resolve_affinity(target.user_id)
        if batch_mentioned:
            candidates = [m for m in reversed(batch) if m.is_mentioned_bot]
        else:
            non_at_other = [
                m
                for m in reversed(batch)
                if not (m.starts_with_at_other and not m.is_mentioned_bot)
            ]
            candidates = non_at_other or list(reversed(batch))
        if len(candidates) == 1:
            target = candidates[0]
            return target, await self._resolve_affinity(target.user_id)
        aff_cache: dict[str, AffinitySnapshot | None] = {}
        for msg in candidates:
            if msg.user_id not in aff_cache:
                aff_cache[msg.user_id] = await self._resolve_affinity(msg.user_id)
        for msg in candidates:
            aff = aff_cache[msg.user_id]
            if not self._is_estranged(msg.user_id, aff) and not msg.is_pure_sticker:
                return msg, aff
        for msg in candidates:
            aff = aff_cache[msg.user_id]
            if not self._is_estranged(msg.user_id, aff):
                return msg, aff
        target = candidates[0]
        return target, aff_cache[target.user_id]

    async def _evaluate_and_dispatch(
        self,
        session_key: str,
        state: _SessionState,
        batch: tuple[InboundMessage, ...],
    ) -> None:
        trace_id = uuid.uuid4().hex[:16]
        with model_call_scope(trace_id=trace_id, session_key=session_key):
            await self._evaluate_and_dispatch_body(
                session_key, state, batch, trace_id=trace_id
            )

    async def _evaluate_and_dispatch_body(
        self,
        session_key: str,
        state: _SessionState,
        batch: tuple[InboundMessage, ...],
        *,
        trace_id: str,
    ) -> None:
        started = self._clock()
        if self._prepare_batch is not None:
            batch = await self._prepare_batch(session_key, batch)
            if self._closed or not batch:
                return
        batch_mentioned = any(m.is_mentioned_bot for m in batch)
        target, affinity = await self._select_target_and_affinity(
            None, batch, batch_mentioned
        )

        def make_decision(
            *,
            should_reply: bool,
            effort: EffortLevel,
            reason: str,
            jev: JevDecision | None = None,
        ) -> GateDecision:
            latency_ms = max(0.0, (self._clock() - started) * 1000.0)
            return GateDecision(
                session_key=session_key,
                group_id=None,
                user_id=target.user_id,
                self_id=target.self_id,
                reply_to_msg_id=target.message_id,
                messages=batch,
                batch_mentioned=batch_mentioned,
                should_reply=should_reply,
                shadow=False,
                effort=effort,
                reason=reason,
                jev=jev,
                decision_latency_ms=latency_ms,
                trace_id=trace_id,
            )

        if self._is_estranged(target.user_id, affinity):
            avoid_prob = self._config.affinity.estranged_avoid_direct_prob
            if avoid_prob > 0.0 and self._rand() < avoid_prob:
                await self._emit_decision(
                    make_decision(
                        should_reply=False,
                        effort="default",
                        reason="filtered_affinity_avoid",
                    )
                )
                return

        jev_res: JevDecision | None = None
        effort: EffortLevel = "default"
        if self._config.jev.is_configured:
            jev_state = await self._build_jev_state(
                user_id=target.user_id,
                batch=batch,
            )
            jev_res = await self._jev_client.evaluate(
                jev_state,
                include_should_reply=False,
            )
            effort = jev_res.effort

        while state.generating:
            if self._closed:
                return
            wait_event = state.state_changed
            await wait_event.wait()
        if self._closed:
            return

        decision = make_decision(
            should_reply=True,
            effort=effort,
            reason="private",
            jev=jev_res,
        )
        await self._run_trigger_locked(state, decision)

    def _effective_hourly_cap(self, group_id: str) -> int:
        gate_cfg = self._config.gate
        gid = str(group_id).strip()
        if gid in gate_cfg.group_hourly_cap_overrides:
            return max(0, int(gate_cfg.group_hourly_cap_overrides[gid]))
        return max(0, int(gate_cfg.proactive_max_per_hour))

    def record_group_engagement(self, group_id: str) -> None:
        """Clear unanswered proactive streak and backoff cooldown for ``group_id``."""
        self._unanswered_streak.pop(group_id, None)
        self._backoff_until.pop(group_id, None)
        self._dry_run_unanswered_streak.pop(group_id, None)
        self._dry_run_backoff_until.pop(group_id, None)

    def clear_group_drop_backoff(
        self,
        group_id: str,
        *,
        dry_run: bool | None = None,
    ) -> None:
        """Clear initiation drop streaks, per-user backoffs, and group freeze."""
        gid = str(group_id).strip()
        if not gid:
            return
        if dry_run is None or not dry_run:
            self._drop_user_streak.pop(gid, None)
            self._drop_user_backoff_until.pop(gid, None)
            self._drop_group_streak.pop(gid, None)
            self._drop_group_freeze_until.pop(gid, None)
        if dry_run is None or dry_run:
            self._dry_run_drop_user_streak.pop(gid, None)
            self._dry_run_drop_user_backoff_until.pop(gid, None)
            self._dry_run_drop_group_streak.pop(gid, None)
            self._dry_run_drop_group_freeze_until.pop(gid, None)

    def record_initiation_drop(
        self,
        group_id: str,
        *,
        target_user_id: str | None = None,
        target_db_id: int | None = None,
        media_sha256s: Sequence[str] = (),
        dry_run: bool = False,
        now: float | None = None,
    ) -> None:
        """Record an initiation drop (``cancelled_critic`` / ``speaker_no_reply``).

        Maintains completely independent in-memory state: never touches formal
        reply quotas, density trackers, or ``record_group_reply``.
        """
        gid = str(group_id).strip()
        if not gid:
            return
        cur = self._clock() if now is None else float(now)
        gate_cfg = self._config.gate

        # 1. Dropped target / media sha256 anti-reselect TTL (isolated by dry_run).
        ttl = float(gate_cfg.dropped_target_ttl_sec)
        if ttl > 0.0:
            expires_at = cur + ttl
            target_map = (
                self._dry_run_dropped_targets if dry_run else self._dropped_targets
            )
            media_map = (
                self._dry_run_dropped_media_shas
                if dry_run
                else self._dropped_media_shas
            )
            if target_db_id is not None and int(target_db_id) > 0:
                g_targets = target_map.setdefault(gid, {})
                for old_id in [k for k, exp in g_targets.items() if exp <= cur]:
                    g_targets.pop(old_id, None)
                g_targets[int(target_db_id)] = expires_at
            norm_shas = [
                s for raw in media_sha256s if (s := str(raw or "").strip().lower())
            ]
            if norm_shas:
                g_shas = media_map.setdefault(gid, {})
                for old_sha in [k for k, exp in g_shas.items() if exp <= cur]:
                    g_shas.pop(old_sha, None)
                for sha in norm_shas:
                    g_shas[sha] = expires_at

        # 2. Per-(group, target_user) exponential backoff + group 4-drop freeze
        #    (strictly isolated by dry_run; independent of _shadow_backoff_only).
        use_dry = bool(dry_run)
        user_streak_map = (
            self._dry_run_drop_user_streak if use_dry else self._drop_user_streak
        )
        user_backoff_map = (
            self._dry_run_drop_user_backoff_until
            if use_dry
            else self._drop_user_backoff_until
        )
        group_streak_map = (
            self._dry_run_drop_group_streak if use_dry else self._drop_group_streak
        )
        group_freeze_map = (
            self._dry_run_drop_group_freeze_until
            if use_dry
            else self._drop_group_freeze_until
        )

        uid = str(target_user_id or "").strip()
        base_sec = float(gate_cfg.drop_backoff_base_sec)
        max_sec = float(gate_cfg.drop_backoff_max_sec)
        if uid and base_sec > 0.0 and max_sec > 0.0:
            g_u_streaks = user_streak_map.setdefault(gid, {})
            n = g_u_streaks.get(uid, 0) + 1
            g_u_streaks[uid] = n
            delay = min(base_sec * (2.0 ** (n - 1)), max_sec)
            g_u_backoffs = user_backoff_map.setdefault(gid, {})
            g_u_backoffs[uid] = cur + delay

        threshold = int(gate_cfg.drop_backoff_group_threshold)
        freeze_sec = float(gate_cfg.drop_backoff_group_freeze_sec)
        if threshold > 0 and freeze_sec > 0.0:
            g_streak = group_streak_map.get(gid, 0) + 1
            group_streak_map[gid] = g_streak
            if g_streak >= threshold:
                group_freeze_map[gid] = cur + freeze_sec

    def is_dropped_target(
        self,
        group_id: str,
        *,
        target_db_id: int | None = None,
        media_sha256s: Sequence[str] = (),
        has_new_text: bool = False,
        dry_run: bool = False,
        now: float | None = None,
    ) -> bool:
        """Return ``True`` if an initiation target or uncaptioned media was dropped."""
        gid = str(group_id).strip()
        if not gid or float(self._config.gate.dropped_target_ttl_sec) <= 0.0:
            return False
        cur = self._clock() if now is None else float(now)
        target_map = self._dry_run_dropped_targets if dry_run else self._dropped_targets
        g_targets = target_map.get(gid)
        if g_targets:
            for old_id in [k for k, exp in g_targets.items() if exp <= cur]:
                g_targets.pop(old_id, None)
            if not g_targets:
                target_map.pop(gid, None)
            elif target_db_id is not None and int(target_db_id) in g_targets:
                return True

        if not has_new_text and media_sha256s:
            media_map = (
                self._dry_run_dropped_media_shas
                if dry_run
                else self._dropped_media_shas
            )
            g_shas = media_map.get(gid)
            if g_shas:
                for old_sha in [k for k, exp in g_shas.items() if exp <= cur]:
                    g_shas.pop(old_sha, None)
                if not g_shas:
                    media_map.pop(gid, None)
                else:
                    for raw in media_sha256s:
                        sha = str(raw or "").strip().lower()
                        if sha and sha in g_shas:
                            return True
        return False

    def is_drop_backoff_active(
        self,
        group_id: str,
        *,
        target_user_id: str | None = None,
        dry_run: bool = False,
        now: float | None = None,
    ) -> bool:
        """Return ``True`` if group freeze or per-user drop backoff is active."""
        gid = str(group_id).strip()
        if not gid:
            return False
        cur = self._clock() if now is None else float(now)
        gate_cfg = self._config.gate
        use_dry = bool(dry_run)
        group_freeze_map = (
            self._dry_run_drop_group_freeze_until
            if use_dry
            else self._drop_group_freeze_until
        )
        if (
            gate_cfg.drop_backoff_group_threshold > 0
            and gate_cfg.drop_backoff_group_freeze_sec > 0.0
        ):
            freeze_until = group_freeze_map.get(gid, 0.0)
            if cur < freeze_until:
                return True
            if gid in group_freeze_map and cur >= freeze_until:
                group_freeze_map.pop(gid, None)

        uid = str(target_user_id or "").strip()
        if (
            uid
            and gate_cfg.drop_backoff_base_sec > 0.0
            and gate_cfg.drop_backoff_max_sec > 0.0
        ):
            user_backoff_map = (
                self._dry_run_drop_user_backoff_until
                if use_dry
                else self._drop_user_backoff_until
            )
            g_backoffs = user_backoff_map.get(gid)
            if g_backoffs:
                until = g_backoffs.get(uid, 0.0)
                if cur < until:
                    return True
                if uid in g_backoffs and cur >= until:
                    g_backoffs.pop(uid, None)
                    if not g_backoffs:
                        user_backoff_map.pop(gid, None)
        return False

    def clear_group_continuation(self, group_id: str) -> None:
        """Clear in-memory continuation anchor and recent interlocutors."""
        self._last_replied_users.pop(group_id, None)
        self._continuation_anchor_at.pop(group_id, None)
        self._last_bot_reply_db_id.pop(group_id, None)
        self._post_reply_inbound_count.pop(group_id, None)

    def note_group_inbound(self, group_id: str) -> None:
        """Increment the post-reply inbound message counter for ``group_id``."""
        if group_id in self._last_bot_reply_at:
            self._post_reply_inbound_count[group_id] = (
                self._post_reply_inbound_count.get(group_id, 0) + 1
            )

    def is_fast_continuation(
        self,
        group_id: str,
        user_id: str | None,
        *,
        now: float | None = None,
        post_reply_fast_messages: int = 6,
        already_counted: int = 0,
    ) -> bool:
        """Return ``True`` if an inbound message qualifies for fast-lane continuation.

        Strictly read-only (never mutates internal anchors or counters).
        """
        cur = self._clock() if now is None else float(now)
        anchor_at = self._continuation_anchor_at.get(group_id)
        if anchor_at is not None:
            elapsed = cur - anchor_at
            if 0.0 <= elapsed <= _CONTINUATION_BYSTANDER_WINDOW_SEC:
                return True
            if 0.0 <= elapsed <= _CONTINUATION_REGULAR_WINDOW_SEC:
                uid = str(user_id or "").strip()
                if uid and uid in self._last_replied_users.get(group_id, ()):
                    return True
        if post_reply_fast_messages > 0:
            last_reply = self._last_bot_reply_at.get(group_id)
            if last_reply is not None and 0.0 <= (cur - last_reply) <= 300.0:
                count = self._post_reply_inbound_count.get(group_id, 0)
                effective_count = max(0, count - max(0, int(already_counted)))
                if effective_count < post_reply_fast_messages:
                    return True
        return False

    def is_proactive_shadow(self) -> bool:
        """Return True when group proactive mode is ``shadow``."""
        return self._config.gate.proactive_mode == "shadow"

    def _check_static_initiation_block(self, group_id: str) -> str | None:
        """Side-effect-free check for static/config-level initiation blocks."""
        gate_cfg = self._config.gate
        if self._group_is_muted(group_id):
            return "filtered_group_muted"
        if gate_cfg.proactive_mode == "off":
            return "filtered_proactive_off"
        if (
            gate_cfg.active_reply.whitelist
            and group_id not in gate_cfg.active_reply.whitelist
        ):
            return "filtered_whitelist"
        if self._effective_hourly_cap(group_id) == 0:
            return "filtered_group_silent"
        return None

    def initiation_block_until(
        self,
        group_id: str,
        now: float | None = None,
        *,
        dry_run: bool = False,
        include_shadow_backoff: bool = True,
    ) -> float | None:
        """Return timestamp when deterministic initiation blocks expire, or ``None``.

        Strictly side-effect-free: never mutates internal deques or dicts.
        Returns ``float('inf')`` for static/indefinite blocks (muted,
        proactive_off, whitelist miss, hourly cap == 0).
        When ``include_shadow_backoff=False``, matches ``check_director_guardrails``
        1-to-1 by ignoring dry-run / shadow-only backoff timers.
        """
        if self._check_static_initiation_block(group_id) is not None:
            return float("inf")

        cur = self._clock() if now is None else float(now)
        gate_cfg = self._config.gate
        block_ends: list[float] = []

        # 5. Active refusal cooldown.
        refusal_until = self._refusal_until.get(group_id, 0.0)
        if refusal_until > cur:
            block_ends.append(refusal_until)

        # 6. Sliding-window reply density cap (non-mutating).
        if gate_cfg.density_limit_enabled:
            max_replies = int(gate_cfg.density_max_replies)
            if max_replies <= 0:
                return float("inf")
            window = float(gate_cfg.density_window_sec)
            reply_dq = self._bot_reply_timestamps.get(group_id)
            if reply_dq:
                active_replies = sorted(ts for ts in reply_dq if (cur - ts) < window)
                if len(active_replies) >= max_replies:
                    earliest_blocking = active_replies[
                        len(active_replies) - max_replies
                    ]
                    block_ends.append(earliest_blocking + window)

        # 7. Unanswered backoff (live or dry-run shadow).
        if gate_cfg.unanswered_backoff_threshold > 0:
            if include_shadow_backoff:
                use_shadow = bool(dry_run) or self._shadow_backoff_only
                backoff_map = (
                    self._dry_run_backoff_until if use_shadow else self._backoff_until
                )
                backoff_until = backoff_map.get(group_id, 0.0)
                if backoff_until > cur:
                    block_ends.append(backoff_until)
            elif not self._shadow_backoff_only:
                backoff_until = self._backoff_until.get(group_id, 0.0)
                if backoff_until > cur:
                    block_ends.append(backoff_until)

        # 8. Hourly proactive cap (non-mutating).
        effective_hourly_cap = self._effective_hourly_cap(group_id)
        pro_dq = self._proactive_timestamps.get(group_id)
        if pro_dq:
            active_pro = sorted(ts for ts in pro_dq if (cur - ts) < _HOUR_SECONDS)
            if len(active_pro) >= effective_hourly_cap:
                earliest_blocking = active_pro[len(active_pro) - effective_hourly_cap]
                block_ends.append(earliest_blocking + _HOUR_SECONDS)

        # 9. Proactive cooldown.
        if gate_cfg.proactive_cooldown_sec > 0.0:
            last_pro = self._last_proactive_at.get(group_id)
            if (
                last_pro is not None
                and (cur - last_pro) < gate_cfg.proactive_cooldown_sec
            ):
                block_ends.append(last_pro + gate_cfg.proactive_cooldown_sec)

        # 10. Drop-backoff group freeze (deterministic hard block in both live
        #     and dry-run, strictly isolated by dry_run and independent of
        #     _shadow_backoff_only / include_shadow_backoff).
        if (
            gate_cfg.drop_backoff_group_threshold > 0
            and gate_cfg.drop_backoff_group_freeze_sec > 0.0
        ):
            freeze_map = (
                self._dry_run_drop_group_freeze_until
                if dry_run
                else self._drop_group_freeze_until
            )
            freeze_until = freeze_map.get(group_id, 0.0)
            if freeze_until > cur:
                block_ends.append(freeze_until)

        return max(block_ends) if block_ends else None

    def get_last_replied_users(
        self,
        group_id: str,
        *,
        now: float | None = None,
    ) -> tuple[str, ...]:
        """Return up to 2 recent replied user IDs if within the 120s window."""
        cur = self._clock() if now is None else now
        anchor_at = self._continuation_anchor_at.get(group_id)
        if anchor_at is None or (cur - anchor_at) > _CONTINUATION_REGULAR_WINDOW_SEC:
            self.clear_group_continuation(group_id)
            return ()
        return tuple(self._last_replied_users.get(group_id, ()))

    def get_last_bot_reply_db_id(
        self,
        group_id: str,
        *,
        now: float | None = None,
    ) -> int | None:
        """Return the last persisted bot reply DB ID if within the 120s window."""
        cur = self._clock() if now is None else now
        anchor_at = self._continuation_anchor_at.get(group_id)
        if anchor_at is None or (cur - anchor_at) > _CONTINUATION_REGULAR_WINDOW_SEC:
            self.clear_group_continuation(group_id)
            return None
        return self._last_bot_reply_db_id.get(group_id)

    def classify_group_reply_kind(
        self,
        group_id: str,
        *,
        batch_mentioned: bool,
        is_to_self: bool,
        target_user_id: str,
        intervening_other_messages: int | None = None,
        mentions_bot_name: bool = False,
        now: float | None = None,
    ) -> ReplyKind:
        """Classify a group reply as mentioned, continuation, or initiation.

        Restart is strictly fail-closed: without an in-memory anchor from a
        recent persisted bot reply, unmentioned messages default to ``initiation``.
        """
        if batch_mentioned:
            return "mentioned"
        if not is_to_self and not mentions_bot_name:
            return "initiation"
        cur = self._clock() if now is None else now
        anchor_at = self._continuation_anchor_at.get(group_id)
        if anchor_at is None:
            return "initiation"
        elapsed = cur - anchor_at
        if elapsed < 0.0:
            return "initiation"
        if elapsed > _CONTINUATION_REGULAR_WINDOW_SEC:
            self.clear_group_continuation(group_id)
            return "initiation"
        if intervening_other_messages is None:
            return "initiation"
        in_bystander_window = elapsed <= _CONTINUATION_BYSTANDER_WINDOW_SEC
        uid = str(target_user_id).strip()
        recent_users = self._last_replied_users.get(group_id, ())
        if (
            uid
            and uid in recent_users
            and intervening_other_messages < 2
            and (is_to_self or (mentions_bot_name and in_bystander_window))
        ):
            return "continuation"
        if in_bystander_window and intervening_other_messages == 0:
            return "continuation"
        return "initiation"

    async def has_recent_bot_share(
        self,
        group_id: str,
        *,
        now_ts: float | None = None,
        window_messages: int = _RECENT_SHARE_WINDOW_MESSAGES,
        window_sec: float = _RECENT_SHARE_WINDOW_SEC,
        include_dry_run: bool = False,
    ) -> bool:
        """Return True if bot spoke within ``window_messages`` AND ``window_sec``."""
        if window_messages <= 0 or window_sec <= 0.0:
            return False
        rows = await self._message_store.get_group_messages(
            group_id,
            limit=window_messages,
            include_dry_run=include_dry_run,
        )
        assistant_rows = [r for r in rows if r.role == "assistant"]
        if not assistant_rows:
            return False
        latest_ts = max(int(r.created_at) for r in assistant_rows)
        ref_ts = time.time() if now_ts is None else float(now_ts)
        return max(0.0, ref_ts - latest_ts) <= window_sec

    def would_unanswered_backoff(
        self,
        group_id: str,
        *,
        now: float | None = None,
    ) -> bool:
        """Return ``True`` if ``group_id`` is in active or dry-run shadow backoff."""
        gate_cfg = self._config.gate
        if gate_cfg.unanswered_backoff_threshold <= 0:
            return False
        cur = self._clock() if now is None else now
        real_until = self._backoff_until.get(group_id, 0.0)
        if cur < real_until:
            return True
        if group_id in self._backoff_until and cur >= real_until:
            self._backoff_until.pop(group_id, None)
        dry_until = self._dry_run_backoff_until.get(group_id, 0.0)
        if cur < dry_until:
            return True
        if group_id in self._dry_run_backoff_until and cur >= dry_until:
            self._dry_run_backoff_until.pop(group_id, None)
        return False

    def hydrate_hourly_reply_timestamps(
        self,
        mapping: Mapping[str, Sequence[float]],
        *,
        reply_timestamps: Mapping[str, Sequence[float]] | None = None,
        wall_now: float | None = None,
    ) -> None:
        """Hydrate per-group hourly proactive and density-window deques."""
        mono_now = self._clock()
        auto_wall_now: float | None = None

        def _to_mono_age(raw_ts: float) -> tuple[float, float]:
            nonlocal auto_wall_now
            ts = float(raw_ts)
            if wall_now is not None:
                ref_now = float(wall_now)
            elif self._clock is time.monotonic and ts > mono_now + _HOUR_SECONDS:
                if auto_wall_now is None:
                    auto_wall_now = time.time()
                ref_now = auto_wall_now
            else:
                ref_now = mono_now
            age = ref_now - ts
            return age, mono_now - max(0.0, age)

        for raw_gid, raw_timestamps in mapping.items():
            gid = str(raw_gid).strip()
            if not gid:
                continue
            valid: list[float] = []
            for raw_ts in raw_timestamps:
                age, mapped_ts = _to_mono_age(raw_ts)
                if age < _HOUR_SECONDS:
                    valid.append(mapped_ts)
            if valid:
                valid.sort()
                self._proactive_timestamps[gid] = deque(valid)
                self._last_proactive_at[gid] = valid[-1]

        density_window = float(self._config.gate.density_window_sec)
        if density_window > 0.0:
            reply_source = reply_timestamps if reply_timestamps is not None else mapping
            for raw_gid, raw_timestamps in reply_source.items():
                gid = str(raw_gid).strip()
                if not gid:
                    continue
                valid_density: list[float] = []
                for raw_ts in raw_timestamps:
                    age, mapped_ts = _to_mono_age(raw_ts)
                    if age < density_window:
                        valid_density.append(mapped_ts)
                if valid_density:
                    valid_density.sort()
                    self._bot_reply_timestamps[gid] = deque(valid_density)
                    prev_last = self._last_bot_reply_at.get(gid)
                    if prev_last is None or valid_density[-1] > prev_last:
                        self._last_bot_reply_at[gid] = valid_density[-1]

    def record_group_reply(
        self,
        group_id: str,
        *,
        reply_kind: ReplyKind | None = None,
        proactive: bool = True,
        is_proactive: bool | None = None,
        target_user_id: str | None = None,
        reply_db_id: int | None = None,
        dry_run: bool = False,
        now: float | None = None,
    ) -> None:
        """Record a sent group reply in shared density/hourly/backoff trackers."""
        done_now = self._clock() if now is None else now
        if reply_kind is not None:
            effective_kind: ReplyKind = reply_kind
        else:
            effective_proactive = proactive if is_proactive is None else is_proactive
            effective_kind = "initiation" if effective_proactive else "mentioned"

        prev_anchor = self._continuation_anchor_at.get(group_id)
        self._last_bot_reply_at[group_id] = done_now
        self._continuation_anchor_at[group_id] = done_now
        self._post_reply_inbound_count[group_id] = 0
        if reply_db_id is not None:
            self._last_bot_reply_db_id[group_id] = int(reply_db_id)
        else:
            self._last_bot_reply_db_id.pop(group_id, None)

        uid = str(target_user_id).strip() if target_user_id is not None else ""
        if effective_kind == "initiation":
            self._last_replied_users[group_id] = [uid] if uid else []
        else:
            if (
                prev_anchor is None
                or (done_now - prev_anchor) > _CONTINUATION_REGULAR_WINDOW_SEC
            ):
                users: list[str] = []
            else:
                users = list(self._last_replied_users.get(group_id, ()))
            if uid:
                if uid in users:
                    users.remove(uid)
                users.append(uid)
                if len(users) > _CONTINUATION_MAX_USERS:
                    users = users[-_CONTINUATION_MAX_USERS:]
            self._last_replied_users[group_id] = users

        dq = self._bot_reply_timestamps[group_id]
        dq.append(done_now)
        window = self._config.gate.density_window_sec
        while dq and (done_now - dq[0]) >= window:
            dq.popleft()
        self.clear_group_drop_backoff(
            group_id,
            dry_run=bool(dry_run),
        )
        if effective_kind == "initiation":
            self._last_proactive_at[group_id] = done_now
            pro_dq = self._proactive_timestamps[group_id]
            pro_dq.append(done_now)
            while pro_dq and (done_now - pro_dq[0]) >= _HOUR_SECONDS:
                pro_dq.popleft()
            gate_cfg = self._config.gate
            if not dry_run and not self._shadow_backoff_only:
                streak = self._unanswered_streak.get(group_id, 0) + 1
                self._unanswered_streak[group_id] = streak
                if (
                    gate_cfg.unanswered_backoff_threshold > 0
                    and streak >= gate_cfg.unanswered_backoff_threshold
                ):
                    self._backoff_until[group_id] = (
                        done_now + gate_cfg.unanswered_backoff_minutes * 60.0
                    )
            else:
                dry_streak = self._dry_run_unanswered_streak.get(group_id, 0) + 1
                self._dry_run_unanswered_streak[group_id] = dry_streak
                if (
                    gate_cfg.unanswered_backoff_threshold > 0
                    and dry_streak >= gate_cfg.unanswered_backoff_threshold
                ):
                    self._dry_run_backoff_until[group_id] = (
                        done_now + gate_cfg.unanswered_backoff_minutes * 60.0
                    )
        else:
            self.record_group_engagement(group_id)

    def clear_group_runtime_state(
        self,
        group_id: str | None = None,
        *,
        exclude_groups: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        """Clear transient per-group cooldown/rate/backoff runtime state.

        When ``group_id`` is provided, clears only that group. Otherwise clears
        every tracked group except those in ``exclude_groups``.
        """
        state_maps: tuple[dict[str, Any], ...] = (
            self._last_bot_reply_at,
            self._last_proactive_at,
            self._proactive_timestamps,
            self._bot_reply_timestamps,
            self._refusal_until,
            self._unanswered_streak,
            self._backoff_until,
            self._dry_run_unanswered_streak,
            self._dry_run_backoff_until,
            self._dropped_targets,
            self._dry_run_dropped_targets,
            self._dropped_media_shas,
            self._dry_run_dropped_media_shas,
            self._drop_user_streak,
            self._drop_user_backoff_until,
            self._drop_group_streak,
            self._drop_group_freeze_until,
            self._dry_run_drop_user_streak,
            self._dry_run_drop_user_backoff_until,
            self._dry_run_drop_group_streak,
            self._dry_run_drop_group_freeze_until,
            self._last_replied_users,
            self._continuation_anchor_at,
            self._last_bot_reply_db_id,
            self._post_reply_inbound_count,
        )
        if group_id is not None:
            gid = str(group_id).strip()
            for mapping in state_maps:
                mapping.pop(gid, None)
            return
        if not exclude_groups:
            for mapping in state_maps:
                mapping.clear()
            return
        excluded = {str(g).strip() for g in exclude_groups if str(g).strip()}
        for mapping in state_maps:
            for key in [k for k in list(mapping.keys()) if k not in excluded]:
                mapping.pop(key, None)

    def get_group_rate_snapshot(
        self,
        group_id: str,
        *,
        now: float | None = None,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        """Return per-group hourly quota and unanswered-backoff status snapshot."""
        cur = self._clock() if now is None else now
        gate_cfg = self._config.gate
        pro_dq = self._proactive_timestamps[group_id]
        while pro_dq and (cur - pro_dq[0]) >= _HOUR_SECONDS:
            pro_dq.popleft()
        hourly_used = len(pro_dq)
        hourly_limit = self._effective_hourly_cap(group_id)
        hourly_remaining = max(0, hourly_limit - hourly_used)
        is_dry = (
            self._config.napcat.is_dry_run(group_id)
            if dry_run is None
            else bool(dry_run)
        )
        use_shadow_backoff = is_dry or self._shadow_backoff_only
        backoff_map = (
            self._dry_run_backoff_until if use_shadow_backoff else self._backoff_until
        )
        backoff_until = backoff_map.get(group_id, 0.0)
        in_backoff = gate_cfg.unanswered_backoff_threshold > 0 and cur < backoff_until
        if not in_backoff and group_id in backoff_map and cur >= backoff_until:
            backoff_map.pop(group_id, None)
        snapshot: dict[str, Any] = {
            "hourly_used": hourly_used,
            "hourly_limit": hourly_limit,
            "hourly_remaining": hourly_remaining,
            "in_unanswered_backoff": in_backoff,
        }
        if in_backoff:
            snapshot["backoff_remaining_sec"] = max(1, int(backoff_until - cur))
        return snapshot

    def get_group_rhythm(
        self,
        group_id: str,
        *,
        now: float | None = None,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        """Return lightweight group reply rhythm stats for Director Stage 3."""
        cur = self._clock() if now is None else now
        gate_cfg = self._config.gate
        dq = self._bot_reply_timestamps[group_id]
        window = gate_cfg.density_window_sec
        while dq and (cur - dq[0]) >= window:
            dq.popleft()
        rate_snapshot = self.get_group_rate_snapshot(group_id, now=cur, dry_run=dry_run)
        last_bot = self._last_bot_reply_at.get(group_id)
        return {
            "recent_replies_in_window": len(dq),
            "density_window_sec": int(window),
            "proactive_used_this_hour": rate_snapshot["hourly_used"],
            "proactive_max_per_hour": rate_snapshot["hourly_limit"],
            "sec_since_last_reply": (
                max(0, int(cur - last_bot)) if last_bot is not None else None
            ),
            **rate_snapshot,
        }

    def observe_group_refusal(
        self,
        group_id: str,
        batch: Sequence[InboundMessage],
        *,
        now: float | None = None,
    ) -> bool:
        """Record refusal cooldown if a hot-window batch hits a refusal keyword."""
        gate_cfg = self._config.gate
        if gate_cfg.hot_window_sec <= 0.0:
            return False
        cur = self._clock() if now is None else now
        last_bot = self._last_bot_reply_at.get(group_id)
        if last_bot is None or (cur - last_bot) > gate_cfg.hot_window_sec:
            return False
        if not _contains_refusal_keyword(batch, gate_cfg.refusal_keywords):
            return False
        if gate_cfg.refusal_cooldown_sec > 0.0:
            self._refusal_until[group_id] = cur + gate_cfg.refusal_cooldown_sec
        return True

    def check_director_guardrails(
        self,
        group_id: str,
        batch: Sequence[InboundMessage],
        *,
        batch_mentioned: bool,
        target_user_id: str,
        affinity: AffinitySnapshot | None,
        reply_kind: ReplyKind | None = None,
        recent_share_hit: bool = False,
        now: float | None = None,
    ) -> str | None:
        """Enforce physical hard guardrails for a group Director batch."""
        gate_cfg = self._config.gate
        cur = self._clock() if now is None else float(now)
        effective_kind: ReplyKind = (
            reply_kind
            if reply_kind is not None
            else ("mentioned" if batch_mentioned else "initiation")
        )
        if self._group_is_muted(group_id):
            return "filtered_group_muted"
        if effective_kind == "mentioned":
            has_refusal = _contains_refusal_keyword(batch, gate_cfg.refusal_keywords)
            if has_refusal and gate_cfg.refusal_cooldown_sec > 0.0:
                self._refusal_until[group_id] = cur + gate_cfg.refusal_cooldown_sec
            if self._is_estranged(target_user_id, affinity):
                p = self._config.affinity.estranged_avoid_direct_prob
                if p > 0.0 and self._rand() < p:
                    return "filtered_affinity_avoid"
            if not has_refusal:
                self._refusal_until.pop(group_id, None)
            return None

        static_block = self._check_static_initiation_block(group_id)
        if static_block is not None:
            return static_block
        effective_hourly_cap = self._effective_hourly_cap(group_id)
        if self.observe_group_refusal(group_id, batch, now=cur):
            return "filtered_refusal_cooldown"
        if cur < self._refusal_until.get(group_id, 0.0):
            return "filtered_refusal_cooldown"
        if self._is_estranged(target_user_id, affinity):
            return "filtered_affinity_avoid"
        if effective_kind != "initiation":
            return None
        if (
            gate_cfg.density_limit_enabled
            and self.density_factor(group_id, cur)[0] <= 0.0
        ):
            return "filtered_density_cap"
        if not self._shadow_backoff_only:
            backoff_until = self._backoff_until.get(group_id, 0.0)
            if gate_cfg.unanswered_backoff_threshold > 0 and cur < backoff_until:
                return "filtered_unanswered_backoff"
            if group_id in self._backoff_until and cur >= backoff_until:
                self._backoff_until.pop(group_id, None)
        ts_dq = self._proactive_timestamps[group_id]
        while ts_dq and (cur - ts_dq[0]) >= _HOUR_SECONDS:
            ts_dq.popleft()
        if len(ts_dq) >= effective_hourly_cap:
            return "filtered_hourly_cap"
        if gate_cfg.proactive_cooldown_sec > 0.0:
            last_pro = self._last_proactive_at.get(group_id)
            if (
                last_pro is not None
                and (cur - last_pro) < gate_cfg.proactive_cooldown_sec
            ):
                return "filtered_proactive_cooldown"
        if recent_share_hit:
            return "filtered_recent_share"
        return None

    async def _run_trigger_locked(
        self,
        state: _SessionState,
        decision: GateDecision,
    ) -> None:
        current_task = asyncio.current_task()
        state.generating = True
        if state.evaluating_task is current_task:
            state.evaluating_task = None
            state.notify_state_changed()
        try:
            await self._emit_decision(decision)
            if self._on_trigger is not None:
                try:
                    await self._on_trigger(decision)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "Unhandled exception in gate on_trigger callback "
                        "(session=%s, reason=%s)",
                        decision.session_key,
                        decision.reason,
                    )
        finally:
            state.generating = False
            state.notify_state_changed()
