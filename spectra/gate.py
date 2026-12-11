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
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

from spectra.affinity import AffinitySnapshot
from spectra.config import AppConfig
from spectra.jev import EffortLevel, JevClient, JevDecision
from spectra.messages import MessageRecord, MessageStore
from spectra.model_transport import model_call_scope
from spectra.napcat import InboundMessage

logger = logging.getLogger(__name__)

_HOUR_SECONDS = 3600.0
_REFUSAL_NEGATIONS: tuple[str, ...] = ("不要", "不用", "别")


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
        is_group_muted: Callable[[str], bool] | None = None,
        affinity_resolver: (
            Callable[[str], Awaitable[AffinitySnapshot] | AffinitySnapshot] | None
        ) = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rand_fn: Callable[[], float] = random.random,
    ) -> None:
        self._config = config
        self._message_store = message_store
        self._jev_client = (
            jev_client if jev_client is not None else JevClient(config.jev)
        )
        self._owns_jev_client = jev_client is None
        self._on_trigger = on_trigger
        self._on_decision = on_decision
        self._is_group_muted = is_group_muted
        self._affinity_resolver = affinity_resolver
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._rand = rand_fn

        self._sessions: dict[str, _SessionState] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._last_bot_reply_at: dict[str, float] = {}
        self._last_proactive_at: dict[str, float] = {}
        self._proactive_timestamps: dict[str, deque[float]] = defaultdict(deque)
        self._bot_reply_timestamps: dict[str, deque[float]] = defaultdict(deque)
        self._refusal_until: dict[str, float] = {}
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
            state.deadline = min(state.max_deadline, now + debounce_sec)
        else:
            assert state.max_deadline is not None
            state.deadline = min(state.max_deadline, now + debounce_sec)
        state.pending.append(msg)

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
        recent_messages = [
            (
                f"[{bot_name}(Bot)]: {rec.content}"
                if rec.role == "assistant"
                else f"[{rec.sender_name}]: {rec.content}"
            )
            for rec in recent_rows
        ]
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
        candidates = (
            [m for m in reversed(batch) if m.is_mentioned_bot]
            if batch_mentioned
            else list(reversed(batch))
        )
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

    def record_group_reply(
        self,
        group_id: str,
        *,
        is_proactive: bool,
        now: float | None = None,
    ) -> None:
        """Record a sent group reply in shared density/hourly/hot-window trackers."""
        done_now = self._clock() if now is None else now
        self._last_bot_reply_at[group_id] = done_now
        dq = self._bot_reply_timestamps[group_id]
        dq.append(done_now)
        window = self._config.gate.density_window_sec
        while dq and (done_now - dq[0]) >= window:
            dq.popleft()
        if is_proactive:
            self._last_proactive_at[group_id] = done_now
            self._proactive_timestamps[group_id].append(done_now)

    def get_group_rhythm(
        self, group_id: str, *, now: float | None = None
    ) -> dict[str, Any]:
        """Return lightweight group reply rhythm stats for Director Stage 3."""
        cur = self._clock() if now is None else now
        gate_cfg = self._config.gate
        dq = self._bot_reply_timestamps[group_id]
        window = gate_cfg.density_window_sec
        while dq and (cur - dq[0]) >= window:
            dq.popleft()
        pro_dq = self._proactive_timestamps[group_id]
        while pro_dq and (cur - pro_dq[0]) >= _HOUR_SECONDS:
            pro_dq.popleft()
        last_bot = self._last_bot_reply_at.get(group_id)
        return {
            "recent_replies_in_window": len(dq),
            "density_window_sec": int(window),
            "proactive_used_this_hour": len(pro_dq),
            "proactive_max_per_hour": gate_cfg.proactive_max_per_hour,
            "sec_since_last_reply": (
                max(0, int(cur - last_bot)) if last_bot is not None else None
            ),
        }

    def check_director_guardrails(
        self,
        group_id: str,
        batch: Sequence[InboundMessage],
        *,
        batch_mentioned: bool,
        target_user_id: str,
        affinity: AffinitySnapshot | None,
    ) -> str | None:
        """Enforce physical hard guardrails for a group Director batch."""
        gate_cfg = self._config.gate
        now = self._clock()
        if self._group_is_muted(group_id):
            return "filtered_group_muted"
        if batch_mentioned:
            has_refusal = _contains_refusal_keyword(batch, gate_cfg.refusal_keywords)
            if has_refusal and gate_cfg.refusal_cooldown_sec > 0.0:
                self._refusal_until[group_id] = now + gate_cfg.refusal_cooldown_sec
            if self._is_estranged(target_user_id, affinity):
                p = self._config.affinity.estranged_avoid_direct_prob
                if p > 0.0 and self._rand() < p:
                    return "filtered_affinity_avoid"
            if not has_refusal:
                self._refusal_until.pop(group_id, None)
            return None

        if gate_cfg.proactive_mode == "off":
            return "filtered_proactive_off"
        if (
            gate_cfg.active_reply.whitelist
            and group_id not in gate_cfg.active_reply.whitelist
        ):
            return "filtered_whitelist"
        last_bot = self._last_bot_reply_at.get(group_id)
        in_hot = (
            gate_cfg.hot_window_sec > 0.0
            and last_bot is not None
            and (now - last_bot) <= gate_cfg.hot_window_sec
        )
        if in_hot and _contains_refusal_keyword(batch, gate_cfg.refusal_keywords):
            if gate_cfg.refusal_cooldown_sec > 0.0:
                self._refusal_until[group_id] = now + gate_cfg.refusal_cooldown_sec
            return "filtered_refusal_cooldown"
        if now < self._refusal_until.get(group_id, 0.0):
            return "filtered_refusal_cooldown"
        if self._is_estranged(target_user_id, affinity):
            return "filtered_affinity_avoid"
        if (
            gate_cfg.density_limit_enabled
            and self.density_factor(group_id, now)[0] <= 0.0
        ):
            return "filtered_density_cap"
        ts_dq = self._proactive_timestamps[group_id]
        while ts_dq and (now - ts_dq[0]) >= _HOUR_SECONDS:
            ts_dq.popleft()
        return (
            "filtered_hourly_cap"
            if len(ts_dq) >= gate_cfg.proactive_max_per_hour
            else None
        )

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
