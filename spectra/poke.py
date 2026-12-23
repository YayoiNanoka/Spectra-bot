"""Bidirectional QQ poke handling, mutual-poke loop guard, and outbound tool."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import random
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from typing import Any

from spectra.affinity import AffinitySnapshot
from spectra.config import AffinityConfig, PokeConfig, call_adapter_is_dry_run
from spectra.gate import EntryGate
from spectra.llm import ToolSpec
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, InboundPokeEvent, NapCatAdapter

logger = logging.getLogger(__name__)

POKE_INBOUND_ACTION_TEXT = "[动作: 拍了拍你]"
POKE_REVERSE_ACTION_TEXT = "[动作: 顺手回拍了一下]"
POKE_OUTBOUND_ACTION_TEXT = "[动作: 拍了拍对方]"


def _chat_key(group_id: str | None, user_id: str) -> str:
    if group_id is not None:
        return f"group:{group_id}"
    return f"private:{user_id}"


class PokeManager:
    """Manages inbound QQ pokes, reverse-poke rolls, cooldowns, and loop guard.

    Args:
        config: :class:`spectra.config.PokeConfig` instance.
        bot_name: Display name persisted for assistant action rows.
        clock_fn: Injectable monotonic clock in seconds.
        rand_fn: Injectable uniform ``[0.0, 1.0)`` RNG for reverse-poke rolls.
    """

    def __init__(
        self,
        config: PokeConfig,
        *,
        bot_name: str = "Spectra",
        affinity_config: AffinityConfig | None = None,
        affinity_resolver: (
            Callable[[str], Awaitable[AffinitySnapshot] | AffinitySnapshot] | None
        ) = None,
        is_owner_fn: Callable[[str], bool] | None = None,
        is_sleep_blocked: Callable[[str | None, str], bool] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        rand_fn: Callable[[], float] = random.random,
    ) -> None:
        self._config = config
        self._bot_name = bot_name
        self._affinity_config = affinity_config
        self._affinity_resolver = affinity_resolver
        self._is_owner_fn = is_owner_fn
        self._is_sleep_blocked = is_sleep_blocked
        self._clock = clock_fn
        self._rand = rand_fn
        self._outbound_trace: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._inbound_last: dict[tuple[str, str], float] = {}

    async def _resolve_affinity(self, user_id: str) -> AffinitySnapshot | None:
        if self._affinity_resolver is None:
            return None
        if self._affinity_config is not None and not self._affinity_config.enabled:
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
                "Failed to resolve affinity for user %s in PokeManager.",
                user_id,
                exc_info=True,
            )
            return None

    def _prune_trace(self, key: tuple[str, str], now: float) -> deque[float]:
        dq = self._outbound_trace[key]
        ttl = self._config.trace_ttl_sec
        while dq and (now - dq[0]) >= ttl:
            dq.popleft()
        return dq

    def record_outbound_poke(
        self,
        group_id: str | None,
        target_uid: str,
        now: float | None = None,
    ) -> None:
        """Record an outbound poke sent to ``target_uid`` for loop detection."""
        ts = self._clock() if now is None else now
        uid = str(target_uid).strip()
        if not uid:
            return
        key = (_chat_key(group_id, uid), uid)
        dq = self._prune_trace(key, ts)
        dq.append(ts)

    async def handle_inbound_poke(
        self,
        event: InboundPokeEvent,
        *,
        adapter: NapCatAdapter,
        message_store: MessageStore,
        gate: EntryGate | None,
        submit_fn: Callable[[InboundMessage], Awaitable[None]] | None = None,
        details_out: dict[str, Any] | None = None,
    ) -> str:
        """Handle an inbound OneBot v11 poke notice.

        Returns one of: ``"disabled"``, ``"not_bot"``, ``"loop_guarded"``,
        ``"cooldown"``, ``"reversed"``, ``"send_failed"``,
        ``"dispatched_to_gate"``, or ``"ignored"``.
        """
        if not self._config.enabled:
            return "disabled"
        if event.target_id != event.self_id or event.user_id == event.self_id:
            return "not_bot"
        if self._is_sleep_blocked is not None and self._is_sleep_blocked(
            event.group_id, event.user_id
        ):
            return "filtered_sleep"

        now = self._clock()
        key = (_chat_key(event.group_id, event.user_id), event.user_id)
        trace = self._prune_trace(key, now)
        if len(trace) >= self._config.max_mutual_pokes:
            return "loop_guarded"

        last_ts = self._inbound_last.get(key)
        if last_ts is not None and (now - last_ts) < self._config.inbound_cooldown_sec:
            return "cooldown"
        self._inbound_last[key] = now

        cached_name = adapter.get_cached_member_name(event.group_id, event.user_id)
        sender_name = cached_name or event.user_id

        prob = self._config.reverse_poke_probability
        affinity = await self._resolve_affinity(event.user_id)
        if affinity is not None:
            is_locked_owner = bool(
                affinity.locked
                and self._is_owner_fn is not None
                and self._is_owner_fn(event.user_id)
            )
            if affinity.tier == "estranged" and not is_locked_owner:
                if details_out is not None:
                    details_out["sender_name"] = sender_name
                return "filtered_affinity_avoid"
            mult_map = (
                self._affinity_config.poke_reverse_multipliers
                if self._affinity_config is not None
                else AffinityConfig().poke_reverse_multipliers
            )
            mult = float(mult_map.get(affinity.tier, 1.0))
            prob = min(0.9, max(0.0, prob * max(0.0, mult)))
        if prob > 0.0 and self._rand() < prob:
            sent = await adapter.send_poke(
                user_id=event.user_id,
                group_id=event.group_id,
                self_id=event.self_id,
            )
            if not sent:
                return "send_failed"
            self.record_outbound_poke(event.group_id, event.user_id, now=now)
            inbound_db_id = await message_store.append_message(
                group_id=event.group_id,
                user_id=event.user_id,
                sender_name=sender_name,
                role="user",
                content=POKE_INBOUND_ACTION_TEXT,
                created_at=event.timestamp,
            )
            assistant_uid = (
                event.self_id if event.group_id is not None else event.user_id
            )
            is_dry_run = call_adapter_is_dry_run(
                adapter,
                None,
                event.group_id,
                user_id=None if event.group_id is not None else event.user_id,
            )
            reply_db_id = await message_store.append_message(
                group_id=event.group_id,
                user_id=assistant_uid,
                sender_name=self._bot_name,
                role="assistant",
                content=POKE_REVERSE_ACTION_TEXT,
                created_at=event.timestamp,
                is_dry_run=is_dry_run,
            )
            if details_out is not None:
                details_out.update(
                    {
                        "inbound_db_id": inbound_db_id,
                        "reply_db_id": reply_db_id,
                        "sender_name": sender_name,
                    }
                )
            return "reversed"

        submit_target = submit_fn or (gate.submit if gate is not None else None)
        if not self._config.llm_reply_on_poke or submit_target is None:
            return "ignored"

        db_id = await message_store.append_message(
            group_id=event.group_id,
            user_id=event.user_id,
            sender_name=sender_name,
            role="user",
            content=POKE_INBOUND_ACTION_TEXT,
            created_at=event.timestamp,
        )
        inbound = InboundMessage(
            db_id=db_id,
            message_id="",
            self_id=event.self_id,
            group_id=event.group_id,
            user_id=event.user_id,
            sender_name=sender_name,
            content=POKE_INBOUND_ACTION_TEXT,
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=event.timestamp,
        )
        await submit_target(inbound)
        return "dispatched_to_gate"


def build_send_poke_tool(
    poke_manager: PokeManager,
    *,
    adapter: NapCatAdapter,
    group_id: str | None,
    user_id: str,
    self_id: str | None = None,
    on_sent: Callable[[str], None] | None = None,
) -> ToolSpec:
    """Build a per-turn ``send_poke`` :class:`ToolSpec` capped at 1 poke/turn."""
    used = False
    default_user_id = str(user_id).strip()

    async def _send_poke(user_id: Any = "", **_ignored: Any) -> str:
        nonlocal used
        if used:
            return json.dumps(
                {"ok": False, "error": "本轮已经拍过一次了，请勿重复拍一拍。"},
                ensure_ascii=False,
            )
        target = str(user_id or "").strip() or default_user_id
        if not target:
            return json.dumps(
                {"ok": False, "error": "缺少目标用户 QQ 号。"},
                ensure_ascii=False,
            )
        sent = await adapter.send_poke(
            user_id=target,
            group_id=group_id,
            self_id=self_id,
        )
        if not sent:
            return json.dumps(
                {"ok": False, "target_user_id": target, "error": "拍一拍发送失败。"},
                ensure_ascii=False,
            )
        used = True
        poke_manager.record_outbound_poke(group_id, target)
        if on_sent is not None:
            on_sent(target)
        return json.dumps(
            {"ok": True, "target_user_id": target},
            ensure_ascii=False,
        )

    return ToolSpec(
        name="send_poke",
        description=(
            "主动在当前群聊或私聊中拍一拍指定用户"
            "（省略 user_id 时默认拍当前对话用户，每轮最多调用 1 次）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "user_id": {
                    "type": "string",
                    "description": (
                        "可选，要拍一拍的目标用户 QQ 号；留空则拍当前发言用户。"
                    ),
                }
            },
            "required": [],
        },
        handler=_send_poke,
    )
