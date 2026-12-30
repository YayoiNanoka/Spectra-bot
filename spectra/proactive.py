"""Proactive private chat check-in scheduler backed by SQLite state."""

from __future__ import annotations

import asyncio
import inspect
import logging
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import aiosqlite

from spectra.affinity import (
    AffinitySnapshot,
    resolve_user_affinity,
    tier_min_score,
)
from spectra.config import (
    DEFAULT_PROACTIVE_TURN_PROMPT,
    DEFAULT_STICKER_USAGE_PROMPT,
    AppConfig,
    call_adapter_is_dry_run,
    render_bot_identity_placeholders,
)
from spectra.db import Database
from spectra.diary import (
    DiaryStore,
    build_read_diary_tool,
    diary_date_for_dt,
)
from spectra.jev import JevClient
from spectra.llm import LLMClient, ToolSpec
from spectra.memory import MemoryStore, build_recall_memory_tool
from spectra.messages import MessageStore, render_assistant_history
from spectra.model_transport import (
    collect_config_secrets,
    model_call_scope,
    sanitize_error_body,
)
from spectra.napcat import (
    NapCatAdapter,
    OutboundSticker,
    sanitize_outbound_reply_text,
    send_reply_with_result,
)
from spectra.owner_channel import OwnerChannel, OwnerOutboundMessage
from spectra.owner_identity import resolve_owner_identity
from spectra.personas import PersonaStore
from spectra.poke import (
    POKE_OUTBOUND_ACTION_TEXT,
    PokeManager,
    build_send_poke_tool,
)
from spectra.prompts import DEFAULT_SPEAKER_SYSTEM_PROMPT
from spectra.sanitizer import clean_assistant_text, normalize_literal_newlines
from spectra.sessions import SessionStore
from spectra.stickers import (
    StickerRecord,
    StickerStore,
    extract_sticker_queries,
    load_sticker_base64_uri,
)
from spectra.trace import (
    TraceEntry,
    TraceLogger,
    TracePayloadStore,
    compute_cache_hit_rate,
    extract_tool_steps,
    new_trace_id,
)

logger = logging.getLogger(__name__)

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS proactive_state (
        user_id TEXT PRIMARY KEY,
        unanswered_count INTEGER NOT NULL DEFAULT 0,
        last_user_msg_at INTEGER NOT NULL DEFAULT 0,
        last_proactive_at INTEGER NOT NULL DEFAULT 0,
        next_trigger_at INTEGER NOT NULL DEFAULT 0,
        updated_at INTEGER NOT NULL DEFAULT 0
    );
    """,
)

_STATE_COLUMNS = (
    "user_id, unanswered_count, last_user_msg_at, "
    "last_proactive_at, next_trigger_at, updated_at"
)


@dataclass(slots=True, frozen=True)
class ProactiveStateRecord:
    """Immutable row from the ``proactive_state`` table."""

    user_id: str
    unanswered_count: int
    last_user_msg_at: int
    last_proactive_at: int
    next_trigger_at: int
    updated_at: int


def _row_to_state(row: aiosqlite.Row) -> ProactiveStateRecord:
    return ProactiveStateRecord(
        user_id=str(row["user_id"]),
        unanswered_count=int(row["unanswered_count"]),
        last_user_msg_at=int(row["last_user_msg_at"]),
        last_proactive_at=int(row["last_proactive_at"]),
        next_trigger_at=int(row["next_trigger_at"]),
        updated_at=int(row["updated_at"]),
    )


def _merge_tools(
    primary: Sequence[ToolSpec],
    secondary: Sequence[ToolSpec],
) -> tuple[ToolSpec, ...]:
    merged: list[ToolSpec] = []
    seen: set[str] = set()
    for spec in (*primary, *secondary):
        if spec.name in seen:
            continue
        seen.add(spec.name)
        merged.append(spec)
    return tuple(merged)


def is_in_quiet_hours(dt: datetime, start_hour: int, end_hour: int) -> bool:
    """Return whether ``dt`` falls inside ``[start_hour, end_hour)`` local hours.

    When ``start_hour == end_hour``, quiet hours are disabled (returns ``False``).
    Supports overnight ranges where ``start_hour > end_hour`` (e.g. ``23`` to ``8``).
    """
    if start_hour == end_hour:
        return False
    if start_hour < end_hour:
        return start_hour <= dt.hour < end_hour
    return dt.hour >= start_hour or dt.hour < end_hour


class ProactiveChatScheduler:
    """Periodic scheduler that initiates natural private chat check-ins."""

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        *,
        message_store: MessageStore,
        session_store: SessionStore,
        persona_store: PersonaStore,
        llm_client: LLMClient,
        llm_client_resolver: (
            Callable[[str], tuple[str, LLMClient] | LLMClient] | None
        ) = None,
        adapter: NapCatAdapter | None = None,
        owner_channel: OwnerChannel | None = None,
        memory_store: MemoryStore | None = None,
        sticker_store: StickerStore | None = None,
        jev_client: JevClient | None = None,
        poke_manager: PokeManager | None = None,
        diary_store: DiaryStore | None = None,
        trace_logger: TraceLogger | None = None,
        trace_payload_store: TracePayloadStore | None = None,
        affinity_resolver: (
            Callable[[str], Awaitable[AffinitySnapshot] | AffinitySnapshot] | None
        ) = None,
        session_lock_getter: Callable[[str], asyncio.Lock] | None = None,
        consolidator_enqueue: Callable[[Any], Any] | None = None,
        tools: Sequence[ToolSpec] = (),
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        wall_clock_fn: Callable[[], float] = time.time,
        rand_fn: Callable[[], float] = random.random,
    ) -> None:
        self._db = db
        self._config = config
        self._message_store = message_store
        self._session_store = session_store
        self._persona_store = persona_store
        self._llm_client = llm_client
        self._llm_client_resolver = llm_client_resolver
        self._adapter = adapter
        self._owner_channel = owner_channel
        self._memory_store = memory_store
        self._sticker_store = sticker_store
        self._jev_client = jev_client
        self._poke_manager = poke_manager
        self._diary_store = diary_store
        self._trace_logger = trace_logger
        self._trace_payload_store = trace_payload_store
        self._affinity_resolver = affinity_resolver
        self._session_lock_getter = session_lock_getter
        self._consolidator_enqueue = consolidator_enqueue
        self._tools: tuple[ToolSpec, ...] = _merge_tools(tools, ())
        self._sleep_fn = sleep_fn
        self._wall_clock_fn = wall_clock_fn
        self._rand_fn = rand_fn
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    async def init(self) -> None:
        """Apply schema migrations for the ``proactive_state`` table."""
        await self._db.migrate("proactive", _MIGRATIONS)

    def resolve_target_users(self) -> list[str]:
        """Return deduplicated proactive target QQ IDs excluding ignored users."""
        ignored = {
            str(uid).strip() for uid in self._config.access.ignored_users if str(uid)
        }
        targets: list[str] = []
        seen: set[str] = set()

        def _add(raw_uid: str) -> None:
            uid = str(raw_uid).strip()
            if uid and uid not in ignored and uid not in seen:
                seen.add(uid)
                targets.append(uid)

        if self._config.proactive.include_owner:
            _add(self._config.access.owner_qq)
        for raw_uid in self._config.proactive.target_users:
            _add(raw_uid)
        return targets

    async def _resolve_affinity(self, user_id: str) -> AffinitySnapshot | None:
        if not self._config.affinity.enabled:
            return None
        try:
            if self._affinity_resolver is not None:
                res = self._affinity_resolver(user_id)
                if inspect.isawaitable(res):
                    res = await res
                return res
            if self._memory_store is not None:
                return await resolve_user_affinity(
                    user_id,
                    memory_store=self._memory_store,
                    access_config=self._config.access,
                    affinity_config=self._config.affinity,
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Failed to resolve affinity for user %s in ProactiveChatScheduler.",
                user_id,
                exc_info=True,
            )
        return None

    async def resolve_target_users_async(self) -> list[str]:
        """Return target users including optional affinity-based auto-includes."""
        targets = self.resolve_target_users()
        seen = set(targets)
        aff_cfg = self._config.affinity
        if not aff_cfg.enabled or self._memory_store is None:
            return targets
        min_score = tier_min_score(aff_cfg.proactive_auto_include_min_tier)
        if min_score is None:
            return targets
        candidates = await self._memory_store.list_user_ids_by_min_affinity(
            min_score, default_score=aff_cfg.default_score
        )
        for raw_uid in candidates:
            uid = str(raw_uid).strip()
            if not uid or uid in seen:
                continue
            if not self._config.access.is_allowed(
                group_id=None,
                user_id=uid,
                self_id="",
            ):
                continue
            seen.add(uid)
            targets.append(uid)
        return targets

    def _sample_interval_sec(self, *, multiplier: float = 1.0) -> int:
        mult = max(0.0, float(multiplier))
        raw_low = int(
            round(int(self._config.proactive.min_interval_minutes) * 60 * mult)
        )
        raw_high = int(
            round(int(self._config.proactive.max_interval_minutes) * 60 * mult)
        )
        low = max(5 * 60, raw_low)
        high = max(low, raw_high)
        if high <= low:
            return low
        roll = min(max(float(self._rand_fn()), 0.0), 1.0)
        return low + int(roll * (high - low))

    async def get_state(self, user_id: str) -> ProactiveStateRecord | None:
        """Fetch persisted proactive scheduling state for ``user_id``."""
        uid = str(user_id).strip()
        if not uid:
            return None
        row = await self._db.fetchone(
            f"SELECT {_STATE_COLUMNS} FROM proactive_state WHERE user_id = ?",
            (uid,),
        )
        return _row_to_state(row) if row is not None else None

    async def record_user_activity(
        self,
        user_id: str,
        *,
        now_ts: int | None = None,
    ) -> None:
        """Reset unanswered counter and reschedule after an inbound private message."""
        uid = str(user_id).strip()
        if not uid:
            return
        ts = int(self._wall_clock_fn()) if now_ts is None else int(now_ts)
        mult = 1.0
        affinity = await self._resolve_affinity(uid)
        if affinity is not None:
            raw_mult = float(
                self._config.affinity.proactive_interval_multipliers.get(
                    affinity.tier, 1.0
                )
            )
            if raw_mult > 0.0:
                mult = raw_mult
        next_trigger = ts + self._sample_interval_sec(multiplier=mult)
        await self._db.execute(
            """
            INSERT INTO proactive_state (
                user_id, unanswered_count, last_user_msg_at,
                last_proactive_at, next_trigger_at, updated_at
            )
            VALUES (?, 0, ?, 0, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                unanswered_count = 0,
                last_user_msg_at = MAX(last_user_msg_at, excluded.last_user_msg_at),
                next_trigger_at = excluded.next_trigger_at,
                updated_at = excluded.updated_at
            """,
            (uid, ts, next_trigger, ts),
        )

    async def _init_cold_state(
        self,
        uid: str,
        *,
        existing: ProactiveStateRecord | None,
        now_ts: int,
        interval_multiplier: float = 1.0,
    ) -> None:
        last_user_ts = existing.last_user_msg_at if existing is not None else 0
        if last_user_ts <= 0:
            recent = await self._message_store.get_private_messages(uid, limit=20)
            user_times = [r.created_at for r in recent if r.role == "user"]
            if user_times:
                last_user_ts = max(user_times)
        next_trigger = now_ts + self._sample_interval_sec(
            multiplier=interval_multiplier
        )
        if existing is None:
            await self._db.execute(
                """
                INSERT INTO proactive_state (
                    user_id, unanswered_count, last_user_msg_at,
                    last_proactive_at, next_trigger_at, updated_at
                )
                VALUES (?, 0, ?, 0, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    last_user_msg_at = MAX(last_user_msg_at, excluded.last_user_msg_at),
                    next_trigger_at = excluded.next_trigger_at,
                    updated_at = excluded.updated_at
                """,
                (uid, last_user_ts, next_trigger, now_ts),
            )
        else:
            await self._db.execute(
                """
                UPDATE proactive_state
                SET last_user_msg_at = MAX(last_user_msg_at, ?),
                    next_trigger_at = ?,
                    updated_at = ?
                WHERE user_id = ?
                """,
                (last_user_ts, next_trigger, now_ts, uid),
            )

    async def _reschedule(
        self,
        uid: str,
        *,
        now_ts: int,
        interval_multiplier: float = 1.0,
    ) -> None:
        next_trigger = now_ts + self._sample_interval_sec(
            multiplier=interval_multiplier
        )
        await self._db.execute(
            """
            UPDATE proactive_state
            SET next_trigger_at = ?, updated_at = ?
            WHERE user_id = ?
            """,
            (next_trigger, now_ts, uid),
        )

    async def _record_proactive_sent(
        self,
        uid: str,
        *,
        next_unanswered: int,
        now_ts: int,
        interval_multiplier: float = 1.0,
    ) -> None:
        next_trigger = now_ts + self._sample_interval_sec(
            multiplier=interval_multiplier
        )
        await self._db.execute(
            """
            UPDATE proactive_state
            SET unanswered_count = ?,
                last_proactive_at = ?,
                next_trigger_at = ?,
                updated_at = ?
            WHERE user_id = ?
            """,
            (next_unanswered, now_ts, next_trigger, now_ts, uid),
        )

    async def run_once(self, *, now_ts: int | None = None) -> list[str]:
        """Run one scheduling pass across all configured proactive target users."""
        if not self._config.proactive.enabled or (
            self._adapter is None and self._owner_channel is None
        ):
            return []

        ts = int(self._wall_clock_fn()) if now_ts is None else int(now_ts)
        tz = ZoneInfo(self._config.session.timezone)
        local_dt = datetime.fromtimestamp(ts, tz=tz)
        if is_in_quiet_hours(
            local_dt,
            self._config.proactive.quiet_hours_start,
            self._config.proactive.quiet_hours_end,
        ):
            return []
        if self._config.sleep.is_in_sleep_window(local_dt):
            return []

        triggered_users: list[str] = []
        min_idle_sec = self._config.proactive.idle_before_trigger_minutes * 60
        max_unanswered = self._config.proactive.max_unanswered

        for uid in await self.resolve_target_users_async():
            affinity = await self._resolve_affinity(uid)
            interval_mult = 1.0
            if affinity is not None:
                interval_mult = float(
                    self._config.affinity.proactive_interval_multipliers.get(
                        affinity.tier, 1.0
                    )
                )
                if affinity.tier == "estranged" or interval_mult <= 0.0:
                    continue
            async with self._lock:
                state = await self.get_state(uid)
                if state is None or state.next_trigger_at <= 0:
                    await self._init_cold_state(
                        uid,
                        existing=state,
                        now_ts=ts,
                        interval_multiplier=interval_mult,
                    )
                    continue
                if state.unanswered_count >= max_unanswered:
                    continue
                if (
                    state.last_user_msg_at > 0
                    and (ts - state.last_user_msg_at) < min_idle_sec
                ):
                    continue
                if ts < state.next_trigger_at:
                    continue

                session_key = f"private:{uid}"
                session_lock = (
                    self._session_lock_getter(session_key)
                    if self._session_lock_getter is not None
                    else None
                )
                if session_lock is not None:
                    await session_lock.acquire()
                try:
                    fresh = await self.get_state(uid)
                    if (
                        fresh is None
                        or fresh.last_user_msg_at > state.last_user_msg_at
                        or fresh.unanswered_count >= max_unanswered
                        or (
                            fresh.last_user_msg_at > 0
                            and (ts - fresh.last_user_msg_at) < min_idle_sec
                        )
                    ):
                        continue
                    try:
                        sent = await self._trigger_for_user(
                            uid,
                            state=fresh,
                            now_ts=ts,
                            local_dt=local_dt,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception(
                            "Proactive private check-in failed for user %s.",
                            uid,
                        )
                        await self._reschedule(
                            uid, now_ts=ts, interval_multiplier=interval_mult
                        )
                        continue

                    if sent:
                        await self._record_proactive_sent(
                            uid,
                            next_unanswered=fresh.unanswered_count + 1,
                            now_ts=ts,
                            interval_multiplier=interval_mult,
                        )
                        triggered_users.append(uid)
                    else:
                        post_state = await self.get_state(uid)
                        if (
                            post_state is None
                            or post_state.last_user_msg_at <= fresh.last_user_msg_at
                        ):
                            await self._reschedule(
                                uid, now_ts=ts, interval_multiplier=interval_mult
                            )
                finally:
                    if session_lock is not None:
                        session_lock.release()

        return triggered_users

    async def _trigger_for_user(
        self,
        uid: str,
        *,
        state: ProactiveStateRecord,
        now_ts: int,
        local_dt: datetime,
    ) -> bool:
        return await self._trigger_for_user_body(
            uid,
            state=state,
            now_ts=now_ts,
            local_dt=local_dt,
        )

    async def _trigger_for_user_body(
        self,
        uid: str,
        *,
        state: ProactiveStateRecord,
        now_ts: int,
        local_dt: datetime,
    ) -> bool:
        is_owner = self._config.access.is_owner(uid)
        use_owner_channel = is_owner and self._owner_channel is not None
        if not use_owner_channel and self._adapter is None:
            return False
        resolved_trace_id = new_trace_id()
        session_key = f"private:{uid}"
        persona = await self._persona_store.resolve_effective_persona(
            group_id=None,
            user_id=uid,
            default_persona_id=self._config.session.default_persona_id,
        )
        with model_call_scope(
            trace_id=resolved_trace_id,
            session_key=session_key,
            persona_id=persona.persona_id,
        ):
            return await self._trigger_for_user_with_persona(
                uid,
                state=state,
                now_ts=now_ts,
                local_dt=local_dt,
                session_key=session_key,
                persona=persona,
                is_owner=is_owner,
                use_owner_channel=use_owner_channel,
                trace_id=resolved_trace_id,
            )

    async def _trigger_for_user_with_persona(
        self,
        uid: str,
        *,
        state: ProactiveStateRecord,
        now_ts: int,
        local_dt: datetime,
        session_key: str,
        persona: Any,
        is_owner: bool,
        use_owner_channel: bool,
        trace_id: str,
    ) -> bool:
        effective_system_prompt = render_bot_identity_placeholders(
            persona.system_prompt,
            bot_name=self._config.napcat.bot_name,
            bot_aliases=self._config.napcat.bot_aliases,
        )
        prompt_loader = getattr(self._persona_store, "prompt_loader", None)
        raw_speaker_sys = (
            prompt_loader.load_speaker_system_prompt()
            if prompt_loader is not None
            and hasattr(prompt_loader, "load_speaker_system_prompt")
            else DEFAULT_SPEAKER_SYSTEM_PROMPT
        )
        speaker_sys_prompt = render_bot_identity_placeholders(
            raw_speaker_sys,
            bot_name=self._config.napcat.bot_name,
            bot_aliases=self._config.napcat.bot_aliases,
        ).strip()
        if speaker_sys_prompt:
            effective_system_prompt = (
                f"{effective_system_prompt}\n\n{speaker_sys_prompt}"
                if effective_system_prompt
                else speaker_sys_prompt
            )
        if (
            self._config.stickers.enabled
            and self._config.stickers.inject_system_prompt
            and self._sticker_store is not None
            and await self._sticker_store.has_enabled_stickers(
                group_id=None,
                user_id=uid,
            )
        ):
            usage_prompt = (
                self._config.stickers.prompts.usage_system_prompt.strip()
                or DEFAULT_STICKER_USAGE_PROMPT
            )
            effective_system_prompt = (
                f"{effective_system_prompt}\n\n{usage_prompt}"
                if effective_system_prompt
                else usage_prompt
            )

        if self._config.memory.enabled and self._memory_store is not None:
            session = await self._session_store.get_or_create(session_key, now=now_ts)
            if not session.profile_snapshot.strip():
                excluded_names = (
                    self._config.napcat.bot_name,
                    *self._config.napcat.bot_aliases,
                )
                owner_name = ""
                owner_aliases: tuple[str, ...] = ()
                if is_owner:
                    resolved_owner = await resolve_owner_identity(
                        self._config.access,
                        adapter=self._adapter,
                        db=self._db,
                        excluded_names=excluded_names,
                    )
                    owner_name = resolved_owner.display_name
                    owner_aliases = resolved_owner.aliases
                rendered_profile = (
                    await self._memory_store.render_private_profile(
                        uid,
                        excluded_aliases=excluded_names,
                        is_owner=is_owner,
                        owner_name=owner_name,
                        owner_aliases=owner_aliases,
                    )
                ).strip()
                if rendered_profile:
                    effective_system_prompt = (
                        f"{effective_system_prompt}\n\n{rendered_profile}"
                        if effective_system_prompt
                        else rendered_profile
                    )

        if (
            self._config.diary.enabled
            and self._config.diary.inject_fuzzy_impression
            and self._diary_store is not None
        ):
            today_date = diary_date_for_dt(
                local_dt,
                self._config.diary.settle_hour,
                self._config.diary.settle_minute,
            )
            impression = await self._diary_store.render_fuzzy_impression(
                group_id=None,
                is_owner=is_owner,
                today_date=today_date,
            )
            if impression:
                effective_system_prompt = (
                    f"{effective_system_prompt}\n\n{impression}"
                    if effective_system_prompt
                    else impression
                )

        dry_run = call_adapter_is_dry_run(
            self._adapter,
            self._config,
            None,
            user_id=uid,
        )
        owner_qq = self._config.access.owner_qq.strip()
        owner_ids = frozenset({owner_qq}) if owner_qq else frozenset()
        context_messages = await self._session_store.build_context(
            session_key=session_key,
            group_id=None,
            user_id=uid,
            system_prompt=effective_system_prompt,
            begin_dialogs=persona.begin_dialogs,
            now=now_ts,
            include_dry_run=dry_run,
            owner_ids=owner_ids,
        )

        tz_label = local_dt.strftime("%Z") or self._config.session.timezone
        now_str = f"{local_dt.strftime('%Y-%m-%d %H:%M')} ({tz_label})"
        template = (
            self._config.proactive.prompts.proactive_turn_prompt.strip()
            or DEFAULT_PROACTIVE_TURN_PROMPT
        )
        try:
            rendered_prompt = template.format(
                now_str=now_str,
                unanswered_count=state.unanswered_count,
                max_unanswered=self._config.proactive.max_unanswered,
            )
        except (KeyError, ValueError):
            rendered_prompt = DEFAULT_PROACTIVE_TURN_PROMPT.format(
                now_str=now_str,
                unanswered_count=state.unanswered_count,
                max_unanswered=self._config.proactive.max_unanswered,
            )
        stripped_prompt = rendered_prompt.lstrip()
        if not (
            stripped_prompt.startswith("<system-reminder>")
            or stripped_prompt.startswith("<system_reminder>")
        ):
            rendered_prompt = (
                f"<system-reminder>\n{rendered_prompt}\n</system-reminder>"
            )

        if context_messages and context_messages[-1].get("role") == "user":
            base_text = str(context_messages[-1].get("content") or "")
            context_messages[-1] = {
                **context_messages[-1],
                "content": f"{base_text}\n\n{rendered_prompt}",
            }
        else:
            context_messages.append({"role": "user", "content": rendered_prompt})

        turn_tools = self._tools
        poke_sent_targets: list[str] = []
        if (
            self._config.poke.enabled
            and self._config.poke.enable_send_poke_tool
            and self._poke_manager is not None
            and self._adapter is not None
        ):
            poke_tool = build_send_poke_tool(
                self._poke_manager,
                adapter=self._adapter,
                group_id=None,
                user_id=uid,
                on_sent=poke_sent_targets.append,
            )
            turn_tools = _merge_tools(turn_tools, (poke_tool,))
        if (
            self._config.diary.enabled
            and self._config.diary.enable_read_diary_tool
            and self._diary_store is not None
        ):
            diary_tool = build_read_diary_tool(
                self._diary_store,
                group_id=None,
                is_owner=is_owner,
            )
            turn_tools = _merge_tools(turn_tools, (diary_tool,))
        if self._config.memory.enabled and self._memory_store is not None:
            recall_tool = build_recall_memory_tool(
                self._memory_store,
                group_id=None,
                user_id=uid,
                active_speaker_ids=(uid,),
            )
            turn_tools = _merge_tools(turn_tools, (recall_tool,))

        started = time.monotonic()
        context_snapshot = list(context_messages)
        llm_started = time.monotonic()
        speaker_client = self._llm_client
        model_preset_id = "default"
        if self._llm_client_resolver is not None:
            resolved_client = self._llm_client_resolver(session_key)
            if isinstance(resolved_client, tuple) and len(resolved_client) == 2:
                model_preset_id, speaker_client = resolved_client
            else:
                speaker_client = resolved_client  # type: ignore[assignment]
        proactive_llm_model = (
            speaker_client.config.model
            if hasattr(speaker_client, "config")
            and getattr(speaker_client, "config", None) is not None
            else self._config.llm.model
        )
        llm_latency_ms = 0.0
        result_steps = 0
        input_other_tokens = 0
        input_cached_tokens = 0
        output_tokens = 0
        tool_steps: list[dict[str, Any]] = []
        tool_names: list[str] = []
        raw_reply = ""
        reply_text = ""
        sticker_queries: list[str] = []
        resolved_stickers: list[StickerRecord] = []
        outbound_stickers: list[OutboundSticker] = []
        sticker_load_failed_ids: list[int] = []
        sent_sticker_ids: list[int] = []
        failed_sticker_ids: list[int] = []
        sticker_debug: list[dict[str, Any]] = []
        trace_written = False

        async def _write_proactive_trace(
            *,
            reply_sent_flag: bool,
            msg_db_id: int | None,
            error_text: str = "",
        ) -> None:
            nonlocal trace_written
            trace_written = True
            safe_error = (
                sanitize_error_body(
                    error_text,
                    secrets=collect_config_secrets(self._config, speaker_client),
                    max_len=500,
                )
                if error_text
                else ""
            )
            if self._trace_logger is None and self._trace_payload_store is None:
                return
            capture = bool(
                self._config.trace.capture_payloads
                and self._trace_payload_store is not None
            )
            entry = TraceEntry(
                timestamp=datetime.fromtimestamp(now_ts, tz=ZoneInfo("UTC")).isoformat(
                    timespec="milliseconds"
                ),
                session_key=session_key,
                group_id=None,
                user_id=uid,
                batch_size=0,
                batch_db_ids=[],
                batch_mentioned=False,
                should_reply=True,
                shadow=False,
                reason="proactive_checkin",
                effort="default",
                decision_latency_ms=0.0,
                llm_model=proactive_llm_model,
                steps=result_steps,
                tool_calls=tool_names,
                input_other_tokens=input_other_tokens,
                input_cached_tokens=input_cached_tokens,
                output_tokens=output_tokens,
                reply_chars=len(reply_text),
                reply_sent=reply_sent_flag,
                llm_latency_ms=round(llm_latency_ms, 3),
                total_latency_ms=round(
                    max(0.0, (time.monotonic() - started) * 1000.0), 3
                ),
                error=safe_error,
                dry_run=dry_run,
                trace_id=trace_id,
                reply_db_id=msg_db_id,
                persona_id=persona.persona_id,
                has_payload=capture,
                source="proactive",
            )
            if self._trace_logger is not None:
                await self._trace_logger.write(entry)
            if capture and self._trace_payload_store is not None:
                payload = {
                    "gate": {
                        "source": "proactive",
                        "reason": "proactive_checkin",
                        "unanswered_count": state.unanswered_count,
                    },
                    "context": {
                        "persona_id": persona.persona_id,
                        "llm_input_messages": context_snapshot,
                    },
                    "llm": {
                        "model": proactive_llm_model,
                        "model_preset_id": model_preset_id,
                        "effort": "default",
                        "steps": result_steps,
                        "llm_latency_ms": round(llm_latency_ms, 3),
                        "input_other_tokens": input_other_tokens,
                        "input_cached_tokens": input_cached_tokens,
                        "output_tokens": output_tokens,
                        "cache_hit_rate": compute_cache_hit_rate(
                            input_other_tokens, input_cached_tokens
                        ),
                        "tool_steps": tool_steps,
                        "raw_reply": raw_reply,
                        "reply_text": reply_text,
                    },
                    "delivery": {
                        "dry_run": dry_run,
                        "model_preset_id": model_preset_id,
                        "reply_db_id": msg_db_id,
                        "sticker_queries": sticker_queries,
                        "sticker_debug": sticker_debug,
                        "stickers_sent": [
                            {
                                "id": r.id,
                                "description": r.description,
                                "category": r.category,
                            }
                            for r in resolved_stickers
                            if r.id in sent_sticker_ids
                        ],
                        "stickers_failed": [
                            {
                                "id": r.id,
                                "description": r.description,
                                "category": r.category,
                            }
                            for r in resolved_stickers
                            if r.id in failed_sticker_ids
                        ],
                        "poke_sent_targets": poke_sent_targets,
                        "error": safe_error or None,
                    },
                }
                try:
                    await self._trace_payload_store.save_payload(
                        entry,
                        payload,
                        max_entries=self._config.trace.payload_max_entries,
                        created_at=now_ts,
                    )
                except Exception:
                    logger.warning(
                        "Failed to save proactive trace payload.", exc_info=True
                    )

        reply_db_id: int | None = None
        reply_sent = False
        delivered_text = False
        try:
            result = await speaker_client.run_tool_loop(
                context_messages,
                tools=turn_tools,
                effort="default",
                session_key=session_key,
                scene="proactive",
            )
            if getattr(result, "model", ""):
                proactive_llm_model = result.model
            llm_latency_ms = max(0.0, (time.monotonic() - llm_started) * 1000.0)
            result_steps = result.steps
            input_other_tokens = result.usage.input_other
            input_cached_tokens = result.usage.input_cached
            output_tokens = result.usage.output
            tool_steps = extract_tool_steps(
                result.messages,
                start_index=len(context_messages),
            )
            tool_names = [
                str(fn.get("name"))
                for step in tool_steps
                if step.get("role") == "assistant"
                for call in (step.get("tool_calls") or [])
                if isinstance(call, dict)
                and isinstance(fn := call.get("function"), dict)
                and fn.get("name")
            ]

            raw_reply = normalize_literal_newlines(clean_assistant_text(result.content))
            if self._config.stickers.enabled and raw_reply:
                reply_text, sticker_queries = extract_sticker_queries(
                    raw_reply,
                    max_queries=self._config.stickers.max_stickers_per_turn,
                )
            else:
                reply_text = raw_reply
            reply_text = sanitize_outbound_reply_text(reply_text)

            if (
                sticker_queries
                and self._config.stickers.enabled
                and self._sticker_store is not None
            ):
                prob_hit = (not reply_text) or (
                    self._rand_fn() < self._config.stickers.send_probability
                )
                if prob_hit:
                    recent_rows = await self._message_store.get_private_messages(
                        uid,
                        limit=4,
                        include_dry_run=dry_run,
                    )
                    resolved_stickers = (
                        await self._sticker_store.resolve_stickers_for_queries(
                            sticker_queries,
                            group_id=None,
                            user_id=uid,
                            jev_client=self._jev_client,
                            reply_text=reply_text,
                            recent_messages=[
                                text
                                for r in recent_rows
                                if (
                                    text := (
                                        render_assistant_history(r.content, r.media)
                                        if r.role == "assistant"
                                        else r.content.strip()
                                    )
                                )
                            ],
                            debug_out=sticker_debug
                            if self._config.trace.capture_payloads
                            else None,
                        )
                    )
                    for rec in resolved_stickers:
                        uri = await asyncio.to_thread(
                            load_sticker_base64_uri,
                            rec,
                            storage_dir=self._config.stickers.storage_dir,
                        )
                        if uri is not None:
                            outbound_stickers.append(
                                OutboundSticker(
                                    file_uri=uri,
                                    description=rec.description,
                                    sticker_id=rec.id,
                                )
                            )
                        else:
                            sticker_load_failed_ids.append(rec.id)

            failed_sticker_ids = list(sticker_load_failed_ids)

            pre_send = await self.get_state(uid)
            if (
                pre_send is not None
                and pre_send.last_user_msg_at > state.last_user_msg_at
            ):
                logger.info(
                    "Aborting proactive send for %s: "
                    "user activity advanced during generation.",
                    uid,
                )
                await _write_proactive_trace(
                    reply_sent_flag=False,
                    msg_db_id=None,
                    error_text="aborted:user_activity_advanced",
                )
                return False

            if not reply_text and not outbound_stickers:
                if poke_sent_targets:
                    reply_db_id = await self._message_store.append_message(
                        group_id=None,
                        user_id=uid,
                        sender_name=self._config.napcat.bot_name,
                        role="assistant",
                        content=POKE_OUTBOUND_ACTION_TEXT,
                        created_at=now_ts,
                        is_dry_run=dry_run,
                    )
                    await self._session_store.record_proactive_turn(
                        session_key,
                        message_id=reply_db_id,
                        now=now_ts,
                        consolidator_enqueue=self._consolidator_enqueue,
                    )
                    reply_sent = True
            else:
                if use_owner_channel and self._owner_channel is not None:
                    delivery = await self._owner_channel.send_direct(
                        OwnerOutboundMessage(
                            kind="proactive_checkin",
                            text=reply_text,
                            stickers=tuple(outbound_stickers),
                            persist_to_history=True,
                            sync_session=False,
                            record_trace=False,
                            metadata={
                                "source": "proactive",
                                "unanswered_count": state.unanswered_count,
                            },
                        )
                    )
                    sent_sticker_ids = (
                        list(delivery.sent_sticker_ids) if delivery.ok else []
                    )
                    failed_sticker_ids = [
                        *sticker_load_failed_ids,
                        *list(delivery.failed_sticker_ids),
                    ]
                    if not delivery.ok:
                        await _write_proactive_trace(
                            reply_sent_flag=False,
                            msg_db_id=None,
                            error_text=delivery.error
                            or "owner_channel_delivery_failed",
                        )
                        return False
                    reply_db_id = delivery.message_db_id
                    delivered_text = True
                else:
                    assert self._adapter is not None
                    send_res = await send_reply_with_result(
                        self._adapter,
                        reply_text,
                        stickers=outbound_stickers,
                        group_id=None,
                        user_id=uid,
                    )
                    sent_sticker_ids = list(send_res.sent_sticker_ids)
                    failed_sticker_ids = [
                        *sticker_load_failed_ids,
                        *list(send_res.failed_sticker_ids),
                    ]
                    if not send_res.delivered:
                        await _write_proactive_trace(
                            reply_sent_flag=False,
                            msg_db_id=None,
                            error_text="adapter_delivery_failed",
                        )
                        return False
                    reply_db_id = send_res.message_db_id
                    delivered_text = bool(send_res.sent_text or send_res.delivered)
                if not dry_run and sent_sticker_ids and self._sticker_store is not None:
                    try:
                        await self._sticker_store.record_used(sent_sticker_ids)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.warning(
                            "Failed to record sticker usage after proactive delivery.",
                            exc_info=True,
                        )
                await self._session_store.record_proactive_turn(
                    session_key,
                    message_id=reply_db_id,
                    now=now_ts,
                    consolidator_enqueue=self._consolidator_enqueue,
                )
                reply_sent = True

            await _write_proactive_trace(
                reply_sent_flag=reply_sent,
                msg_db_id=reply_db_id,
            )
            return reply_sent
        except Exception as exc:
            if not trace_written:
                err_msg = f"{type(exc).__name__}: {exc}"
                partial = bool(
                    reply_sent
                    or delivered_text
                    or sent_sticker_ids
                    or poke_sent_targets
                    or getattr(exc, "partial_sent", False)
                )
                try:
                    await _write_proactive_trace(
                        reply_sent_flag=partial,
                        msg_db_id=reply_db_id,
                        error_text=err_msg,
                    )
                except Exception:
                    logger.warning(
                        "Failed to write error trace entry for proactive turn.",
                        exc_info=True,
                    )
            raise

    def start(self) -> None:
        """Start the periodic background scheduling task if not already running."""
        if self._task is not None and not self._task.done():
            return
        self._closed = False
        self._task = asyncio.create_task(
            self._loop(),
            name="spectra-proactive-scheduler",
        )

    async def _loop(self) -> None:
        while not self._closed:
            await self._sleep_fn(self._config.proactive.tick_interval_sec)
            if self._closed:
                break
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error in proactive scheduler tick.")

    async def close(self) -> None:
        """Cancel and await the background scheduling task."""
        self._closed = True
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
