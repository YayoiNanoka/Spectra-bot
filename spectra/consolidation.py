"""Background async episode memory consolidation and safe retention cleanup.

Processes closed short episodes asynchronously without blocking live replies:
loads scope-isolated existing context outside SQLite transactions, invokes the
LLM for structured JSON extraction, enforces strict provenance and privacy
guardrails in Python before writing to :class:`spectra.memory.MemoryStore`,
advances ``sessions.last_extracted_id``, and runs throttled retention cleanup.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Self
from uuid import uuid4
from zoneinfo import ZoneInfo

from spectra.config import (
    DEFAULT_GROUP_CONSOLIDATION_PROMPT,
    DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT,
    DEFAULT_GROUP_OBSERVATION_PROMPT,
    DEFAULT_PRIVATE_CONSOLIDATION_PROMPT,
    DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT,
    DEFAULT_PRIVATE_OBSERVATION_PROMPT,
    AppConfig,
)
from spectra.llm import LLMClient, complete_with_overrides
from spectra.memory import (
    JargonEntry,
    MemoryItem,
    MemoryKind,
    MemoryStore,
    MemoryVisibility,
)
from spectra.messages import MessageRecord, MessageStore, render_assistant_history
from spectra.model_transport import model_call_scope
from spectra.sessions import ClosedEpisode, SessionStore

logger = logging.getLogger(__name__)

_VALID_MEMORY_KINDS: frozenset[str] = frozenset(
    {"fact", "preference", "event", "promise"}
)
_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_LEADING_DATE_RE = re.compile(
    r"^(?:\d{4}[-/年]\d{1,2}[-/月]\d{1,2}日?"
    r"(?:\s*(?:凌晨|清晨|早上|上午|中午|下午|傍晚|晚上|夜间|半夜))?"
    r"(?:\s*\d{1,2}:\d{2})?)[，,：:\s]+"
)
_LEADING_KIND_TAG_RE = re.compile(
    r"^[\[\【](?:事实|偏好|事件|约定|fact|preference|event|promise)[\]\】][，,：:\s]*",
    re.IGNORECASE,
)
_LEADING_SCENE_RE = re.compile(
    r"^(?:在本群中?|在群里|在私聊中?|私聊中|在私聊里"
    r"|群里(?=[，,：:\s]|表示|提到|说|称|聊到|$))"
    r"(?:(?:表示|提到|说|称|聊到)[，,：:\s]*)?[，,：:\s]*"
)

_GROUP_SYSTEM_PROMPT = DEFAULT_GROUP_CONSOLIDATION_PROMPT
_PRIVATE_SYSTEM_PROMPT = DEFAULT_PRIVATE_CONSOLIDATION_PROMPT


@dataclass(slots=True, frozen=True)
class ConsolidationResult:
    """Summary counters produced by consolidating a single closed episode."""

    session_key: str
    episode_id: int
    group_profile_updated: bool
    user_profiles_updated: int
    memories_added: int
    memories_reinforced: int
    memories_superseded: int
    jargon_upserted: int
    degraded: bool = False
    observations_added: int = 0


def _zero_result(
    episode: ClosedEpisode,
    *,
    degraded: bool = False,
) -> ConsolidationResult:
    return ConsolidationResult(
        session_key=episode.session_key,
        episode_id=episode.episode_id,
        group_profile_updated=False,
        user_profiles_updated=0,
        memories_added=0,
        memories_reinforced=0,
        memories_superseded=0,
        jargon_upserted=0,
        degraded=degraded,
        observations_added=0,
    )


def _clean_memory_content(text: str) -> str:
    """Strip leading redundant date, scene, and kind-bracket prefixes."""
    cleaned = text.strip()
    while cleaned:
        updated = _LEADING_DATE_RE.sub("", cleaned).strip()
        updated = _LEADING_KIND_TAG_RE.sub("", updated).strip()
        updated = _LEADING_SCENE_RE.sub("", updated).strip()
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


def _strip_json_fences(raw: str) -> str:
    """Strip optional outer Markdown ```json ... ``` fences from LLM output."""
    text = raw.strip()
    match = _JSON_FENCE_RE.match(text)
    if match is not None:
        return match.group(1).strip()
    return text


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    """Parse a JSON object from ``raw``, stripping optional Markdown fences."""
    cleaned = _strip_json_fences(raw)
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _optional_str(mapping: Mapping[str, Any], key: str) -> str | None:
    """Return ``mapping[key]`` when it is a ``str``; ``None`` otherwise."""
    value = mapping.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        return value
    logger.warning(
        "Ignoring non-string value for consolidation field %r: %r",
        key,
        type(value).__name__,
    )
    return None


def _coerce_confidence(value: Any, *, default: float = 0.7) -> float:
    """Coerce numeric confidence into ``[0.0, 1.0]``, falling back to ``default``."""
    if value is None or isinstance(value, bool) or not isinstance(value, int | float):
        return default
    num = float(value)
    if not math.isfinite(num):
        return default
    return max(0.0, min(1.0, num))


def _coerce_target_id(value: Any) -> int | None:
    """Parse a positive integer memory target ID, rejecting booleans and floats."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            parsed = int(stripped)
            return parsed if parsed > 0 else None
    return None


def _coerce_event_time(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _extract_alias_list(raw: Any) -> list[str]:
    """Extract clean non-empty string aliases from a list field."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        logger.warning(
            "Ignoring non-list add_aliases in consolidation patch: %s",
            type(raw).__name__,
        )
        return []
    aliases: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            aliases.append(item.strip())
    return aliases


def _serialize_memory_item(item: MemoryItem) -> dict[str, Any]:
    return {
        "id": item.id,
        "kind": item.kind,
        "content": item.content,
        "owner_user_id": item.owner_user_id,
        "visibility": item.visibility,
        "confidence": round(item.confidence, 4),
        "event_time": item.event_time,
    }


def _serialize_jargon(entry: JargonEntry) -> dict[str, Any]:
    return {
        "term": entry.term,
        "meaning": entry.meaning,
        "confidence": round(entry.confidence, 4),
        "evidence_count": entry.evidence_count,
    }


class MemoryConsolidator:
    """Async background consolidator for closed chat episodes.

    Serializes work per ``session_key``, executes LLM extraction and database
    writes asynchronously off the live reply critical path, enforces strict
    provenance and privacy boundaries in Python, advances
    ``sessions.last_extracted_id``, and runs throttled retention cleanup.

    Args:
        config: Root :class:`spectra.config.AppConfig`.
        message_store: Initialized :class:`spectra.messages.MessageStore`.
        session_store: Initialized :class:`spectra.sessions.SessionStore`.
        memory_store: Initialized :class:`spectra.memory.MemoryStore`.
        llm_client: Active :class:`spectra.llm.LLMClient`.
        clock_fn: Injectable monotonic clock in seconds (for cleanup throttle).
        time_fn: Injectable wall-clock epoch function in seconds (for retention).
    """

    def __init__(
        self,
        *,
        config: AppConfig,
        message_store: MessageStore,
        session_store: SessionStore,
        memory_store: MemoryStore,
        llm_client: LLMClient,
        kb: Any = None,
        persona_name: str | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self._config = config
        self._message_store = message_store
        self._session_store = session_store
        self._memory_store = memory_store
        self._kb = kb
        self._llm_client = llm_client
        self._persona_name = (persona_name or "").strip()
        self._clock_fn = clock_fn
        self._time_fn = time_fn
        self._tz = ZoneInfo(config.session.timezone)

        self._session_locks: dict[str, asyncio.Lock] = {}
        self._session_lock_refs: dict[str, int] = {}
        self._session_tails: dict[str, asyncio.Task[ConsolidationResult | None]] = {}
        self._tasks: set[asyncio.Task[ConsolidationResult | None]] = set()
        self._global_sem = asyncio.Semaphore(2)
        self._enqueued_topic_ids: set[int] = set()
        self._cleanup_lock = asyncio.Lock()
        self._last_cleanup_monotonic: float | None = None
        self._closed = False

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    def _acquire_session_lock_entry(self, session_key: str) -> asyncio.Lock:
        lock = self._session_locks.get(session_key)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_key] = lock
            self._session_lock_refs[session_key] = 0
        self._session_lock_refs[session_key] += 1
        return lock

    def _release_session_lock_entry(self, session_key: str) -> None:
        remaining = self._session_lock_refs.get(session_key, 0) - 1
        if remaining <= 0:
            self._session_lock_refs.pop(session_key, None)
            self._session_locks.pop(session_key, None)
        else:
            self._session_lock_refs[session_key] = remaining

    def enqueue(self, episode: ClosedEpisode) -> None:
        """Schedule episode consolidation in the background without blocking.

        Consecutive episodes for the same ``session_key`` execute strictly in
        enqueue order. Returns immediately so online reply handling adds zero
        consolidation latency.
        """
        if self._closed:
            logger.debug(
                "Skipping episode consolidation after close() (session=%s, ep=%d).",
                episode.session_key,
                episode.episode_id,
            )
            return
        if (
            not self._config.memory.enabled
            or not self._config.memory.consolidation_enabled
        ):
            return

        prev_task = self._session_tails.get(episode.session_key)
        task: asyncio.Task[ConsolidationResult | None] = asyncio.create_task(
            self._run_enqueued_episode(episode, prev_task),
            name=f"spectra-consolidate-{episode.session_key}-ep{episode.episode_id}",
        )
        self._tasks.add(task)
        self._session_tails[episode.session_key] = task

        def _cleanup_task(done_task: asyncio.Task[ConsolidationResult | None]) -> None:
            self._tasks.discard(done_task)
            if self._session_tails.get(episode.session_key) is done_task:
                self._session_tails.pop(episode.session_key, None)

        task.add_done_callback(_cleanup_task)

    def enqueue_topic(self, topic: Any, *, topic_store: Any) -> None:
        """Schedule archived-topic consolidation in the background without blocking."""
        if (
            self._closed
            or not self._config.memory.enabled
            or not self._config.memory.consolidation_enabled
        ):
            return
        sk = str(getattr(topic, "session_key", "") or "").strip()
        tid = int(getattr(topic, "id", 0))
        if not sk or tid <= 0 or tid in self._enqueued_topic_ids:
            return
        self._enqueued_topic_ids.add(tid)
        prev = self._session_tails.get(sk)
        task: asyncio.Task[ConsolidationResult | None] = asyncio.create_task(
            self._run_enqueued_topic(topic, topic_store, prev),
            name=f"spectra-consolidate-{sk}-topic{tid}",
        )
        self._tasks.add(task)
        self._session_tails[sk] = task

        def _cleanup(done: asyncio.Task[ConsolidationResult | None]) -> None:
            self._tasks.discard(done)
            self._enqueued_topic_ids.discard(tid)
            if self._session_tails.get(sk) is done:
                self._session_tails.pop(sk, None)

        task.add_done_callback(_cleanup)

    async def backfill_unconsolidated_topics(
        self,
        topic_store: Any,
        *,
        max_age_days: int = 7,
        limit: int = 20,
    ) -> int:
        """Enqueue recent archived unconsolidated topics for consolidation."""
        if (
            self._closed
            or not self._config.memory.enabled
            or not self._config.memory.consolidation_enabled
        ):
            return 0
        days = max(0, int(max_age_days))
        cap = max(0, int(limit))
        if cap == 0:
            return 0
        min_ended_at = int(self._time_fn()) - days * 86400
        topics = await topic_store.list_archived_unconsolidated_topics(
            min_ended_at=min_ended_at,
            limit=cap,
        )
        enqueued = 0
        for topic in topics:
            if self._closed:
                break
            tid = int(getattr(topic, "id", 0))
            sk = str(getattr(topic, "session_key", "") or "").strip()
            if not sk or tid <= 0 or tid in self._enqueued_topic_ids:
                continue
            self.enqueue_topic(topic, topic_store=topic_store)
            if tid in self._enqueued_topic_ids:
                enqueued += 1
        if enqueued > 0:
            logger.info(
                "Backfilled %d unconsolidated archived topic(s) "
                "(max_age_days=%d, limit=%d).",
                enqueued,
                days,
                cap,
            )
        return enqueued

    async def _run_enqueued_topic(
        self,
        topic: Any,
        topic_store: Any,
        prev_task: asyncio.Task[ConsolidationResult | None] | None,
    ) -> ConsolidationResult | None:
        tid = int(getattr(topic, "id", 0))
        try:
            if prev_task is not None and not prev_task.done():
                ev = asyncio.Event()
                prev_task.add_done_callback(lambda _: ev.set())
                await ev.wait()
            async with self._global_sem:
                sk = str(topic.session_key).strip()
                gid = sk[6:] if sk.startswith("group:") else sk
                recs = await topic_store.get_topic_messages(
                    gid,
                    tid,
                    limit=max(200, self._config.memory.consolidation_max_messages),
                )
                return await self.consolidate_topic(
                    topic, recs, on_done=topic_store.mark_consolidated
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Background topic consolidation failed (session=%s, topic_id=%s).",
                getattr(topic, "session_key", ""),
                tid,
            )
            return None
        finally:
            self._enqueued_topic_ids.discard(tid)

    async def handle_episode_closed(self, episode: ClosedEpisode) -> None:
        """Async callback adapter forwarding ``episode`` to :meth:`enqueue`."""
        self.enqueue(episode)

    async def _run_enqueued_episode(
        self,
        episode: ClosedEpisode,
        prev_task: asyncio.Task[ConsolidationResult | None] | None,
    ) -> ConsolidationResult | None:
        if prev_task is not None and not prev_task.done():
            prev_done = asyncio.Event()
            prev_task.add_done_callback(lambda _: prev_done.set())
            await prev_done.wait()
        try:
            async with self._global_sem:
                return await self.consolidate_episode(episode)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Unhandled error during background consolidation "
                "(session=%s, episode=%d).",
                episode.session_key,
                episode.episode_id,
            )
            return None

    async def flush(self) -> None:
        """Await completion of all currently queued and running background tasks."""
        while self._tasks:
            pending = list(self._tasks)
            await asyncio.gather(*pending, return_exceptions=True)

    async def close(self, *, drain: bool = False) -> None:
        """Idempotently stop accepting new work and clean up background tasks.

        Args:
            drain: When ``True``, waits for in-flight tasks to finish cleanly;
                when ``False`` (default), cancels pending/running tasks and
                awaits their cancellation so shutdown leaves zero dangling tasks.
        """
        if self._closed:
            return
        self._closed = True
        if drain:
            await self.flush()
        else:
            pending = [task for task in self._tasks if not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()
        self._session_tails.clear()
        self._enqueued_topic_ids.clear()

    def _format_transcript(
        self,
        records: list[MessageRecord],
        *,
        is_group: bool,
        owner_qq: str | None = None,
    ) -> str:
        lines: list[str] = []
        persona_name = self._resolve_persona_name()
        resolved_owner_qq = str(
            owner_qq if owner_qq is not None else self._config.access.owner_qq
        ).strip()
        for rec in records:
            ts_str = datetime.fromtimestamp(rec.created_at, tz=self._tz).strftime(
                "%Y-%m-%d %H:%M"
            )
            if rec.role == "assistant":
                rendered = render_assistant_history(rec.content, rec.media)
                if rendered:
                    lines.append(f"[{ts_str}] {persona_name}(你): {rendered}")
            else:
                is_owner = bool(
                    resolved_owner_qq and str(rec.user_id).strip() == resolved_owner_qq
                )
                owner_tag = "[主人] " if is_owner else ""
                if is_group:
                    lines.append(
                        f"[{ts_str}] #{rec.id} {owner_tag}{rec.sender_name}"
                        f"({rec.user_id}): {rec.content}"
                    )
                else:
                    lines.append(
                        f"[{ts_str}] {owner_tag}User({rec.user_id}): {rec.content}"
                    )
        return "\n".join(lines)

    def _build_shared_prefix(
        self,
        *,
        episode: ClosedEpisode,
        is_group: bool,
        transcript: str,
        human_speaker_ids: list[str],
        topic_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        owner_qq = self._config.access.owner_qq.strip()
        owner_name = self._config.access.owner_name.strip()
        meta: dict[str, Any] = {
            "chat_type": "group" if is_group else "private",
            "session_key": episode.session_key,
            "episode_id": episode.episode_id,
            "timezone": self._config.session.timezone,
            **(
                {
                    "group_id": episode.group_id,
                    "active_human_speaker_ids": human_speaker_ids,
                }
                if is_group
                else {"user_id": episode.user_id}
            ),
        }
        if owner_qq:
            meta["owner_user_id"] = owner_qq
            if owner_name:
                meta["owner_name"] = owner_name
        if topic_meta:
            meta.update(topic_meta)
        mj = json.dumps(meta, ensure_ascii=False, indent=2)
        owner_note = ""
        if owner_qq:
            persona_name = self._resolve_persona_name()
            name_hint = f"（称呼：{owner_name}）" if owner_name else ""
            owner_note = (
                f"\n\n## 主人身份说明\n"
                f"对话中标有 `[主人]` 的用户（QQ：{owner_qq}）{name_hint}就是"
                f"「{persona_name}」的主人；记忆提取与画像观察应准确认知其主人身份，"
                "严禁将其与角色本人混淆，同时严格保持输出 JSON 结构不变。"
            )
        c = (
            f"以下是已结束的对话片段（上下文 A）：\n## 对话元信息（JSON）\n{mj}"
            f"{owner_note}\n\n## 已结束对话片段原文\n{transcript}"
        )
        return {"role": "system", "content": c}

    def _resolve_persona_name(self) -> str:
        """Return effective persona display name for memory extraction prompts."""
        if self._persona_name:
            return self._persona_name
        bot_name = str(getattr(self._config.napcat, "bot_name", "") or "").strip()
        return bot_name or "Spectra"

    def _build_memory_extract_messages(
        self,
        *,
        shared_prefix_msg: dict[str, Any],
        is_group: bool,
        existing_memories: list[MemoryItem],
        existing_jargon: list[JargonEntry],
        confirmed_bot_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        p = self._config.memory.prompts
        persona_name = self._resolve_persona_name()
        mems = [_serialize_memory_item(m) for m in existing_memories]
        if is_group:
            task = (
                p.group_consolidation_prompt.strip()
                or DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT
            ).replace("{persona_name}", persona_name)
            payload: dict[str, Any] = {
                "existing_memories": mems,
                "existing_group_jargon": [
                    _serialize_jargon(j) for j in existing_jargon
                ],
            }
            if confirmed_bot_ids:
                bot_list = sorted(confirmed_bot_ids)
                payload["external_bot_user_ids"] = bot_list
                task = (
                    f"{task}\n"
                    f"外部机器人隔离：以下发言人 ({', '.join(bot_list)}) "
                    "已确认为群内其他机器人，其发言仅作对话语境参考；"
                    "严禁将其自编 RP、人设、宣言或口癖写入 "
                    "`memory_ops` 或 `jargon_ops`。"
                )
            hdr = "已有活跃记忆与黑话（JSON）："
        else:
            task = (
                p.private_consolidation_prompt.strip()
                or DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT
            ).replace("{persona_name}", persona_name)
            payload = {"existing_memories": mems}
            hdr = "已有活跃记忆（JSON）："
        body = json.dumps(payload, ensure_ascii=False, indent=2)
        return [
            shared_prefix_msg,
            {"role": "user", "content": f"{task}\n\n{hdr}\n{body}"},
        ]

    def _build_observation_messages(
        self,
        *,
        shared_prefix_msg: dict[str, Any],
        is_group: bool,
        speaker_behavior_stats: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        p = self._config.memory.prompts
        persona_name = self._resolve_persona_name()
        obs = (
            p.group_observation_prompt.strip() or DEFAULT_GROUP_OBSERVATION_PROMPT
            if is_group
            else p.private_observation_prompt.strip()
            or DEFAULT_PRIVATE_OBSERVATION_PROMPT
        ).replace("{persona_name}", persona_name)
        if is_group and speaker_behavior_stats:
            stats_json = json.dumps(
                {"speaker_behavior_stats": dict(speaker_behavior_stats)},
                ensure_ascii=False,
                indent=2,
            )
            obs = (
                f"{obs}\n\n"
                "发言人近 7 天客观行为统计（仅供参考交叉印证 `bot_signal`）：\n"
                f"{stats_json}"
            )
        return [shared_prefix_msg, {"role": "user", "content": obs}]

    async def maybe_cleanup_expired_messages(self, *, force: bool = False) -> int:
        """Delete expired messages safely behind the session protection watermark.

        Throttled by ``config.memory.cleanup_interval_sec`` unless ``force=True``.
        """
        async with self._cleanup_lock:
            mono_now = self._clock_fn()
            if (
                not force
                and self._last_cleanup_monotonic is not None
                and (mono_now - self._last_cleanup_monotonic)
                < self._config.memory.cleanup_interval_sec
            ):
                return 0

            cutoff = (
                int(self._time_fn()) - self._config.db.message_retention_days * 86400
            )
            try:
                protected_id = await self._session_store.min_protected_message_id(
                    active_since=cutoff
                )
                deleted = await self._message_store.cleanup_expired_messages(
                    cutoff,
                    max_deletable_id=protected_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Expired message cleanup failed: %s", exc)
                return 0

            self._last_cleanup_monotonic = mono_now
            if deleted > 0:
                logger.info(
                    "Cleaned up %d expired message(s) older than %d (protected_id=%s).",
                    deleted,
                    cutoff,
                    protected_id,
                )
            return deleted

    async def consolidate_episode(
        self,
        episode: ClosedEpisode,
    ) -> ConsolidationResult:
        """Consolidate one closed episode, serialized per ``episode.session_key``."""
        if self._config is not None and not self._config.access.is_session_allowed(
            episode.session_key
        ):
            return _zero_result(episode)
        lock = self._acquire_session_lock_entry(episode.session_key)
        try:
            async with lock:
                run_tid = f"memory:{episode.session_key}:{uuid4().hex[:8]}"
                with model_call_scope(
                    trace_id=run_tid, session_key=episode.session_key
                ):
                    return await self._consolidate_episode_unlocked(episode)
        finally:
            self._release_session_lock_entry(episode.session_key)

    async def consolidate_topic(
        self,
        topic: Any,
        records: Sequence[MessageRecord],
        *,
        on_done: Callable[[int], Awaitable[Any]] | None = None,
    ) -> ConsolidationResult:
        """Consolidate one archived group topic using the shared dual-call pipeline."""
        sk = str(topic.session_key).strip()
        if self._config is not None and not self._config.access.is_session_allowed(sk):
            return ConsolidationResult(
                session_key=sk,
                episode_id=int(getattr(topic, "id", 0) or 0),
                group_profile_updated=False,
                user_profiles_updated=0,
                memories_added=0,
                memories_reinforced=0,
                memories_superseded=0,
                jargon_upserted=0,
            )
        gid = sk[6:] if sk.startswith("group:") else sk
        tid = int(topic.id)
        closed_at = (
            int(topic.ended_at)
            if getattr(topic, "ended_at", None) is not None
            else int(self._time_fn())
        )
        start_id = min((int(r.id) for r in records), default=0)
        end_id = max((int(r.id) for r in records), default=0)
        synth = ClosedEpisode(sk, gid, "", tid, start_id, end_id, closed_at)
        topic_meta = {
            "topic_id": tid,
            "topic_title": str(getattr(topic, "title", "") or "").strip(),
            "topic_summary": str(getattr(topic, "summary", "") or "").strip(),
            "end_reason": str(getattr(topic, "end_reason", "") or "").strip(),
        }
        lock = self._acquire_session_lock_entry(sk)
        try:
            async with lock:
                run_tid = f"memory:{sk}:{uuid4().hex[:8]}"
                with model_call_scope(trace_id=run_tid, session_key=sk):
                    res = await self._consolidate_records_unlocked(
                        synth,
                        list(records),
                        advance_cursor=False,
                        topic_meta=topic_meta,
                    )
        finally:
            self._release_session_lock_entry(sk)
        if not res.degraded and on_done is not None:
            await on_done(tid)
        return res

    async def _consolidate_episode_unlocked(
        self,
        episode: ClosedEpisode,
    ) -> ConsolidationResult:
        records = await self._message_store.get_messages_in_range(
            group_id=episode.group_id,
            user_id=episode.user_id,
            start_id=episode.start_msg_id,
            end_id=episode.end_msg_id,
        )
        return await self._consolidate_records_unlocked(
            episode,
            records,
            advance_cursor=True,
            topic_meta=None,
        )

    async def _consolidate_records_unlocked(
        self,
        episode: ClosedEpisode,
        records: list[MessageRecord],
        *,
        advance_cursor: bool,
        topic_meta: Mapping[str, Any] | None,
    ) -> ConsolidationResult:
        is_group = episode.group_id is not None

        # 1. Identify human speakers in the provided records.
        non_empty_records = [
            rec
            for rec in records
            if not rec.recalled
            and (
                bool(render_assistant_history(rec.content, rec.media))
                if rec.role == "assistant"
                else bool(rec.content.strip())
            )
        ]
        human_records = [rec for rec in non_empty_records if rec.role == "user"]

        if not human_records:
            if advance_cursor:
                await self._session_store.advance_extracted_cursor(
                    episode.session_key,
                    episode.end_msg_id,
                    now=episode.closed_at,
                )
            await self.maybe_cleanup_expired_messages()
            return _zero_result(episode, degraded=False)

        human_speaker_ids: list[str] = []
        human_speaker_aliases: dict[str, list[str]] = {}

        if is_group:
            seen_speakers: set[str] = set()
            for rec in human_records:
                uid = rec.user_id.strip()
                if not uid:
                    continue
                if uid not in seen_speakers:
                    seen_speakers.add(uid)
                    human_speaker_ids.append(uid)
                alias = rec.sender_name.strip()
                if alias and alias != uid:
                    aliases = human_speaker_aliases.setdefault(uid, [])
                    if alias.casefold() not in {a.casefold() for a in aliases}:
                        aliases.append(alias)
        else:
            peer_id = episode.user_id.strip()
            human_speaker_ids = [peer_id]

        human_speaker_set = set(human_speaker_ids)
        max_msgs = self._config.memory.consolidation_max_messages
        bounded_records = non_empty_records[-max_msgs:]
        transcript = self._format_transcript(bounded_records, is_group=is_group)

        # 2. Load existing scope-isolated memories & jargon outside any DB tx.
        existing_memories: list[MemoryItem] = []
        existing_jargon: list[JargonEntry] = []
        confirmed_bot_ids: set[str] = set()

        if is_group:
            assert episode.group_id is not None
            bot_flags = await self._memory_store.get_user_bot_flags(human_speaker_ids)
            confirmed_bot_ids = {uid for uid, is_b in bot_flags.items() if is_b}
            existing_memories = await self._memory_store.list_active_memories(
                group_id=episode.group_id,
                active_speaker_ids=human_speaker_ids,
                limit=50,
            )
            existing_jargon = await self._memory_store.list_group_jargon(
                episode.group_id,
                limit=50,
            )
        else:
            peer_id = human_speaker_ids[0]
            existing_memories = await self._memory_store.list_active_memories(
                group_id=None,
                user_id=peer_id,
                limit=50,
            )

        visible_existing_ids: set[int] = {item.id for item in existing_memories}

        # 3. Build shared prefix A once, then run Call 1 (memory/jargon).
        shared_prefix_msg = self._build_shared_prefix(
            episode=episode,
            is_group=is_group,
            transcript=transcript,
            human_speaker_ids=human_speaker_ids,
            topic_meta=topic_meta,
        )
        call1_messages = self._build_memory_extract_messages(
            shared_prefix_msg=shared_prefix_msg,
            is_group=is_group,
            existing_memories=existing_memories,
            existing_jargon=existing_jargon,
            confirmed_bot_ids=confirmed_bot_ids,
        )
        try:
            response1 = await complete_with_overrides(
                self._llm_client,
                call1_messages,
                effort="default",
                session_key=f"spectra:consolidate:{episode.session_key}",
                scene="memory_extract",
                reasoning_effort_override=(
                    self._config.memory.memory_extract_reasoning_effort.strip() or None
                ),
                timeout_sec=self._config.memory.consolidation_timeout_sec,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Episode memory extraction LLM call failed (session=%s, ep=%d): %s",
                episode.session_key,
                episode.episode_id,
                exc,
            )
            return _zero_result(episode, degraded=True)

        payload = _parse_json_object(response1.content)
        if payload is None:
            logger.warning(
                "Episode memory extraction returned unparseable JSON root "
                "(session=%s, ep=%d).",
                episode.session_key,
                episode.episode_id,
            )
            return _zero_result(episode, degraded=True)

        # 4. Apply memory_ops & jargon_ops with provenance, cleanliness & confidence.
        memories_added = 0
        memories_reinforced = 0
        memories_superseded = 0
        jargon_upserted = 0
        min_conf = self._config.memory.min_memory_confidence

        raw_mem_ops = payload.get("memory_ops")
        if raw_mem_ops is not None and not isinstance(raw_mem_ops, list):
            logger.warning(
                "Ignoring malformed memory_ops (type=%s).",
                type(raw_mem_ops).__name__,
            )
            raw_mem_ops = []

        active_visible_ids = set(visible_existing_ids)
        for raw_op in raw_mem_ops or ():
            if not isinstance(raw_op, Mapping):
                logger.warning("Skipping non-object entry in memory_ops.")
                continue
            action = raw_op.get("action")
            if action == "reinforce":
                target_id = _coerce_target_id(raw_op.get("target_id"))
                if target_id is None or target_id not in active_visible_ids:
                    logger.warning(
                        "Rejected memory reinforce with out-of-scope target_id=%r "
                        "(session=%s).",
                        raw_op.get("target_id"),
                        episode.session_key,
                    )
                    continue
                try:
                    if await self._memory_store.reinforce_memory(
                        target_id,
                        source_msg_end_id=episode.end_msg_id,
                        now=episode.closed_at,
                    ):
                        memories_reinforced += 1
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Failed to reinforce memory %d: %s",
                        target_id,
                        exc,
                    )
                continue

            if action not in ("add", "supersede"):
                logger.warning("Skipping unknown memory_op action=%r.", action)
                continue

            target_id = None
            if action == "supersede":
                target_id = _coerce_target_id(raw_op.get("target_id"))
                if target_id is None or target_id not in active_visible_ids:
                    logger.warning(
                        "Rejected memory supersede with out-of-scope target_id=%r "
                        "(session=%s).",
                        raw_op.get("target_id"),
                        episode.session_key,
                    )
                    continue

            raw_kind = raw_op.get("kind")
            if not isinstance(raw_kind, str) or raw_kind not in _VALID_MEMORY_KINDS:
                logger.warning("Skipping memory_op with invalid kind=%r.", raw_kind)
                continue
            kind: MemoryKind = raw_kind  # type: ignore[assignment]

            raw_content = raw_op.get("content")
            if not isinstance(raw_content, str):
                logger.warning("Skipping memory_op with non-string content.")
                continue
            content = _clean_memory_content(raw_content)
            if not content:
                logger.warning("Skipping memory_op with empty content after cleaning.")
                continue

            confidence = _coerce_confidence(raw_op.get("confidence"), default=0.7)
            if confidence < min_conf:
                logger.debug(
                    "Dropping low-confidence memory_op (conf=%.2f < %.2f, session=%s).",
                    confidence,
                    min_conf,
                    episode.session_key,
                )
                continue
            event_time = _coerce_event_time(raw_op.get("event_time"))

            if is_group:
                assert episode.group_id is not None
                source_group_id: str | None = episode.group_id
                raw_owner = raw_op.get("owner_user_id")
                norm_owner: str | None = None
                if isinstance(raw_owner, str):
                    norm_owner = raw_owner.strip() or None
                elif isinstance(raw_owner, int) and not isinstance(raw_owner, bool):
                    norm_owner = str(raw_owner)
                if norm_owner is not None and norm_owner in confirmed_bot_ids:
                    logger.info(
                        "Filtered memory_op (%s) owned by external bot %s (group=%s).",
                        action,
                        norm_owner,
                        episode.group_id,
                    )
                    continue
                if norm_owner is not None and norm_owner in human_speaker_set:
                    owner_user_id: str | None = norm_owner
                else:
                    if raw_owner is not None:
                        logger.warning(
                            "Cleared non-participant owner_user_id=%r on group "
                            "memory_op (group=%s).",
                            raw_owner,
                            episode.group_id,
                        )
                    owner_user_id = None

                raw_vis = raw_op.get("visibility")
                if raw_vis == "public" and owner_user_id is not None:
                    visibility: MemoryVisibility = "public"
                else:
                    visibility = "group_only"
            else:
                visibility = "private"
                owner_user_id = human_speaker_ids[0]
                source_group_id = None

            try:
                if action == "add":
                    await self._memory_store.add_memory(
                        kind=kind,
                        content=content,
                        visibility=visibility,
                        owner_user_id=owner_user_id,
                        source_group_id=source_group_id,
                        confidence=confidence,
                        source_msg_start_id=episode.start_msg_id,
                        source_msg_end_id=episode.end_msg_id,
                        event_time=event_time,
                        now=episode.closed_at,
                    )
                    memories_added += 1
                else:
                    assert target_id is not None
                    await self._memory_store.supersede_memory(
                        target_id,
                        kind=kind,
                        content=content,
                        visibility=visibility,
                        owner_user_id=owner_user_id,
                        source_group_id=source_group_id,
                        confidence=confidence,
                        source_msg_start_id=episode.start_msg_id,
                        source_msg_end_id=episode.end_msg_id,
                        event_time=event_time,
                        now=episode.closed_at,
                    )
                    active_visible_ids.discard(target_id)
                    memories_superseded += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Failed to apply memory_op action=%r (session=%s): %s",
                    action,
                    episode.session_key,
                    exc,
                )

        if is_group and self._kb is not None and self._config.kb.enabled:
            assert episode.group_id is not None
            from spectra.kb import KBSourceMessage, parse_msg_id

            bot_msg_ids = {
                int(rec.id)
                for rec in bounded_records
                if rec.user_id.strip() in confirmed_bot_ids
            }
            kb_source_msgs = [
                KBSourceMessage(
                    msg_id=rec.id,
                    user_id=rec.user_id,
                    role=rec.role,
                    content=rec.content,
                    created_at=rec.created_at,
                )
                for rec in bounded_records
                if rec.role != "assistant"
                and rec.user_id.strip() not in confirmed_bot_ids
            ]
            raw_jargon_ops = payload.get("jargon_ops")
            if raw_jargon_ops is not None and not isinstance(raw_jargon_ops, list):
                logger.warning(
                    "Ignoring malformed jargon_ops (type=%s).",
                    type(raw_jargon_ops).__name__,
                )
                raw_jargon_ops = []

            for raw_jargon in raw_jargon_ops or ():
                if not isinstance(raw_jargon, Mapping):
                    logger.warning("Skipping non-object entry in jargon_ops.")
                    continue
                raw_term = raw_jargon.get("term")
                raw_meaning = raw_jargon.get("meaning")
                raw_kind = str(raw_jargon.get("kind") or "group_term").strip()
                cand_kind = "public_ref" if raw_kind == "public_ref" else "group_term"
                meaning_str = (
                    raw_meaning.strip() if isinstance(raw_meaning, str) else ""
                )
                if not isinstance(raw_term, str) or not raw_term.strip():
                    logger.warning("Skipping jargon_op missing valid term.")
                    continue
                if cand_kind != "public_ref" and not meaning_str:
                    logger.warning("Skipping jargon_op missing valid meaning.")
                    continue
                raw_track = str(raw_jargon.get("track") or "usage").strip()
                cand_track = "anchor" if raw_track == "anchor" else "usage"
                raw_quotes = raw_jargon.get("quotes")
                orig_quotes = raw_quotes if isinstance(raw_quotes, list) else []
                quotes: list[Any] = []
                for q_item in orig_quotes:
                    if isinstance(q_item, Mapping):
                        q_uid = str(q_item.get("user_id") or "").strip()
                        q_mid = parse_msg_id(q_item.get("msg_id"))
                        if q_uid in confirmed_bot_ids or (
                            q_mid is not None and q_mid in bot_msg_ids
                        ):
                            continue
                    quotes.append(q_item)
                raw_aliases = raw_jargon.get("aliases")
                aliases = (
                    [str(a) for a in raw_aliases if isinstance(a, str)]
                    if isinstance(raw_aliases, list)
                    else []
                )
                anchor_msg = None
                if cand_track == "anchor":
                    parsed_anchor_mid = parse_msg_id(raw_jargon.get("anchor_msg_id"))
                    if parsed_anchor_mid is not None:
                        for sm in kb_source_msgs:
                            if sm.msg_id is not None and int(sm.msg_id) == (
                                parsed_anchor_mid
                            ):
                                anchor_msg = sm
                                break
                if confirmed_bot_ids and not kb_source_msgs:
                    continue
                if orig_quotes and not quotes and anchor_msg is None:
                    logger.info(
                        "Filtered jargon_op %r backed solely by external bots "
                        "(group=%s).",
                        raw_term.strip(),
                        episode.group_id,
                    )
                    continue
                try:
                    kb_res = await self._kb.ingest_group_candidate(
                        group_id=episode.group_id,
                        term=raw_term.strip(),
                        meaning=meaning_str,
                        kind=cand_kind,
                        track=cand_track,
                        source_messages=kb_source_msgs,
                        quotes=quotes,
                        anchor_msg=anchor_msg,
                        aliases=aliases,
                        now=episode.closed_at,
                    )
                    if kb_res.status in ("verified", "merged"):
                        jargon_upserted += 1
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Failed to ingest KB candidate %r (group=%s): %s",
                        raw_term,
                        episode.group_id,
                        exc,
                    )

        # 5. Call 2 (Profile Observations) sharing byte-identical messages[0] prefix.
        observations_added = await self._extract_and_store_observations(
            episode=episode,
            is_group=is_group,
            shared_prefix_msg=shared_prefix_msg,
            human_speaker_ids=human_speaker_ids,
            human_speaker_set=human_speaker_set,
            human_speaker_aliases=human_speaker_aliases,
        )

        # 6. Advance extracted cursor (episode mode) and run throttled cleanup.
        if advance_cursor:
            await self._session_store.advance_extracted_cursor(
                episode.session_key,
                episode.end_msg_id,
                now=episode.closed_at,
            )
        await self.maybe_cleanup_expired_messages()

        return ConsolidationResult(
            session_key=episode.session_key,
            episode_id=episode.episode_id,
            group_profile_updated=False,
            user_profiles_updated=0,
            memories_added=memories_added,
            memories_reinforced=memories_reinforced,
            memories_superseded=memories_superseded,
            jargon_upserted=jargon_upserted,
            degraded=False,
            observations_added=observations_added,
        )

    async def _extract_and_store_observations(
        self,
        *,
        episode: ClosedEpisode,
        is_group: bool,
        shared_prefix_msg: dict[str, Any],
        human_speaker_ids: list[str],
        human_speaker_set: set[str],
        human_speaker_aliases: dict[str, list[str]],
    ) -> int:
        """Run Call 2 to record profile observations without creating shell profiles."""
        speaker_behavior_stats: dict[str, dict[str, Any]] = {}
        if is_group and episode.group_id is not None:
            stat_candidates = [
                uid
                for uid in human_speaker_ids
                if not self._config.access.is_owner(uid)
            ]
            if stat_candidates:
                try:
                    speaker_behavior_stats = (
                        await self._message_store.get_group_user_behavior_stats(
                            episode.group_id,
                            stat_candidates,
                            lookback_days=7,
                            now=episode.closed_at,
                            tz=ZoneInfo(self._config.session.timezone),
                        )
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Failed to compute speaker behavior stats (group=%s): %s",
                        episode.group_id,
                        exc,
                    )
        msgs = self._build_observation_messages(
            shared_prefix_msg=shared_prefix_msg,
            is_group=is_group,
            speaker_behavior_stats=speaker_behavior_stats,
        )
        try:
            resp = await complete_with_overrides(
                self._llm_client,
                msgs,
                effort="default",
                session_key=f"spectra:consolidate:{episode.session_key}",
                scene="profile_observe",
                reasoning_effort_override=(
                    self._config.memory.profile_reasoning_effort.strip() or None
                ),
                timeout_sec=self._config.memory.consolidation_timeout_sec,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Episode observation LLM failed (%s ep=%d): %s",
                episode.session_key,
                episode.episode_id,
                exc,
            )
            return 0
        obs_payload = _parse_json_object(resp.content)
        if obs_payload is None:
            return 0

        added = 0

        async def _save(scope: Any, note: str, **kw: Any) -> None:
            nonlocal added
            try:
                await self._memory_store.add_profile_observation(
                    scope,
                    note=note,
                    source_episode_id=episode.episode_id,
                    now=episode.closed_at,
                    **kw,
                )
                added += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Failed to store %s observation: %s", scope, exc)

        if is_group:
            assert episode.group_id is not None
            g_note = _optional_str(obs_payload, "group_note")
            if g_note and g_note.strip():
                await _save("group", g_note.strip(), group_id=episode.group_id)
            raw_users = obs_payload.get("user_notes")
            bot_signal_recorded_uids: set[str] = set()
            for entry in raw_users if isinstance(raw_users, list) else ():
                if not isinstance(entry, Mapping):
                    continue
                raw_uid = entry.get("user_id")
                uid = raw_uid.strip() if isinstance(raw_uid, str) else ""
                if uid not in human_speaker_set:
                    continue
                u_note = _optional_str(entry, "note")
                if u_note and u_note.strip():
                    als = [
                        *_extract_alias_list(entry.get("aliases")),
                        *human_speaker_aliases.get(uid, []),
                    ]
                    await _save(
                        "user_public",
                        u_note.strip(),
                        group_id=episode.group_id,
                        user_id=uid,
                        aliases=als,
                    )
                raw_bot_signal = _optional_str(entry, "bot_signal")
                bot_signal = raw_bot_signal.strip() if raw_bot_signal else ""
                if (
                    bot_signal
                    and bot_signal.lower() not in {"null", "none", "n/a", "无"}
                    and uid not in bot_signal_recorded_uids
                    and not self._config.access.is_owner(uid)
                ):
                    bot_signal_recorded_uids.add(uid)
                    try:
                        await self._memory_store.record_bot_evidence(
                            uid,
                            reason=bot_signal,
                            threshold=2,
                            now=episode.closed_at,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning(
                            "Failed to record bot evidence for user=%s: %s",
                            uid,
                            exc,
                        )
        else:
            p_note = _optional_str(obs_payload, "note")
            if p_note and p_note.strip():
                await _save(
                    "user_private", p_note.strip(), user_id=human_speaker_ids[0]
                )
        return added
