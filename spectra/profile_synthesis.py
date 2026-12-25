"""Daily sequential profile synthesis engine backed by ``profile_observations``."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Self
from uuid import uuid4
from zoneinfo import ZoneInfo

from spectra.affinity import parse_affinity_delta, resolve_user_affinity
from spectra.config import DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT as _DEF_GRP
from spectra.config import DEFAULT_PRIVATE_PROFILE_SYNTHESIS_PROMPT as _DEF_PRIV
from spectra.config import AppConfig
from spectra.consolidation import _parse_json_object
from spectra.llm import LLMClient, complete_with_overrides
from spectra.memory import (
    MemoryStore,
    ProfileObservation,
    _extract_public_brief_text,
)
from spectra.messages import MessageStore
from spectra.model_transport import model_call_scope
from spectra.owner_identity import OwnerIdentity, OwnerIdentityCache

logger = logging.getLogger(__name__)

_ORPHAN_USER_OBS_TTL_SECONDS = 14 * 86400


@dataclass(slots=True, frozen=True)
class ProfileSynthesisReport:
    """Summary counters returned by :meth:`ProfileSynthesisManager.run_once`."""

    groups_evaluated: int = 0
    groups_updated: int = 0
    groups_skipped: int = 0
    user_briefs_updated: int = 0
    private_users_evaluated: int = 0
    private_users_updated: int = 0
    private_users_skipped: int = 0
    observations_consumed: int = 0


_SENTENCE_END_PUNCT = frozenset("。！？；!?;")
_CLAUSE_PUNCT = frozenset("，、,：:")
_MD_CODE_FENCE_RE = re.compile(
    r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```\s*$",
    re.DOTALL,
)


def _strip_markdown_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        match = _MD_CODE_FENCE_RE.match(s)
        if match is not None:
            return match.group(1).strip()
    return s


def _trunc(text: str, limit: int) -> str:
    s = text.strip()
    if limit <= 0:
        return ""
    if len(s) <= limit:
        return s
    floor = int(limit * 0.7)
    for end in range(limit, max(0, floor - 1), -1):
        if end > 0 and s[end - 1] in _SENTENCE_END_PUNCT:
            return s[:end].rstrip()
    for idx in range(limit - 1, max(0, floor - 1) - 1, -1):
        if idx >= 0 and s[idx] in _CLAUSE_PUNCT:
            head = s[:idx].rstrip()
            if head and len(head) + 1 <= limit:
                return f"{head}。"
    return s[:limit].rstrip()


class ProfileSynthesisManager:
    """Scheduled sequential synthesizer for group and 2-tier user profiles."""

    def __init__(
        self,
        *,
        config: AppConfig,
        message_store: MessageStore,
        memory_store: MemoryStore,
        llm_client: LLMClient,
        adapter: Any = None,
        time_fn: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._cfg, self._msg, self._mem = config, message_store, memory_store
        self._llm, self._time_fn, self._sleep_fn = llm_client, time_fn, sleep_fn
        self._adapter = adapter
        self._owner_identity_cache = OwnerIdentityCache()
        self._tz = ZoneInfo(config.session.timezone)
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._last_scheduled_date: date | None = None
        self._closed = False

    def set_adapter(self, adapter: Any) -> None:
        """Attach or replace the NapCat adapter used for owner nickname resolution."""
        self._adapter = adapter
        self._owner_identity_cache.invalidate()

    def invalidate_owner_identity_cache(self) -> None:
        """Invalidate cached owner identity metadata (e.g. after config reload)."""
        self._owner_identity_cache.invalidate()

    async def _resolve_owner_identity(self) -> OwnerIdentity:
        bot_names = tuple(
            str(n).strip()
            for n in (self._cfg.napcat.bot_name, *self._cfg.napcat.bot_aliases)
            if str(n).strip()
        )
        return await self._owner_identity_cache.get(
            self._cfg.access,
            adapter=self._adapter,
            db=getattr(self._msg, "_db", None),
            excluded_names=bot_names,
        )

    async def __aenter__(self) -> Self:
        self.start()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    def _next_run_target(self, now_ts: float) -> tuple[date, float]:
        m, dt = self._cfg.memory, datetime.fromtimestamp(now_ts, tz=self._tz)
        d = dt.date()
        if self._last_scheduled_date is not None and d <= self._last_scheduled_date:
            d = self._last_scheduled_date + timedelta(days=1)
        h, mn = m.profile_synthesis_hour, m.profile_synthesis_minute
        t = datetime(d.year, d.month, d.day, h, mn, tzinfo=self._tz)
        if t.timestamp() <= now_ts:
            d += timedelta(days=1)
            t = datetime(d.year, d.month, d.day, h, mn, tzinfo=self._tz)
        return d, max(1.0, t.timestamp() - now_ts)

    def _seconds_until_next_run(self, now_ts: float) -> float:
        return self._next_run_target(now_ts)[1]

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._closed = False
            self._task = asyncio.create_task(self._loop(), name="spectra-profile-synth")

    async def _loop(self) -> None:
        while not self._closed:
            target_date, delay = self._next_run_target(self._time_fn())
            await self._sleep_fn(delay)
            if self._closed:
                break
            self._last_scheduled_date = target_date
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error in profile synthesis scheduler.")

    async def close(self) -> None:
        self._closed = True
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _call_json(
        self, sys_p: str, payload: dict[str, Any], skey: str
    ) -> dict[str, Any] | None:
        body = json.dumps(payload, ensure_ascii=False)
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": body}]
        try:
            resp = await complete_with_overrides(
                self._llm,
                msgs,
                effort="default",
                session_key=skey,
                scene="profile_synthesis",
                reasoning_effort_override=(
                    self._cfg.memory.profile_reasoning_effort.strip() or None
                ),
                timeout_sec=self._cfg.memory.consolidation_timeout_sec,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Profile synthesis LLM failed (%s): %s", skey, exc)
            return None
        return _parse_json_object(resp.content)

    async def _resolve_affinity_tier_label(self, uid: str) -> str:
        snap = await resolve_user_affinity(
            uid,
            memory_store=self._mem,
            access_config=self._cfg.access,
            affinity_config=self._cfg.affinity,
        )
        return snap.tier_label

    async def _fit_profile_text(
        self,
        text: str,
        limit: int,
        *,
        kind: str,
        session_key: str,
    ) -> str:
        """Fit profile text into ``limit`` via 1-shot compress + sentence trunc."""
        s = text.strip()
        if limit <= 0:
            return ""
        if len(s) <= limit:
            return s
        sys_p = (
            f"请将下方 {kind} 画像文本精简压缩至不超过 {limit} 字。"
            "要求：保留全部核心槽位（包括【跟我相处】如有）与关键事实，语句完整自然不留半句，"
            "只输出压缩后的纯文本，不要包含 Markdown 代码块、引号或任何额外说明。"
        )
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": s}]
        candidate = s
        try:
            resp = await complete_with_overrides(
                self._llm,
                msgs,
                effort="default",
                session_key=session_key,
                scene="profile_compress",
                reasoning_effort_override=(
                    self._cfg.memory.profile_reasoning_effort.strip() or None
                ),
                timeout_sec=self._cfg.memory.consolidation_timeout_sec,
            )
            compressed = _strip_markdown_fences(resp.content or "")
            if compressed:
                candidate = compressed
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Profile compress LLM failed (%s, kind=%s): %s",
                session_key,
                kind,
                exc,
            )
        return _trunc(candidate, limit)

    async def _apply_affinity_delta(
        self,
        uid: str,
        raw_delta: Any,
        now_ts: int,
        *,
        daily_applied: dict[str, int] | None = None,
    ) -> None:
        aff = self._cfg.affinity
        if not aff.enabled:
            return
        max_daily = aff.max_daily_delta
        delta = parse_affinity_delta(raw_delta, max_delta=max_daily)
        if delta == 0:
            return
        if daily_applied is not None:
            used = daily_applied.get(uid, 0)
            target_total = max(-max_daily, min(max_daily, used + delta))
            delta = target_total - used
            if delta == 0:
                return
        is_owner = self._cfg.access.is_owner(uid)
        base_default = aff.owner_default_score if is_owner else aff.default_score
        if is_owner and aff.owner_auto_lock:
            _, locked, updated_at = await self._mem.get_user_affinity(
                uid, default_score=base_default
            )
            if locked or updated_at is None:
                return
        await self._mem.adjust_user_affinity(
            uid,
            delta,
            default_score=base_default,
            min_score=aff.min_score,
            max_score=aff.max_score,
            max_delta=max_daily,
            now=float(now_ts),
        )
        if daily_applied is not None:
            daily_applied[uid] = daily_applied.get(uid, 0) + delta

    async def run_once(self, *, force: bool = False) -> ProfileSynthesisReport:
        """Run one full sequential pass over groups, then private DM users."""
        async with self._lock:
            m = self._cfg.memory
            if not force and (not m.enabled or not m.profile_synthesis_enabled):
                return ProfileSynthesisReport()
            now_ts = int(self._time_fn())
            daily_applied: dict[str, int] = {}
            ge = gu = gs = bu = pe = pu = ps = oc = 0
            for gid in await self._mem.list_groups_with_unconsumed_observations():
                if not self._cfg.access.is_group_allowed(gid):
                    continue
                ge += 1
                ok, nb, no = await self._synth_group(
                    gid, force, now_ts, daily_applied=daily_applied
                )
                oc += no
                if ok:
                    gu += 1
                    bu += nb
                else:
                    gs += 1
            for (
                uid
            ) in await self._mem.list_private_users_with_unconsumed_observations():  # noqa: E501
                if not self._cfg.access.is_private_allowed(uid):
                    continue
                pe += 1
                ok, no = await self._synth_private(
                    uid, force, now_ts, daily_applied=daily_applied
                )
                oc += no
                if ok:
                    pu += 1
                else:
                    ps += 1
            return ProfileSynthesisReport(ge, gu, gs, bu, pe, pu, ps, oc)

    async def _synth_group(
        self,
        gid: str,
        force: bool,
        now_ts: int,
        *,
        daily_applied: dict[str, int] | None = None,
    ) -> tuple[bool, int, int]:
        m, cur = self._cfg.memory, await self._mem.get_group_profile(gid)
        last_id = cur.last_source_msg_id if cur else 0
        eff, max_id = await self._msg.count_effective_group_messages_after(
            gid, last_id, min_chars=m.profile_min_message_chars
        )
        expired_orphans = await self._mem.expire_stale_orphan_user_public_observations(
            gid,
            older_than_ts=now_ts - _ORPHAN_USER_OBS_TTL_SECONDS,
            min_count=m.min_user_observations_for_profile,
        )
        g_obs = await self._mem.list_unconsumed_group_scope_observations(gid)
        u_obs = await self._mem.list_unconsumed_group_user_observations(gid)
        total_obs = len(g_obs) + len(u_obs)
        low = (
            eff < m.min_group_messages_for_profile
            or total_obs < m.min_group_observations_for_profile
        )
        if total_obs == 0 or (not force and low):
            return False, 0, expired_orphans
        u_map: dict[str, list[ProfileObservation]] = {}
        for o in u_obs:
            if o.user_id:
                u_map.setdefault(o.user_id, []).append(o)
        sel_users, sel_uids, obs_als, done_ids = [], set(), {}, [o.id for o in g_obs]
        user_bot_meta: dict[str, tuple[bool, bool]] = {}
        owner_identity = await self._resolve_owner_identity()
        for uid, uo in u_map.items():
            pub = await self._mem.get_public_user_profile(uid)
            existing_brief = _extract_public_brief_text(pub) if pub else ""
            min_uo = m.min_user_observations_for_profile
            if not force and not existing_brief and len(uo) < min_uo:
                continue
            is_bot = bool(pub.is_bot) if pub else False
            is_bot_locked = bool(pub.is_bot_locked) if pub else False
            user_bot_meta[uid] = (is_bot, is_bot_locked)
            sel_uids.add(uid)
            obs_als[uid] = [a for o in uo for a in o.aliases]
            user_entry: dict[str, Any] = {
                "user_id": uid,
                "aliases": list(pub.aliases) if pub else [],
                "observed_aliases": obs_als[uid],
                "existing_brief_profile": existing_brief,
                "current_affinity_tier": await self._resolve_affinity_tier_label(uid),
                "is_bot": is_bot,
                "is_bot_locked": is_bot_locked,
                "observations": [o.note for o in uo],
            }
            if owner_identity.is_configured and uid == owner_identity.owner_qq:
                user_entry["is_owner"] = True
                user_entry["owner_name"] = owner_identity.display_name
            sel_users.append(user_entry)
        if not g_obs and not sel_users:
            return False, 0, expired_orphans
        mems = await self._mem.list_active_memories(
            group_id=gid, active_speaker_ids=list(sel_uids), limit=30
        )
        jrg = await self._mem.list_group_jargon(gid, limit=30)
        cur_txt = (
            cur.summary or await self._mem.render_group_profile(gid) if cur else ""
        )
        payload: dict[str, Any] = {
            "group_id": gid,
            "existing_group_profile": cur_txt,
            "group_observations": [o.note for o in g_obs],
            "recent_group_memories": [
                {"kind": x.kind, "content": x.content, "owner_user_id": x.owner_user_id}
                for x in mems
            ],
            "recent_group_jargon": [
                {"term": j.term, "meaning": j.meaning} for j in jrg
            ],
            "users_to_update": sel_users,
        }
        if owner_identity.is_configured:
            payload["owner_identity"] = {
                "owner_qq": owner_identity.owner_qq,
                "display_name": owner_identity.display_name,
                "aliases": list(owner_identity.aliases),
            }
        gl, bl = m.group_profile_max_chars, m.user_brief_profile_max_chars
        persona_name = (
            str(getattr(self._cfg.napcat, "bot_name", "") or "").strip() or "Spectra"
        )
        tpl = m.prompts.group_profile_synthesis_prompt.strip() or _DEF_GRP
        sys_p = (
            tpl.replace("{persona_name}", persona_name)
            .replace("{group_max_chars}", str(gl))
            .replace("{brief_max_chars}", str(bl))
        )
        if owner_identity.is_configured:
            sys_p = (
                f"{sys_p}\n"
                "8. 主人身份识别与对外保密：若成员条目带有 `is_owner=true`"
                "（对应顶层 `owner_identity`），"
                f"说明该成员就是「{persona_name}」的主人，请准确认知其主人身份"
                "（称呼可参考 `owner_name`）；"
                "但群内画像仅作内部认知参考，严禁把主人的跨群真名、"
                "QQ 号或对外称呼“主人”写进群聊互动习惯中，群聊对外必须保密主人身份。"
            )
        run_tid = f"profile:group:{gid}:{uuid4().hex[:8]}"
        with model_call_scope(trace_id=run_tid, session_key=f"group:{gid}"):
            parsed = await self._call_json(
                sys_p, payload, f"spectra:profile_synth:g:{gid}"
            )
        if parsed is None:
            return False, 0, expired_orphans
        raw_gp = parsed.get("group_profile")
        has_gp = isinstance(raw_gp, str) and bool(raw_gp.strip())
        if has_gp:
            with model_call_scope(trace_id=run_tid, session_key=f"group:{gid}"):
                fitted_gp = await self._fit_profile_text(
                    raw_gp,
                    gl,
                    kind="group_profile",
                    session_key=f"spectra:profile_compress:g:{gid}",
                )
            await self._mem.upsert_group_profile_summary(
                gid,
                fitted_gp,
                last_source_msg_id=max(last_id, max_id),
                now=now_ts,
            )
        elif g_obs or cur is not None:
            return False, 0, expired_orphans
        bu = 0
        for item in parsed.get("user_brief_updates") or ():
            if not isinstance(item, Mapping):
                continue
            uid, brief = item.get("user_id"), item.get("brief_profile")
            if isinstance(uid, str) and isinstance(brief, str) and brief.strip():
                nuid = uid.strip()
                if nuid in sel_uids:
                    with model_call_scope(trace_id=run_tid, session_key=f"group:{gid}"):
                        bt = await self._fit_profile_text(
                            brief,
                            bl,
                            kind="brief_profile",
                            session_key=f"spectra:profile_compress:g:{gid}:u:{nuid}",
                        )
                    als = obs_als.get(nuid, ())
                    await self._mem.upsert_user_brief_profile(
                        nuid, bt, add_aliases=als, last_msg_id=max_id, now=now_ts
                    )
                    was_bot, is_bot_locked = user_bot_meta.get(nuid, (False, False))
                    demoted = False
                    if (
                        item.get("demote_from_bot") is True
                        and was_bot
                        and not is_bot_locked
                    ):
                        demoted = await self._mem.clear_bot_evidence(nuid, now=now_ts)
                    if not was_bot or demoted:
                        await self._apply_affinity_delta(
                            nuid,
                            item.get("affinity_delta"),
                            now_ts,
                            daily_applied=daily_applied,
                        )
                    done_ids.extend(o.id for o in u_map[nuid])
                    bu += 1
        if not has_gp and bu == 0:
            return False, 0, expired_orphans
        consumed = await self._mem.mark_observations_consumed(done_ids)
        return True, bu, consumed + expired_orphans

    async def _synth_private(
        self,
        uid: str,
        force: bool,
        now_ts: int,
        *,
        daily_applied: dict[str, int] | None = None,
    ) -> tuple[bool, int]:
        m, cur = self._cfg.memory, await self._mem.get_user_profile(uid)
        last_id = cur.detailed_last_msg_id if cur else 0
        eff, max_id = await self._msg.count_effective_private_messages_after(
            uid, last_id, min_chars=m.profile_min_message_chars
        )
        p_obs = await self._mem.list_unconsumed_private_observations(uid)
        low = (
            eff < m.min_private_messages_for_profile
            or len(p_obs) < m.min_private_observations_for_profile
        )
        if not p_obs or (not force and low):
            return False, 0
        mems = await self._mem.list_active_memories(
            group_id=None, user_id=uid, limit=30
        )
        owner_identity = await self._resolve_owner_identity()
        is_owner = bool(owner_identity.is_configured and uid == owner_identity.owner_qq)
        payload: dict[str, Any] = {
            "user_id": uid,
            "existing_detailed_profile": (
                cur.detailed_profile or cur.private_notes if cur else ""
            ),
            "public_brief_profile_readonly": cur.brief_profile if cur else "",
            "current_affinity_tier": await self._resolve_affinity_tier_label(uid),
            "private_observations": [o.note for o in p_obs],
            "user_memories": [
                {"kind": x.kind, "content": x.content, "visibility": x.visibility}
                for x in mems
            ],
        }
        if owner_identity.is_configured:
            payload["owner_identity"] = {
                "owner_qq": owner_identity.owner_qq,
                "display_name": owner_identity.display_name,
                "aliases": list(owner_identity.aliases),
            }
        if is_owner:
            payload["is_owner"] = True
            payload["owner_name"] = owner_identity.display_name
        dl = m.user_detailed_profile_max_chars
        persona_name = (
            str(getattr(self._cfg.napcat, "bot_name", "") or "").strip() or "Spectra"
        )
        tpl = m.prompts.private_profile_synthesis_prompt.strip() or _DEF_PRIV
        sys_p = tpl.replace("{persona_name}", persona_name).replace(
            "{detailed_max_chars}", str(dl)
        )
        if is_owner:
            sys_p = (
                f"{sys_p}\n"
                "主人身份识别：输入带有 `is_owner=true`，"
                f"该私聊对象就是「{persona_name}」的主人"
                f"（称呼：{owner_identity.effective_name}），"
                "请准确体现主人身份与相处默契。"
            )
        run_tid = f"profile:private:{uid}:{uuid4().hex[:8]}"
        with model_call_scope(trace_id=run_tid, session_key=f"private:{uid}"):
            parsed = await self._call_json(
                sys_p,
                payload,
                f"spectra:profile_synth:p:{uid}",
            )
        raw_det = parsed.get("detailed_profile") if parsed else None
        if not isinstance(raw_det, str) or not raw_det.strip():
            return False, 0
        with model_call_scope(trace_id=run_tid, session_key=f"private:{uid}"):
            fitted_det = await self._fit_profile_text(
                raw_det,
                dl,
                kind="detailed_profile",
                session_key=f"spectra:profile_compress:p:{uid}",
            )
        await self._mem.upsert_user_detailed_profile(
            uid, fitted_det, last_msg_id=max(last_id, max_id), now=now_ts
        )
        if parsed is not None:
            await self._apply_affinity_delta(
                uid,
                parsed.get("affinity_delta"),
                now_ts,
                daily_applied=daily_applied,
            )
        return True, await self._mem.mark_observations_consumed([o.id for o in p_obs])
