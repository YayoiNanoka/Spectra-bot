"""Unit & integration tests for PR #88: generic external bot detection & isolation."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from spectra.bot import _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT, SpectraBot
from spectra.config import (
    HOT_RELOAD_GATE_FIELDS,
    AppConfig,
    GateConfig,
    MemoryConfig,
    SessionConfig,
    save_config,
)
from spectra.consolidation import MemoryConsolidator
from spectra.db import Database
from spectra.director import (
    DirectorDecision,
    DirectorMessageUpdate,
    DirectorResult,
    build_director_history_messages,
    build_director_user_payload,
)
from spectra.kb import KnowledgeBase
from spectra.llm import LLMResponse
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, NapCatAdapter
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.sessions import (
    ClosedEpisode,
    SessionStore,
    format_director_dynamic_reminder,
)
from spectra.trace import TRACE_REASON_LABELS, classify_trace_reason
from spectra.webui import create_webui_app

# ---------------------------------------------------------------------------
# 1. MemoryStore migration & external bot CRUD
# ---------------------------------------------------------------------------


async def test_memory_store_bot_columns_and_methods() -> None:
    async with Database(":memory:") as db:
        store = MemoryStore(db, MemoryConfig())
        await store.init()

        assert await store.get_user_bot_flags([]) == {}
        assert await store.get_user_bot_status("10001") == (False, 0, "", False)

        # Evidence accumulation: threshold=2 promotes on 2nd hit.
        is_bot1, cnt1 = await store.record_bot_evidence(
            "20001", reason="fast reply + command pattern", threshold=2, now=1000
        )
        assert (is_bot1, cnt1) == (False, 1)
        assert await store.get_user_bot_flags(["20001", "20002"]) == {
            "20001": False,
            "20002": False,
        }

        is_bot2, cnt2 = await store.record_bot_evidence(
            "20001", reason="confirmed second episode", threshold=2, now=2000
        )
        assert (is_bot2, cnt2) == (True, 2)
        assert await store.get_user_bot_status("20001") == (
            True,
            2,
            "confirmed second episode",
            False,
        )
        assert await store.get_user_bot_flags(["20001", "20002"]) == {
            "20001": True,
            "20002": False,
        }

        prof = await store.get_user_profile("20001")
        pub = await store.get_public_user_profile("20001")
        assert prof is not None and prof.is_bot is True
        assert prof.bot_evidence_count == 2
        assert prof.is_bot_reason == "confirmed second episode"
        assert prof.is_bot_locked is False
        assert pub is not None and pub.is_bot is True
        assert pub.is_bot_locked is False

        # Manual lock as human + reset_evidence=True.
        ok = await store.set_user_bot_status(
            "20001",
            is_bot=False,
            reason="manual human",
            locked=True,
            reset_evidence=True,
            now=3000,
        )
        assert ok is True
        assert await store.get_user_bot_status("20001") == (
            False,
            0,
            "manual human",
            True,
        )

        # respect_lock=True skips locked user; record_bot_evidence also skips locked.
        skipped = await store.set_user_bot_status(
            "20001",
            is_bot=True,
            reason="protocol probe",
            respect_lock=True,
            now=3100,
        )
        assert skipped is False
        assert await store.record_bot_evidence(
            "20001", reason="more evidence", threshold=1, now=3200
        ) == (False, 0)
        assert await store.clear_bot_evidence("20001", now=3300) is False

        # Unlock and clear works.
        assert (
            await store.set_user_bot_status(
                "20001", is_bot=True, reason="re-marked", locked=False, now=3400
            )
            is True
        )
        assert (
            await store.clear_bot_evidence("20001", reason="demoted", now=3500) is True
        )
        assert await store.get_user_bot_status("20001") == (
            False,
            0,
            "demoted",
            False,
        )


# ---------------------------------------------------------------------------
# 2. L0 NapCat is_robot probe + 24h TTL cache
# ---------------------------------------------------------------------------


async def test_napcat_probe_member_is_robot_and_cache() -> None:
    async with Database(":memory:") as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        adapter = NapCatAdapter(AppConfig(), msg_store)

        calls: list[tuple[str, dict[str, Any]]] = []

        async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
            calls.append((action, params))
            uid = str(params.get("user_id"))
            if uid == "30001":
                return {"card": "ExtBotA", "is_robot": True}
            if uid == "30002":
                return {"nickname": "ExtBotB", "is_robot": "true"}
            if uid == "30003":
                return {"nickname": "HumanC", "is_robot": False}
            return {"nickname": "UnknownD"}

        adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]

        assert await adapter.probe_member_is_robot("50001", "30001") is True
        assert await adapter.probe_member_is_robot("50001", "30001") is True
        assert len(calls) == 1  # cached!
        assert adapter.get_cached_member_name("50001", "30001") == "ExtBotA"

        assert await adapter.probe_member_is_robot("50001", "30002") is True
        assert await adapter.probe_member_is_robot("50001", "30003") is False
        assert await adapter.probe_member_is_robot("50001", "30004") is None
        assert len(calls) == 4

        # Second call for 30004 is also cached (None).
        assert await adapter.probe_member_is_robot("50001", "30004") is None
        assert len(calls) == 4

        # _resolve_member_name opportunistically populates robot cache.
        name = await adapter._resolve_member_name("50002", "30001", {})
        assert name == "ExtBotA"
        hit, val = adapter.get_cached_member_is_robot("50002", "30001")
        assert (hit, val) == (True, True)


# ---------------------------------------------------------------------------
# 3. L1 MessageStore.get_group_user_behavior_stats
# ---------------------------------------------------------------------------


async def test_message_store_behavior_stats() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    base_dt = datetime(2026, 6, 1, 2, 0, 0, tzinfo=tz)  # 02:00 late night
    base_ts = int(base_dt.timestamp())

    async with Database(":memory:") as db:
        store = MessageStore(db)
        await store.init()

        # Bot candidate 40001: 6 messages, 2 @-triggers with 100% fast reply,
        # 1 slash cmd reply, fixed tail char '哒' (5/6 = 0.833), late night.
        await store.append_message(
            group_id="60001",
            user_id="10001",
            sender_name="Alice",
            role="user",
            content="@Helper(40001) 你好",
            created_at=base_ts,
        )
        await store.append_message(
            group_id="60001",
            user_id="40001",
            sender_name="Helper",
            role="user",
            content="收到啦哒！",
            created_at=base_ts + 4,
        )
        await store.append_message(
            group_id="60001",
            user_id="10001",
            sender_name="Alice",
            role="user",
            content="/weather 上海",
            created_at=base_ts + 60,
        )
        await store.append_message(
            group_id="60001",
            user_id="40001",
            sender_name="Helper",
            role="user",
            content="上海晴天哒~",
            created_at=base_ts + 65,
        )
        await store.append_message(
            group_id="60001",
            user_id="10002",
            sender_name="Bob",
            role="user",
            content="@Helper(40001) 查一下",
            created_at=base_ts + 3600,  # 03:00
        )
        await store.append_message(
            group_id="60001",
            user_id="40001",
            sender_name="Helper",
            role="user",
            content="正在查询哒。",
            created_at=base_ts + 3608,
        )
        for i, txt in enumerate(
            ["没问题哒！", "好的哒 [表情包: 开心]", "普通句子"], start=1
        ):
            await store.append_message(
                group_id="60001",
                user_id="40001",
                sender_name="Helper",
                role="user",
                content=txt,
                created_at=base_ts + 7200 + i * 3600,
            )

        # User 10002 has only 1 message (< 3) -> should be omitted.
        stats = await store.get_group_user_behavior_stats(
            "60001",
            ["40001", "10001", "10002"],
            lookback_days=7,
            now=base_ts + 86400,
            tz=tz,
        )
        assert "10002" not in stats
        assert "10001" not in stats  # only 2 messages
        assert "40001" in stats
        s = stats["40001"]
        assert s["msg_count"] == 6
        assert s["at_trigger_count"] == 2
        assert s["fast_at_reply_rate"] == 1.0
        assert s["slash_cmd_reply_count"] == 1
        assert s["top_tail_char"] == "哒"
        assert s["top_tail_ratio"] >= 0.8
        assert s["late_night_msgs"] >= 3
        assert s["active_hours_span"] >= 4


# ---------------------------------------------------------------------------
# 4. L2 observation, extraction isolation & profile synthesis isolation
# ---------------------------------------------------------------------------


class _FakeLLMClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.seen_messages: list[list[dict[str, Any]]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        self.seen_messages.append(messages)
        content = self._responses.pop(0) if self._responses else "{}"
        return LLMResponse(content=content, model="fake-llm")


async def test_consolidation_bot_signal_and_memory_kb_isolation() -> None:
    cfg = AppConfig()
    cfg.access.owner_qq = "90001"
    cfg.kb.enabled = True
    cfg.memory.min_memory_confidence = 0.5

    async with Database(":memory:") as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, SessionConfig())
        await sess_store.init()
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()
        kb_store = KnowledgeBase(db, cfg.kb)
        await kb_store.init()

        # Pre-confirm 40001 as external bot.
        await mem_store.set_user_bot_status("40001", is_bot=True, reason="confirmed")

        base_ts = int(time.time()) - 120
        # Seed 3 messages for 40002 so L1 stats are produced for 40002.
        m1 = await msg_store.append_message(
            group_id="70001",
            user_id="40001",
            sender_name="ExtBot",
            role="user",
            content="我是宇宙大帝，口头禅是星辰梗",
            created_at=base_ts,
        )
        await msg_store.append_message(
            group_id="70001",
            user_id="40002",
            sender_name="Suspect",
            role="user",
            content="指令收到1",
            created_at=base_ts + 5,
        )
        await msg_store.append_message(
            group_id="70001",
            user_id="40002",
            sender_name="Suspect",
            role="user",
            content="指令收到2",
            created_at=base_ts + 10,
        )
        m4 = await msg_store.append_message(
            group_id="70001",
            user_id="40002",
            sender_name="Suspect",
            role="user",
            content="指令收到3，人类梗很好玩",
            created_at=base_ts + 15,
        )
        m5 = await msg_store.append_message(
            group_id="70001",
            user_id="90001",
            sender_name="Owner",
            role="user",
            content="人类梗确实好玩",
            created_at=base_ts + 20,
        )

        # Call 1 (memory_extract): attempts to add memory owned by bot 40001 AND
        # memory owned by human 90001; jargon backed only by bot 40001 vs human.
        extract_json = json.dumps(
            {
                "memory_ops": [
                    {
                        "action": "add",
                        "kind": "fact",
                        "content": "ExtBot 自称宇宙大帝",
                        "owner_user_id": "40001",
                        "visibility": "group_only",
                        "confidence": 0.9,
                    },
                    {
                        "action": "add",
                        "kind": "preference",
                        "content": "Owner 喜欢聊天",
                        "owner_user_id": "90001",
                        "visibility": "group_only",
                        "confidence": 0.9,
                    },
                ],
                "jargon_ops": [
                    {
                        "term": "星辰梗",
                        "meaning": "外部bot自编词",
                        "kind": "group_term",
                        "track": "usage",
                        "quotes": [
                            {"quote": "星辰梗", "user_id": "40001", "msg_id": m1}
                        ],
                    },
                    {
                        "term": "人类梗",
                        "meaning": "群友常用词",
                        "kind": "group_term",
                        "track": "anchor",
                        "anchor_msg_id": m5,
                        "quotes": [
                            {"quote": "人类梗很好玩", "user_id": "40002", "msg_id": m4},
                            {
                                "quote": "人类梗确实好玩",
                                "user_id": "90001",
                                "msg_id": m5,
                            },
                        ],
                    },
                ],
            },
            ensure_ascii=False,
        )
        observe_json = json.dumps(
            {
                "group_note": "群里正常聊天",
                "user_notes": [
                    {
                        "user_id": "40002",
                        "note": "疑似命令响应账号",
                        "bot_signal": "秒回指令且被群友当模型调用",
                    },
                    {
                        "user_id": "90001",
                        "note": "主人发言",
                        "bot_signal": "误报主人信号应被代码忽略",
                    },
                ],
            },
            ensure_ascii=False,
        )

        llm = _FakeLLMClient([extract_json, observe_json, extract_json, observe_json])
        consolidator = MemoryConsolidator(
            config=cfg,
            message_store=msg_store,
            session_store=sess_store,
            memory_store=mem_store,
            llm_client=llm,  # type: ignore[arg-type]
            kb=kb_store,
        )

        ep1 = ClosedEpisode("group:70001", "70001", "", 1, m1, m5, base_ts + 30)
        res1 = await consolidator.consolidate_episode(ep1)
        assert res1.degraded is False
        # Bot-owned memory must be filtered; only owner's memory added.
        assert res1.memories_added == 1
        mems = await mem_store.list_active_memories(group_id="70001", limit=20)
        assert [m.owner_user_id for m in mems] == ["90001"]

        # Bot-only jargon term must NOT exist in KB.
        kb_entities, _ = await kb_store.list_entities(scope="70001")
        assert all(e.name != "星辰梗" for e in kb_entities)

        # Observation call payload includes speaker_behavior_stats for 40002, not owner.
        obs_prompt = llm.seen_messages[1][1]["content"]
        assert "speaker_behavior_stats" in obs_prompt
        assert "40002" in obs_prompt

        # After 1st episode: 40002 has evidence=1 (not yet promoted), owner untouched.
        assert await mem_store.get_user_bot_status("40002") == (
            False,
            1,
            "秒回指令且被群友当模型调用",
            False,
        )
        assert await mem_store.get_user_bot_status("90001") == (False, 0, "", False)

        # After 2nd episode: 40002 reaches threshold=2 and promotes immediately!
        ep2 = ClosedEpisode("group:70001", "70001", "", 2, m1, m5, base_ts + 60)
        await consolidator.consolidate_episode(ep2)
        is_bot, cnt, _, _ = await mem_store.get_user_bot_status("40002")
        assert is_bot is True and cnt == 2


async def test_profile_synthesis_bot_affinity_guard_and_demote() -> None:
    cfg = AppConfig()
    cfg.memory.min_group_messages_for_profile = 1
    cfg.memory.min_group_observations_for_profile = 1
    cfg.memory.min_user_observations_for_profile = 1

    async with Database(":memory:") as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()

        # 50001: unlocked bot (will NOT be demoted -> affinity must stay 20)
        # 50002: unlocked bot (will be demoted -> is_bot cleared & affinity applies)
        # 50003: locked bot (demote_from_bot=True must be ignored & affinity skipped)
        await mem_store.set_user_bot_status("50001", is_bot=True, reason="bot1")
        await mem_store.set_user_bot_status("50002", is_bot=True, reason="bot2")
        await mem_store.set_user_bot_status(
            "50003", is_bot=True, reason="bot3", locked=True
        )
        for uid in ("50001", "50002", "50003"):
            await mem_store.add_profile_observation(
                "user_public",
                group_id="80001",
                user_id=uid,
                note=f"观察 {uid}",
                now=1000,
            )

        synth_resp = json.dumps(
            {
                "group_profile": (
                    "【群定位与氛围】日常群【常聊话题圈层】综合"
                    "【群体互动习惯】活跃【边界与禁忌】友善"
                ),
                "user_brief_updates": [
                    {
                        "user_id": "50001",
                        "brief_profile": "【群内其他 AI】自动应答账号",
                        "affinity_delta": 3,
                    },
                    {
                        "user_id": "50002",
                        "brief_profile": "【称呼与性格】线下约饭的真人群友",
                        "affinity_delta": 2,
                        "demote_from_bot": True,
                    },
                    {
                        "user_id": "50003",
                        "brief_profile": "【群内其他 AI】人工锁定机器人",
                        "affinity_delta": 3,
                        "demote_from_bot": True,
                    },
                ],
            },
            ensure_ascii=False,
        )
        llm = _FakeLLMClient([synth_resp])
        synth = ProfileSynthesisManager(
            config=cfg,
            message_store=msg_store,
            memory_store=mem_store,
            llm_client=llm,  # type: ignore[arg-type]
        )
        report = await synth.run_once(force=True)
        assert report.groups_updated == 1

        # Verify users_to_update included is_bot & is_bot_locked.
        req_payload = json.loads(llm.seen_messages[0][1]["content"])
        by_uid = {u["user_id"]: u for u in req_payload["users_to_update"]}
        assert by_uid["50001"]["is_bot"] is True
        assert by_uid["50001"]["is_bot_locked"] is False
        assert by_uid["50003"]["is_bot_locked"] is True

        # 50001: still bot, affinity untouched (default 20).
        p1 = await mem_store.get_user_profile("50001")
        assert p1 is not None and p1.is_bot is True and p1.affinity_score == 20

        # 50002: demoted to human, affinity delta (+2) applied.
        p2 = await mem_store.get_user_profile("50002")
        assert p2 is not None and p2.is_bot is False and p2.affinity_score == 22

        # 50003: locked bot cannot be demoted, affinity untouched.
        p3 = await mem_store.get_user_profile("50003")
        assert p3 is not None and p3.is_bot is True and p3.affinity_score == 20


# ---------------------------------------------------------------------------
# 5. Runtime: SessionStore persistence, Director/Speaker & Hard Guardrails
# ---------------------------------------------------------------------------


async def test_session_store_ext_bot_state_persistence_and_dry_run_isolation(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "ext_bot_state.db"
    async with Database(db_path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, SessionConfig())
        await sess_store.init()

        assert await sess_store.get_ext_bot_reply_state("g1", is_dry_run=False) == (
            0,
            False,
        )
        # Reply to external bot in live mode.
        await sess_store.record_group_reply_target(
            "g1", is_dry_run=False, target_is_bot=True, replied_at=1000
        )
        assert await sess_store.get_ext_bot_reply_state("g1", is_dry_run=False) == (
            1000,
            True,
        )
        # Dry-run state is strictly isolated!
        assert await sess_store.get_ext_bot_reply_state("g1", is_dry_run=True) == (
            0,
            False,
        )
        await sess_store.record_group_reply_target(
            "g1", is_dry_run=True, target_is_bot=True, replied_at=5000
        )
        # Replying to human resets last_reply_target_is_bot=False, preserves ts=1000.
        await sess_store.record_group_reply_target(
            "g1", is_dry_run=False, target_is_bot=False, replied_at=1200
        )
        assert await sess_store.get_ext_bot_reply_state("g1", is_dry_run=False) == (
            1000,
            False,
        )

    # Re-open DB (simulating restart) and verify state persisted!
    async with Database(db_path) as db2:
        msg_store2 = MessageStore(db2)
        await msg_store2.init()
        sess_store2 = SessionStore(db2, msg_store2, SessionConfig())
        await sess_store2.init()
        assert await sess_store2.get_ext_bot_reply_state("g1", is_dry_run=False) == (
            1000,
            False,
        )
        assert await sess_store2.get_ext_bot_reply_state("g1", is_dry_run=True) == (
            5000,
            True,
        )


def test_director_payload_speaker_reminder_and_history_prefix_intact() -> None:
    payload = build_director_user_payload(
        active_other_bots=["ExtBotA", "ExtBotA", "ExtBotB"],
        pending_messages=[
            {"id": 1, "sender_is_bot": True, "reply_to_is_bot": False},
        ],
    )
    assert payload["active_other_bots"] == ["ExtBotA", "ExtBotB"]

    # History prefix format must NOT be mutated by bot isolation.
    tz = ZoneInfo("Asia/Shanghai")
    ts = int(datetime(2026, 6, 1, 10, 30, tzinfo=tz).timestamp())
    turns = build_director_history_messages(
        [
            {
                "id": 1,
                "role": "user",
                "sender_name": "ExtBotA",
                "content": "hello",
                "created_at": ts,
            }
        ],
        tz=tz,
    )
    assert turns == [{"role": "user", "content": "[10:30] #1 ExtBotA: hello"}]

    # PR #108: dynamic reminder no longer injects external-bot patch; inline [bot] used.
    rem = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        active_other_bots=["ExtBotA", "ExtBotB"],
    )
    assert "外部机器人（仅背景参考，绝不认领其身份）" not in rem

    rem_empty = format_director_dynamic_reminder(timestamp=ts, tz=tz)
    assert "外部机器人" not in rem_empty

    # Speaker system prompt preserves identity isolation without banning verbal habits.
    assert "绝不认领其身份、外号或经历" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "专属句尾口癖" not in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "external_bot_reply_cooldown_sec" in HOT_RELOAD_GATE_FIELDS
    assert "external_bot_anti_loop_window_sec" in HOT_RELOAD_GATE_FIELDS
    assert GateConfig().external_bot_reply_cooldown_sec == 1800.0
    assert GateConfig().external_bot_anti_loop_window_sec == 300.0
    assert "filtered_bot_loop" in TRACE_REASON_LABELS
    assert "filtered_external_bot_cooldown" in TRACE_REASON_LABELS
    assert classify_trace_reason("filtered_bot_loop") == "filtered_external_bot"
    assert (
        classify_trace_reason("filtered_external_bot_cooldown")
        == "filtered_external_bot"
    )


class _AlwaysReplyDirector:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def evaluate(self, **kwargs: Any) -> DirectorResult:
        self.calls.append(kwargs)
        pending = kwargs.get("pending_messages") or []
        target_id = pending[-1]["id"] if pending else None
        updates = [
            DirectorMessageUpdate(
                msg_id=int(m["id"]),
                completeness="complete",
                topic_op="none",
                addressee="open_to_group",
            )
            for m in pending
        ]
        return DirectorResult(
            message_updates=updates,
            decision=DirectorDecision(
                action="reply",
                target_msg_id=target_id,
                should_quote=False,
                effort="default",
                reason="test reply",
                addressee="open_to_group",
            ),
            degraded=False,
        )


async def test_bot_runtime_director_flags_anti_loop_cooldown_and_human_priority(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.trace.path = tmp_path / "trace.jsonl"
    cfg.gate.external_bot_anti_loop_window_sec = 300.0
    cfg.gate.external_bot_reply_cooldown_sec = 1800.0

    director = _AlwaysReplyDirector()
    triggered: list[tuple[str, dict[str, Any]]] = []
    traces: list[tuple[str, str | None]] = []

    bot = SpectraBot(cfg, director_client=director)  # type: ignore[arg-type]
    async with bot:
        assert bot.memory_store is not None
        assert bot.message_store is not None
        assert bot.session_store is not None

        # Stub out Speaker execution and trace emission to inspect decisions directly.
        async def fake_trigger(decision: Any, **kwargs: Any) -> bool:
            triggered.append((decision.user_id, kwargs.get("director_ctx") or {}))
            await bot.session_store.record_group_reply_target(  # type: ignore[union-attr]
                decision.group_id,
                is_dry_run=False,
                target_is_bot=bool(
                    (kwargs.get("director_ctx") or {}).get("target_is_bot", False)
                ),
                replied_at=max(int(m.timestamp) for m in decision.messages),
            )
            return True

        async def fake_trace(**kwargs: Any) -> None:
            dec = kwargs["decision"]
            traces.append((dec.reason, kwargs.get("skip_reason")))

        bot._handle_trigger_locked = fake_trigger  # type: ignore[method-assign]
        bot._emit_director_trace = fake_trace  # type: ignore[method-assign]

        await bot.memory_store.set_user_bot_status(
            "40001", is_bot=True, reason="confirmed ext bot"
        )

        # 0) Unmentioned initiation targeting external bot -> blocked by
        #    PR #148 filtered_external_bot_target (while Director still receives
        #    active_other_bots & sender_is_bot context).
        t0 = 1_750_000_000
        bot_db_id0 = await bot.message_store.append_message(
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotX",
            role="user",
            content="外部机器人主动发言",
            created_at=t0 - 10,
            platform_message_id="p_bot_0",
        )
        m_bot0 = InboundMessage(
            db_id=bot_db_id0,
            message_id="p_bot_0",
            self_id="99999",
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotX",
            content="外部机器人主动发言",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=t0 - 10,
        )
        await bot._process_director_batch_body("90001", (m_bot0,), trace_id="t0")
        assert len(triggered) == 0
        assert traces[-1] == (
            "filtered_external_bot_target",
            "filtered_external_bot_target",
        )
        assert director.calls[-1]["active_other_bots"] == ["ExtBotX"]
        assert director.calls[-1]["pending_messages"][0].get("sender_is_bot") is True

        # 1) Direct @mention from external bot (first time) -> allowed and arms
        #    ext_bot_reply_state for anti-loop testing.
        bot_db_id = await bot.message_store.append_message(
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotX",
            role="user",
            content="@Bot 外部机器人第一句",
            created_at=t0,
            platform_message_id="p_bot_1",
        )
        m_bot1 = InboundMessage(
            db_id=bot_db_id,
            message_id="p_bot_1",
            self_id="99999",
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotX",
            content="@Bot 外部机器人第一句",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=t0,
        )
        await bot._process_director_batch_body("90001", (m_bot1,), trace_id="t1")
        assert len(triggered) == 1
        assert triggered[0][0] == "40001"
        assert triggered[0][1]["target_is_bot"] is True

        # 2) Within 300s, external bot @mentions us -> MUST be blocked by
        #    filtered_bot_loop EVEN WITH batch_mentioned=True!
        t1 = t0 + 60
        bot_db_id2 = await bot.message_store.append_message(
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotX",
            role="user",
            content="@Bot 你好呀",
            created_at=t1,
            platform_message_id="p_bot_2",
        )
        m_bot2 = InboundMessage(
            db_id=bot_db_id2,
            message_id="p_bot_2",
            self_id="99999",
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotX",
            content="@Bot 你好呀",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=t1,
        )
        await bot._process_director_batch_body("90001", (m_bot2,), trace_id="t2")
        assert len(triggered) == 1  # blocked!
        assert traces[-1] == ("filtered_bot_loop", "filtered_bot_loop")

        # 3) Same batch has BOTH human @self AND external bot @self ->
        #    human wins target_msg priority and is NOT blocked!
        t2 = t0 + 90
        human_db_id = await bot.message_store.append_message(
            group_id="90001",
            user_id="10001",
            sender_name="Alice",
            role="user",
            content="@Bot 帮我看看",
            created_at=t2,
            platform_message_id="p_hum_1",
            reply_to_message_id="p_bot_1",
        )
        m_hum = InboundMessage(
            db_id=human_db_id,
            message_id="p_hum_1",
            self_id="99999",
            group_id="90001",
            user_id="10001",
            sender_name="Alice",
            content="@Bot 帮我看看",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=t2,
            reply_to_message_id="p_bot_1",
        )
        await bot._process_director_batch_body("90001", (m_hum, m_bot2), trace_id="t3")
        assert len(triggered) == 2
        assert triggered[-1][0] == "10001"
        assert triggered[-1][1]["director_payload"].get("reply_to_is_bot") is True

        # 4) After human reply reset last_reply_target_is_bot=False, unmentioned
        #    continuation targeting external bot within 1800s -> blocked by
        #    filtered_external_bot_cooldown! (Unmentioned initiation is already
        #    blocked unconditionally by filtered_external_bot_target in step 0.)
        t3 = t0 + 500
        assert bot.gate is not None
        bot_reply_db_id = await bot.message_store.append_message(
            group_id="90001",
            user_id="99999",
            sender_name="Bot",
            role="assistant",
            content="我刚回了一句",
            created_at=t3 - 5,
        )
        bot.gate.record_group_reply(
            "90001",
            reply_kind="mentioned",
            target_user_id="10001",
            reply_db_id=bot_reply_db_id,
        )
        bot_db_id3 = await bot.message_store.append_message(
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotX",
            role="user",
            content="Spectra 外部机器人又说话了",
            created_at=t3,
            platform_message_id="p_bot_3",
        )
        m_bot3 = InboundMessage(
            db_id=bot_db_id3,
            message_id="p_bot_3",
            self_id="99999",
            group_id="90001",
            user_id="40001",
            sender_name="ExtBotX",
            content="Spectra 外部机器人又说话了",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=t3,
        )
        await bot._process_director_batch_body("90001", (m_bot3,), trace_id="t4")
        assert len(triggered) == 2
        assert traces[-1] == (
            "filtered_external_bot_cooldown",
            "filtered_external_bot_cooldown",
        )


# ---------------------------------------------------------------------------
# 6. WebUI API & Owner Protection + Frontend Static Checks
# ---------------------------------------------------------------------------


async def test_webui_bot_status_api_and_owner_guard(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "webui.db"
    cfg.access.owner_qq = "90001"
    cfg.webui.auth_token = "test-secret-token"
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)

    app = create_webui_app(cfg.webui, config_path=cfg_path)
    headers = {"Authorization": "Bearer test-secret-token"}

    async with app.test_app() as test_app:
        client = test_app.test_client()

        # Marking owner as bot -> HTTP 400!
        resp_owner = await client.post(
            "/api/profiles/user/90001/bot-status",
            headers=headers,
            json={"is_bot": True, "locked": True, "reason": "try"},
        )
        assert resp_owner.status_code == 400

        # Marking regular user as bot -> HTTP 200!
        resp_set = await client.post(
            "/api/profiles/user/40001/bot-status",
            headers=headers,
            json={"is_bot": True, "locked": True, "reason": "manual mark"},
        )
        assert resp_set.status_code == 200
        data_set = await resp_set.get_json()
        assert data_set["ok"] is True
        assert data_set["is_bot"] is True
        assert data_set["is_bot_locked"] is True
        assert data_set["is_bot_reason"] == "manual mark"
        assert data_set["is_owner"] is False

        # GET /api/profiles/user/<uid> returns bot fields & is_owner.
        resp_prof = await client.get(
            "/api/profiles/user/40001?scope=group", headers=headers
        )
        assert resp_prof.status_code == 200
        prof_data = await resp_prof.get_json()
        assert prof_data["is_bot"] is True
        assert prof_data["is_bot_locked"] is True
        assert prof_data["is_bot_reason"] == "manual mark"
        assert prof_data["is_owner"] is False

        resp_owner_prof = await client.get(
            "/api/profiles/user/90001?scope=group", headers=headers
        )
        assert resp_owner_prof.status_code == 200
        assert (await resp_owner_prof.get_json())["is_owner"] is True

        # GET /api/memories returns bot fields in users list.
        resp_mem = await client.get("/api/memories", headers=headers)
        assert resp_mem.status_code == 200
        mem_users = (await resp_mem.get_json())["users"]
        u40001 = next(u for u in mem_users if u["user_id"] == "40001")
        assert u40001["is_bot"] is True
        assert u40001["is_bot_locked"] is True

        # Restore to human & unlock.
        resp_unset = await client.post(
            "/api/profiles/user/40001/bot-status",
            headers=headers,
            json={"is_bot": False, "locked": False, "reason": ""},
        )
        assert resp_unset.status_code == 200
        data_unset = await resp_unset.get_json()
        assert data_unset["is_bot"] is False
        assert data_unset["is_bot_locked"] is False


def test_webui_static_has_bot_controls_and_trace_labels() -> None:
    js_path = Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    js_text = js_path.read_text(encoding="utf-8")
    assert "filtered_bot_loop" in js_text
    assert "filtered_external_bot_cooldown" in js_text
    assert "buildBotStatusBar" in js_text
    assert "/bot-status" in js_text
    assert "标记为机器人" in js_text
    assert "恢复为真人" in js_text
    assert "恢复自动判定" in js_text
    # P1-1 regression: positional call to openChatMemberPopover & 401 button restore.
    assert "void openChatMemberPopover(\n            anchorEl," in js_text
    assert "openChatMemberPopover({" not in js_text
    assert "if (res.status === 401) {\n        btnEl.disabled = false;" in js_text


async def test_l1_stats_space_nickname_and_nested_reply_strip() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    base_ts = int(datetime(2026, 6, 1, 12, 0, 0, tzinfo=tz).timestamp())
    async with Database(":memory:") as db:
        store = MessageStore(db)
        await store.init()

        # 1) Nickname with spaces: @Foo Bar(40001) must be detected as @-trigger.
        await store.append_message(
            group_id="61001",
            user_id="10001",
            sender_name="Alice",
            role="user",
            content="@Foo Bar(40001) 查一下",
            created_at=base_ts,
        )
        await store.append_message(
            group_id="61001",
            user_id="40001",
            sender_name="Foo Bar",
            role="user",
            content="[回复 Alice: [图片: 截图] 哈哈] 收到喵！",
            created_at=base_ts + 3,
        )
        # 2) Quoted message contains @Foo Bar(40001) inside [回复 ...] -> must NOT
        #    count as a new @-trigger!
        await store.append_message(
            group_id="61001",
            user_id="10002",
            sender_name="Bob",
            role="user",
            content="[回复 Alice: [图片: x] @Foo Bar(40001) 旧消息] 普通评论",
            created_at=base_ts + 100,
        )
        # More messages with nested reply + share card tags to verify tail char '喵'.
        for idx in range(4):
            await store.append_message(
                group_id="61001",
                user_id="40001",
                sender_name="Foo Bar",
                role="user",
                content=(
                    f"[回复 Bob: [表情包: 笑] 哈哈] 回复{idx}喵~ [分享卡片: 标题]"
                ),
                created_at=base_ts + 200 + idx * 10,
            )

        stats = await store.get_group_user_behavior_stats(
            "61001", ["40001"], lookback_days=7, now=base_ts + 3600, tz=tz
        )
        s = stats["40001"]
        assert s["msg_count"] == 5
        assert s["at_trigger_count"] == 1  # quoted @Foo Bar(40001) ignored!
        assert s["fast_at_reply_rate"] == 1.0
        assert s["top_tail_char"] == "喵"
        assert s["top_tail_ratio"] == 1.0


async def test_l0_probe_runs_in_dry_run_dedupes_persisted_and_clears_on_close(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "l0_probe.db"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.trace.path = tmp_path / "trace.jsonl"
    cfg.napcat.dry_run_groups = ["88001"]

    bot = SpectraBot(cfg)
    async with bot:
        assert bot.adapter is not None
        assert bot.memory_store is not None
        calls: list[tuple[str, dict[str, Any]]] = []

        async def fake_call_action(action: str, **params: Any) -> dict[str, Any]:
            calls.append((action, params))
            return {"card": "OfficialBot", "is_robot": True}

        bot.adapter.bot.call_action = fake_call_action  # type: ignore[method-assign]

        # 1st probe in dry_run group -> MUST still execute read-only probe & persist.
        bot._schedule_member_robot_probe("88001", "45001", self_id="99999")
        await asyncio.gather(*list(bot._bg_tasks), return_exceptions=True)
        assert len(calls) == 1
        assert (await bot.memory_store.get_user_bot_status("45001"))[0] is True
        assert "45001" in bot._robot_probe_persisted

        # 2nd probe for same uid (cached True + already persisted) -> zero new tasks!
        bot._schedule_member_robot_probe("88001", "45001", self_id="99999")
        assert len(bot._bg_tasks) == 0
        assert len(calls) == 1

    # After close(), both sets are cleared.
    assert len(bot._robot_probe_inflight) == 0
    assert len(bot._robot_probe_persisted) == 0


async def test_consolidation_dedupes_bot_signal_and_filters_int_owner() -> None:
    cfg = AppConfig()
    cfg.memory.min_memory_confidence = 0.5
    async with Database(":memory:") as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, SessionConfig())
        await sess_store.init()
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()

        await mem_store.set_user_bot_status("40001", is_bot=True, reason="confirmed")
        base_ts = int(time.time()) - 60
        m1 = await msg_store.append_message(
            group_id="71001",
            user_id="40001",
            sender_name="ExtBot",
            role="user",
            content="机器人宣言",
            created_at=base_ts,
        )
        m2 = await msg_store.append_message(
            group_id="71001",
            user_id="40002",
            sender_name="Suspect",
            role="user",
            content="回复1",
            created_at=base_ts + 5,
        )

        # Integer owner_user_id (40001) must still be filtered as confirmed bot!
        extract_json = json.dumps(
            {
                "memory_ops": [
                    {
                        "action": "add",
                        "kind": "fact",
                        "content": "整型 owner 的 bot 记忆",
                        "owner_user_id": 40001,
                        "visibility": "group_only",
                        "confidence": 0.9,
                    }
                ],
                "jargon_ops": [],
            },
            ensure_ascii=False,
        )
        # Duplicate user_notes entries for 40002 in ONE episode -> count only once!
        observe_json = json.dumps(
            {
                "group_note": None,
                "user_notes": [
                    {"user_id": "40002", "note": "观察A", "bot_signal": "证据1"},
                    {"user_id": "40002", "note": "观察B", "bot_signal": "证据2"},
                ],
            },
            ensure_ascii=False,
        )
        llm = _FakeLLMClient([extract_json, observe_json])
        consolidator = MemoryConsolidator(
            config=cfg,
            message_store=msg_store,
            session_store=sess_store,
            memory_store=mem_store,
            llm_client=llm,  # type: ignore[arg-type]
        )
        ep = ClosedEpisode("group:71001", "71001", "", 1, m1, m2, base_ts + 10)
        res = await consolidator.consolidate_episode(ep)
        assert res.memories_added == 0
        assert await mem_store.list_active_memories(group_id="71001") == []
        # Deduped within single episode: evidence=1, NOT promoted to is_bot=True!
        is_bot, cnt, _, _ = await mem_store.get_user_bot_status("40002")
        assert (is_bot, cnt) == (False, 1)


async def test_filtered_bot_loop_does_not_reset_group_engagement(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot_eng.db"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.trace.path = tmp_path / "trace.jsonl"
    cfg.gate.external_bot_anti_loop_window_sec = 300.0

    director = _AlwaysReplyDirector()
    bot = SpectraBot(cfg, director_client=director)  # type: ignore[arg-type]
    async with bot:
        assert bot.memory_store is not None
        assert bot.message_store is not None
        assert bot.session_store is not None
        assert bot._gate is not None

        await bot.memory_store.set_user_bot_status("40001", is_bot=True, reason="bot")
        t0 = 1_750_000_000
        await bot.session_store.record_group_reply_target(
            "91001", is_dry_run=False, target_is_bot=True, replied_at=t0
        )

        engagements: list[str] = []
        orig_record = bot._gate.record_group_engagement

        def spy_record(gid: str) -> None:
            engagements.append(gid)
            orig_record(gid)

        bot._gate.record_group_engagement = spy_record  # type: ignore[method-assign]

        db_id = await bot.message_store.append_message(
            group_id="91001",
            user_id="40001",
            sender_name="ExtBot",
            role="user",
            content="@Bot ping",
            created_at=t0 + 30,
            platform_message_id="p_loop_1",
        )
        m = InboundMessage(
            db_id=db_id,
            message_id="p_loop_1",
            self_id="99999",
            group_id="91001",
            user_id="40001",
            sender_name="ExtBot",
            content="@Bot ping",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=t0 + 30,
        )
        await bot._process_director_batch_body("91001", (m,), trace_id="t_loop")
        assert engagements == []
