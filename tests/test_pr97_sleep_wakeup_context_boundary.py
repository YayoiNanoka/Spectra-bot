"""Regression tests for PR #97: sleep wakeup context boundary cutoff."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from helpers_director import FakeDirectorClient

from spectra.bot import SpectraBot
from spectra.config import AppConfig, SleepConfig, last_completed_sleep_end_ts
from spectra.director import DirectorDecision, DirectorMessageUpdate, DirectorResult
from spectra.llm import AgentResult, TokenUsage
from spectra.napcat import InboundMessage

TZ = ZoneInfo("Asia/Shanghai")


def _ts(year: int, month: int, day: int, hour: int, minute: int) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=TZ).timestamp())


@dataclass
class _StubMsg:
    db_id: int
    timestamp: int


class _FakeLLM:
    def __init__(self, reply: str = "早安呀") -> None:
        self.reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    async def close(self) -> None:
        return None

    async def run_tool_loop(
        self, messages: list[dict[str, Any]], **_kwargs: Any
    ) -> AgentResult:
        self.calls.append(list(messages))
        return AgentResult(
            content=self.reply,
            model="fake-speaker",
            steps=1,
            usage=TokenUsage(),
            messages=[*messages, {"role": "assistant", "content": self.reply}],
        )


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._ms: Any = None
        self._ts = _ts(2026, 5, 2, 8, 22)

    async def send_reply(
        self, text: str, *, group_id: str | None, user_id: str, **kw: Any
    ) -> int:
        self.sent.append({"text": text, "reply_to_msg_id": kw.get("reply_to_msg_id")})
        self._ts += 1
        uid = kw.get("self_id", "999999") if group_id is not None else user_id
        assert self._ms is not None
        return await self._ms.append_message(
            group_id=group_id,
            user_id=uid,
            sender_name="Spectra",
            role="assistant",
            content=text,
            created_at=self._ts,
        )

    async def shutdown(self) -> None:
        return None

    async def close(self) -> None:
        return None


def _make_cfg(
    tmp_path: Path,
    *,
    sleep_enabled: bool = True,
    start_time: str = "03:45",
    end_time: str = "08:00",
    max_msgs: int = 200,
    keep_msgs: int = 25,
) -> AppConfig:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.session.timezone = "Asia/Shanghai"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.session.prompts_dir.mkdir(parents=True, exist_ok=True)
    (cfg.session.prompts_dir / "default.md").write_text(
        "你是测试群聊助手。", encoding="utf-8"
    )
    cfg.session.group_context_max_messages = max_msgs
    cfg.session.group_context_keep_messages = keep_msgs
    cfg.session.group_idle_reset_no_active_hours = 3.0
    cfg.session.group_idle_reset_hard_hours = 6.0
    cfg.director.natural_batch_debounce_sec = 0.0
    cfg.director.recall_top_k = 0
    cfg.gate.group_debounce_sec = 0.01
    cfg.gate.private_debounce_sec = 0.01
    cfg.gate.max_batch_wait_sec = 0.05
    cfg.memory.enabled = False
    cfg.diary.enabled = False
    cfg.proactive.enabled = False
    cfg.stickers.enabled = False
    cfg.sleep.enabled = sleep_enabled
    cfg.sleep.start_time = start_time
    cfg.sleep.end_time = end_time
    cfg.sleep.nightly_context_reset_enabled = True
    cfg.sleep.nightly_context_reset_time = "03:45"
    return cfg


async def _insert_user_msg(
    bot: SpectraBot,
    group_id: str,
    user_id: str,
    sender: str,
    content: str,
    ts: int,
    platform_id: str,
) -> int:
    assert bot.message_store is not None
    return await bot.message_store.append_message(
        group_id=group_id,
        user_id=user_id,
        sender_name=sender,
        role="user",
        content=content,
        platform_message_id=platform_id,
        created_at=ts,
    )


async def _push_group_msg(
    bot: SpectraBot,
    group_id: str,
    user_id: str,
    sender: str,
    content: str,
    ts: int,
    platform_id: str,
    *,
    mentioned: bool = False,
) -> int:
    db_id = await _insert_user_msg(
        bot, group_id, user_id, sender, content, ts, platform_id
    )
    msg = InboundMessage(
        group_id=group_id,
        user_id=user_id,
        self_id="999999",
        sender_name=sender,
        message_id=platform_id,
        content=content,
        timestamp=ts,
        is_mentioned_bot=mentioned,
        starts_with_at_other=False,
        db_id=db_id,
    )
    await bot._handle_inbound_message(msg)
    return db_id


# ---------------------------------------------------------------------------
# 1. Pure function: last_completed_sleep_end_ts
# ---------------------------------------------------------------------------


def test_last_completed_sleep_end_ts_same_day_overnight_and_disabled() -> None:
    same_day = SleepConfig(enabled=True, start_time="03:45", end_time="08:00")
    assert last_completed_sleep_end_ts(same_day, _ts(2026, 5, 2, 2, 0), TZ) == _ts(
        2026, 5, 1, 8, 0
    )
    assert last_completed_sleep_end_ts(same_day, _ts(2026, 5, 2, 5, 0), TZ) == _ts(
        2026, 5, 1, 8, 0
    )
    assert last_completed_sleep_end_ts(same_day, _ts(2026, 5, 2, 7, 59), TZ) == _ts(
        2026, 5, 1, 8, 0
    )
    assert last_completed_sleep_end_ts(same_day, _ts(2026, 5, 2, 8, 0), TZ) == _ts(
        2026, 5, 2, 8, 0
    )
    assert last_completed_sleep_end_ts(same_day, _ts(2026, 5, 2, 10, 0), TZ) == _ts(
        2026, 5, 2, 8, 0
    )
    # String timezone also supported
    assert last_completed_sleep_end_ts(
        same_day, _ts(2026, 5, 2, 10, 0), "Asia/Shanghai"
    ) == _ts(2026, 5, 2, 8, 0)

    overnight = SleepConfig(enabled=True, start_time="23:30", end_time="07:30")
    assert last_completed_sleep_end_ts(overnight, _ts(2026, 5, 2, 2, 0), TZ) == _ts(
        2026, 5, 1, 7, 30
    )
    assert last_completed_sleep_end_ts(overnight, _ts(2026, 5, 2, 7, 29), TZ) == _ts(
        2026, 5, 1, 7, 30
    )
    assert last_completed_sleep_end_ts(overnight, _ts(2026, 5, 2, 7, 30), TZ) == _ts(
        2026, 5, 2, 7, 30
    )
    assert last_completed_sleep_end_ts(overnight, _ts(2026, 5, 2, 10, 0), TZ) == _ts(
        2026, 5, 2, 7, 30
    )
    assert last_completed_sleep_end_ts(overnight, _ts(2026, 5, 2, 23, 45), TZ) == _ts(
        2026, 5, 2, 7, 30
    )

    disabled = SleepConfig(enabled=False, start_time="03:45", end_time="08:00")
    assert last_completed_sleep_end_ts(disabled, _ts(2026, 5, 2, 10, 0), TZ) is None

    equal = SleepConfig(enabled=True, start_time="08:00", end_time="08:00")
    assert last_completed_sleep_end_ts(equal, _ts(2026, 5, 2, 10, 0), TZ) is None

    # DST boundary check (America/New_York spring-forward & fall-back):
    # result must always be <= now_ts and use UTC timestamp comparison.
    ny = ZoneInfo("America/New_York")
    dst_cfg = SleepConfig(enabled=True, start_time="01:00", end_time="02:30")
    spring_0315 = int(datetime(2026, 3, 8, 3, 15, tzinfo=ny).timestamp())
    res_spring = last_completed_sleep_end_ts(dst_cfg, spring_0315, ny)
    assert res_spring is not None and res_spring <= spring_0315

    fall_cfg = SleepConfig(enabled=True, start_time="00:00", end_time="01:30")
    fall_0115_fold1 = int(datetime(2026, 11, 1, 1, 15, fold=1, tzinfo=ny).timestamp())
    fall_0130_fold0 = int(datetime(2026, 11, 1, 1, 30, fold=0, tzinfo=ny).timestamp())
    assert last_completed_sleep_end_ts(fall_cfg, fall_0115_fold1, ny) == fall_0130_fold0


# ---------------------------------------------------------------------------
# 2. Full production incident simulation across all 3 context entry points
# ---------------------------------------------------------------------------


async def test_production_incident_sleep_images_blocked_all_three_entrances(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path, sleep_enabled=True, start_time="03:45", end_time="08:00")
    now_box = [_ts(2026, 5, 2, 2, 30)]
    llm = _FakeLLM(reply="早上好呀，豆浆油条挺香的")
    adapter = _FakeAdapter()

    sleep_msg_ids: list[int] = []

    def _dir_handler(kw: dict[str, Any]) -> DirectorResult:
        pending = kw.get("pending_messages") or []
        latest = pending[-1]
        if "豆浆油条" in str(latest.get("content", "")):
            # Intentionally try to pull a 07:58 sleep message into promote_new
            # to verify min_assign_ts rejects pre-wakeup messages.
            updates = [
                DirectorMessageUpdate(
                    msg_id=int(latest["id"]),
                    topic_op="promote_new",
                    seed_msg_ids=(sleep_msg_ids[-1],),
                    title="早餐讨论",
                    summary="讨论早饭吃什么",
                )
            ]
            return DirectorResult(
                message_updates=updates,
                decision=DirectorDecision(
                    action="reply",
                    target_msg_id=int(latest["id"]),
                    should_quote=False,
                    effort="default",
                    reason="join_breakfast",
                ),
                model="fake-director",
            )
        return DirectorResult(
            message_updates=[],
            decision=DirectorDecision(action="ignore", reason="morning_chatter"),
            model="fake-director",
        )

    director = FakeDirectorClient(_dir_handler)
    bot = SpectraBot(
        cfg,
        llm_client=llm,
        director_client=director,
        adapter=adapter,
        wall_clock_fn=lambda: float(now_box[0]),
    )
    async with bot:
        assert bot.session_store is not None
        assert bot.message_store is not None
        assert bot.topic_store is not None
        adapter._ms = bot.message_store
        gid = "g_prod"
        skey = f"group:{gid}"

        # 02:30 pre-sleep activity so session exists
        pre_id = await _insert_user_msg(
            bot, gid, "u1", "甲", "夜宵吃完了", _ts(2026, 5, 2, 2, 30), "pre-1"
        )
        await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(pre_id, _ts(2026, 5, 2, 2, 30))],
            now=_ts(2026, 5, 2, 2, 30),
        )

        # 03:45 nightly context reset
        now_box[0] = _ts(2026, 5, 2, 3, 45)
        await bot.run_nightly_context_reset_once(now_ts=now_box[0], force=True)
        sess_after_nightly = await bot.session_store.get_or_create(skey)
        assert sess_after_nightly.last_message_at == 0
        extracted_before_sleep = sess_after_nightly.last_extracted_id

        # 04:00 - 07:58 insert 20 sleep bare [图片] messages
        for i in range(20):
            # Spread across 04:00..07:58 (last several within 1h of 08:05!)
            msg_ts = _ts(2026, 5, 2, 4, 0) + int(i * (238 * 60 / 19))
            mid = await _insert_user_msg(
                bot,
                gid,
                f"u{(i % 3) + 1}",
                f"夜猫{i % 3}",
                "[图片]",
                msg_ts,
                f"sleep-img-{i}",
            )
            sleep_msg_ids.append(mid)

        # 08:05 two normal post-wake messages (Director ignores)
        now_box[0] = _ts(2026, 5, 2, 8, 5)
        wake_id_1 = await _push_group_msg(
            bot,
            gid,
            "u1",
            "甲",
            "早安大家今天起得好早",
            _ts(2026, 5, 2, 8, 5),
            "wake-1",
        )
        await bot.wait_director_idle(gid)
        wake_id_2 = await _push_group_msg(
            bot,
            gid,
            "u2",
            "乙",
            "今天吃啥呀大家说说",
            _ts(2026, 5, 2, 8, 5) + 20,
            "wake-2",
        )
        await bot.wait_director_idle(gid)

        # Entrance 2 & 3 at 08:05: Director must see ZERO sleep [图片]
        assert len(director.calls) >= 2
        for call in director.calls:
            hist_contents = [m["content"] for m in call.get("history_messages", [])]
            unass_contents = [m["content"] for m in call.get("unassigned_messages", [])]
            assert "[图片]" not in hist_contents
            assert "[图片]" not in unass_contents

        # 08:22 trigger Speaker reply
        now_box[0] = _ts(2026, 5, 2, 8, 22)
        reply_trigger_id = await _push_group_msg(
            bot,
            gid,
            "u3",
            "丙",
            "豆浆油条走起",
            _ts(2026, 5, 2, 8, 22),
            "wake-3",
        )
        await bot.wait_director_idle(gid)

        # Entrance 2 & 3 at 08:22: Director sees 08:05 chat, ZERO sleep [图片]
        last_dir_call = director.calls[-1]
        dir_hist_ids = {m["id"] for m in last_dir_call.get("history_messages", [])}
        dir_unass_ids = {m["id"] for m in last_dir_call.get("unassigned_messages", [])}
        dir_unass_all_ids = dir_unass_ids | set(
            last_dir_call.get("unassigned_msg_ids", [])
        )
        assert not (dir_hist_ids & set(sleep_msg_ids))
        assert not (dir_unass_all_ids & set(sleep_msg_ids))
        assert wake_id_1 in dir_hist_ids
        assert wake_id_2 in dir_hist_ids
        assert wake_id_1 in dir_unass_all_ids
        assert wake_id_2 in dir_unass_all_ids

        # Verify promote_new rejected the 07:58 sleep message via min_assign_ts
        sleep_last_rec = await bot.message_store.get_message(sleep_msg_ids[-1])
        assert sleep_last_rec is not None and sleep_last_rec.topic_id is None

        # Entrance 1: Speaker received ZERO sleep [图片], BOTH 08:05 messages preserved
        assert len(llm.calls) == 1
        speaker_text = "\n".join(
            str(m.get("content", "")) for m in llm.calls[0] if m.get("role") != "system"
        )
        assert "[图片]" not in speaker_text
        assert "早安大家" in speaker_text
        assert "今天吃啥" in speaker_text
        assert "豆浆油条走起" in speaker_text

        # Session state: window_start_id == wake_id_1 (NOT reply_trigger_id),
        # and last_extracted_id was NOT advanced past sleep messages!
        sess_after_reply = await bot.session_store.get_or_create(skey)
        assert sess_after_reply.window_start_id == wake_id_1
        assert sess_after_reply.window_start_id < reply_trigger_id
        assert sess_after_reply.last_extracted_id == extracted_before_sleep

        # Trace records continuity_reason / reset_reason == "sleep_wakeup"
        trace_lines = [
            json.loads(line)
            for line in cfg.trace.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        speaker_traces = [
            t for t in trace_lines if t.get("continuity_reason") == "sleep_wakeup"
        ]
        assert len(speaker_traces) == 1


# ---------------------------------------------------------------------------
# 3. Branch B: active session (last_message_at > 0 before sleep) crossing wakeup
# ---------------------------------------------------------------------------


async def test_active_session_crossing_sleep_wakeup_clears_compacted_summary(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path)
    llm = _FakeLLM()
    adapter = _FakeAdapter()
    director = FakeDirectorClient()
    bot = SpectraBot(cfg, llm_client=llm, director_client=director, adapter=adapter)
    async with bot:
        assert bot.session_store is not None and bot.db is not None
        gid = "g_active"
        skey = f"group:{gid}"
        pre_ts = _ts(2026, 5, 2, 2, 0)
        pre_id = await _insert_user_msg(
            bot, gid, "u1", "甲", "睡前聊两句", pre_ts, "p1"
        )
        st_init = await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(pre_id, pre_ts)],
            now=pre_ts,
        )
        assert st_init.reset_reason == "initial"
        # Seed a stale compacted_prefix_summary to verify sleep_wakeup clears it
        await bot.db.execute(
            "UPDATE sessions SET compacted_prefix_summary = ? WHERE session_key = ?",
            ("昨晚旧话题压缩摘要", skey),
        )
        before_sess = await bot.session_store.get_or_create(skey)
        extracted_before = before_sess.last_extracted_id

        # Sleep messages 04:30 & 07:50
        await _insert_user_msg(
            bot, gid, "u2", "乙", "[图片]", _ts(2026, 5, 2, 4, 30), "s1"
        )
        await _insert_user_msg(
            bot, gid, "u2", "乙", "[图片]", _ts(2026, 5, 2, 7, 50), "s2"
        )

        # Post-wake messages: 08:05 (ignored) and 08:12 (triggers Speaker)
        wake_1 = await _insert_user_msg(
            bot, gid, "u1", "甲", "醒了醒了", _ts(2026, 5, 2, 8, 5), "w1"
        )
        wake_2 = await _insert_user_msg(
            bot, gid, "u3", "丙", "今天晴天", _ts(2026, 5, 2, 8, 12), "w2"
        )
        wake_ts = _ts(2026, 5, 2, 8, 0)
        st_wake = await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(wake_2, _ts(2026, 5, 2, 8, 12))],
            sleep_wakeup_ts=wake_ts,
            now=_ts(2026, 5, 2, 8, 12),
        )
        assert st_wake.reset_reason == "sleep_wakeup"
        assert st_wake.reset_triggered is True
        assert st_wake.compacted is False
        assert st_wake.session.window_start_id == wake_1
        assert st_wake.session.compacted_prefix_summary == ""
        assert st_wake.session.last_extracted_id == extracted_before

        # Next post-wake message at 08:15 should continue without re-triggering
        wake_3 = await _insert_user_msg(
            bot, gid, "u1", "甲", "出门买咖啡", _ts(2026, 5, 2, 8, 15), "w3"
        )
        st_next = await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(wake_3, _ts(2026, 5, 2, 8, 15))],
            sleep_wakeup_ts=wake_ts,
            now=_ts(2026, 5, 2, 8, 15),
        )
        assert st_next.reset_reason == "continue"
        assert st_next.session.window_start_id == wake_1


# ---------------------------------------------------------------------------
# 4. Cached Director anchor trims pre-wake messages & sleep_wakeup > idle
# ---------------------------------------------------------------------------


async def test_director_cached_anchor_and_pending_idle_precedence(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path)
    bot = SpectraBot(
        cfg,
        llm_client=_FakeLLM(),
        director_client=FakeDirectorClient(),
        adapter=_FakeAdapter(),
    )
    async with bot:
        assert bot.session_store is not None
        gid = "g_anchor"
        skey = f"group:{gid}"
        m_pre = await _insert_user_msg(
            bot, gid, "u1", "甲", "睡前消息", _ts(2026, 5, 2, 2, 0), "a1"
        )
        m_sleep = await _insert_user_msg(
            bot, gid, "u2", "乙", "[图片]", _ts(2026, 5, 2, 6, 0), "a2"
        )
        m_wake1 = await _insert_user_msg(
            bot, gid, "u1", "甲", "早上好", _ts(2026, 5, 2, 8, 5), "a3"
        )
        m_wake2 = await _insert_user_msg(
            bot, gid, "u2", "乙", "去上班", _ts(2026, 5, 2, 8, 10), "a4"
        )
        wake_ts = _ts(2026, 5, 2, 8, 0)

        # Simulate stale cached anchor pointing to pre-sleep message
        bot._director_window_start_id[gid] = m_pre
        rows = await bot._resolve_director_history_rows(
            group_id=gid,
            session_key=skey,
            batch_min_id=m_wake2,
            batch_ts=_ts(2026, 5, 2, 8, 10),
            batch_len=1,
            active_topics=(),
            sleep_wakeup_ts=wake_ts,
        )
        assert [r.id for r in rows] == [m_wake1]
        assert bot._director_window_start_id[gid] == m_wake1

        # Simulate stale cached anchor when there are NO post-wake messages yet
        bot._director_window_start_id[gid] = m_sleep
        rows_empty = await bot._resolve_director_history_rows(
            group_id=gid,
            session_key=skey,
            batch_min_id=m_wake1,
            batch_ts=_ts(2026, 5, 2, 8, 5),
            batch_len=1,
            active_topics=(),
            sleep_wakeup_ts=wake_ts,
        )
        assert rows_empty == []
        assert bot._director_window_start_id[gid] == m_wake1

        # Pending idle reset passed while session window_start_id < wake_floor_id:
        # sleep_wakeup must take priority and NOT advance last_extracted_id.
        assert bot.db is not None
        await bot.session_store.get_or_create(skey, now=_ts(2026, 5, 2, 3, 45))
        await bot.db.execute(
            "UPDATE sessions SET window_start_id=?, last_message_at=0, "
            "last_extracted_id=? WHERE session_key=?",
            (m_sleep, m_pre, skey),
        )
        st = await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(m_wake2, _ts(2026, 5, 2, 8, 10))],
            pending_idle_reset_reason="idle_no_active",
            sleep_wakeup_ts=wake_ts,
            now=_ts(2026, 5, 2, 8, 10),
        )
        assert st.reset_reason == "sleep_wakeup"
        assert st.session.window_start_id == m_wake1
        assert st.session.last_extracted_id == m_pre


# ---------------------------------------------------------------------------
# 5. Daytime 3h/6h idle reset & block compaction unaffected when sleep enabled
# ---------------------------------------------------------------------------


async def test_daytime_idle_reset_and_block_compaction_zero_regression(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path, sleep_enabled=True, max_msgs=6, keep_msgs=2)
    bot = SpectraBot(
        cfg,
        llm_client=_FakeLLM(),
        director_client=FakeDirectorClient(),
        adapter=_FakeAdapter(),
    )
    async with bot:
        assert bot.session_store is not None
        gid = "g_day"
        skey = f"group:{gid}"
        wake_ts = _ts(2026, 5, 2, 8, 0)
        t_start = _ts(2026, 5, 2, 9, 0)
        ids = [
            await _insert_user_msg(
                bot, gid, "u1", "甲", f"白天消息{i}", t_start + i * 10, f"d{i}"
            )
            for i in range(7)
        ]

        st0 = await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(ids[0], t_start)],
            sleep_wakeup_ts=wake_ts,
            now=t_start,
        )
        assert st0.reset_reason == "initial"

        # Exceed max_msgs=6 -> block_compact
        st_compact = await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(ids[-1], t_start + 60)],
            sleep_wakeup_ts=wake_ts,
            now=t_start + 60,
        )
        assert st_compact.reset_reason == "block_compact"
        assert st_compact.compacted is True
        assert st_compact.session.window_start_id == ids[-2]

        # +3.5h daytime idle with no active topics -> idle_no_active
        t_idle3 = t_start + 60 + int(3.5 * 3600)
        m_idle3 = await _insert_user_msg(
            bot, gid, "u1", "甲", "下午好", t_idle3, "d_idle3"
        )
        st_idle3 = await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(m_idle3, t_idle3)],
            active_topics=(),
            sleep_wakeup_ts=wake_ts,
            now=t_idle3,
        )
        assert st_idle3.reset_reason == "idle_no_active"
        assert st_idle3.session.window_start_id == m_idle3


# ---------------------------------------------------------------------------
# 6. promote_new min_created_at enforcement (3+1 succeeds without sleep msg;
#    2+1 rejected when below promote_min_messages after filtering)
# ---------------------------------------------------------------------------


async def test_promote_new_enforces_min_assign_ts_across_both_cases(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path)
    bot = SpectraBot(
        cfg,
        llm_client=_FakeLLM(),
        director_client=FakeDirectorClient(),
        adapter=_FakeAdapter(),
    )
    async with bot:
        assert bot.topic_store is not None and bot.message_store is not None
        gid = "g_promo"
        skey = f"group:{gid}"
        wake_ts = _ts(2026, 5, 2, 8, 0)

        m_sleep = await _insert_user_msg(
            bot, gid, "u1", "甲", "[图片]", _ts(2026, 5, 2, 7, 58), "ps1"
        )
        m_w1 = await _insert_user_msg(
            bot, gid, "u1", "甲", "早安1", _ts(2026, 5, 2, 8, 5), "pw1"
        )
        m_w2 = await _insert_user_msg(
            bot, gid, "u2", "乙", "早安2", _ts(2026, 5, 2, 8, 6), "pw2"
        )
        m_w3 = await _insert_user_msg(
            bot, gid, "u3", "丙", "早安3", _ts(2026, 5, 2, 8, 7), "pw3"
        )

        # Case A: 2 post-wake + 1 sleep (total 3, promote_min_messages=3) -> rejected
        res_reject = await bot.topic_store.apply_director_updates(
            skey,
            [
                DirectorMessageUpdate(
                    msg_id=m_w2,
                    topic_op="promote_new",
                    seed_msg_ids=(m_sleep, m_w1),
                    title="凑数话题",
                    summary="睡眠消息凑数不应通过",
                )
            ],
            current_seq=4,
            min_assign_ts=wake_ts,
            promote_min_messages=3,
            now=_ts(2026, 5, 2, 8, 8),
        )
        assert res_reject.promoted_topics == []
        assert res_reject.ignored_updates == 1
        for mid in (m_sleep, m_w1, m_w2):
            rec = await bot.message_store.get_message(mid)
            assert rec is not None and rec.topic_id is None

        # Case B: 3 post-wake + 1 sleep -> topic promoted with ONLY the 3 post-wake msgs
        res_ok = await bot.topic_store.apply_director_updates(
            skey,
            [
                DirectorMessageUpdate(
                    msg_id=m_w3,
                    topic_op="promote_new",
                    seed_msg_ids=(m_sleep, m_w1, m_w2),
                    title="早间闲聊",
                    summary="正常早间三条消息",
                )
            ],
            current_seq=4,
            min_assign_ts=wake_ts,
            promote_min_messages=3,
            now=_ts(2026, 5, 2, 8, 8),
        )
        assert len(res_ok.promoted_topics) == 1
        tid = res_ok.promoted_topics[0].id
        sleep_rec = await bot.message_store.get_message(m_sleep)
        assert sleep_rec is not None and sleep_rec.topic_id is None
        for mid in (m_w1, m_w2, m_w3):
            rec = await bot.message_store.get_message(mid)
            assert rec is not None and rec.topic_id == tid


# ---------------------------------------------------------------------------
# 7. Recalled first morning msg must not trigger false daytime sleep_wakeup;
#    Branch B compacts when post-wake backlog exceeds group_context_max_messages
# ---------------------------------------------------------------------------


async def test_recalled_first_morning_msg_no_false_sleep_wakeup(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path)
    bot = SpectraBot(
        cfg,
        llm_client=_FakeLLM(),
        director_client=FakeDirectorClient(),
        adapter=_FakeAdapter(),
    )
    async with bot:
        assert bot.session_store is not None and bot.db is not None
        gid = "g_recall"
        skey = f"group:{gid}"
        wake_ts = _ts(2026, 5, 2, 8, 0)

        m_w1 = await _insert_user_msg(
            bot, gid, "u1", "甲", "早安第一条", _ts(2026, 5, 2, 8, 5), "r1"
        )
        m_w2 = await _insert_user_msg(
            bot, gid, "u2", "乙", "早安第二条", _ts(2026, 5, 2, 8, 10), "r2"
        )
        st0 = await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(m_w1, _ts(2026, 5, 2, 8, 5))],
            sleep_wakeup_ts=wake_ts,
            now=_ts(2026, 5, 2, 8, 5),
        )
        assert st0.session.window_start_id == m_w1

        # Seed daytime compacted summary and keep chat active before recall
        await bot.db.execute(
            "UPDATE sessions SET compacted_prefix_summary = ?, last_message_at = ? "
            "WHERE session_key = ?",
            ("上午话题压缩摘要", _ts(2026, 5, 2, 13, 50), skey),
        )
        # First morning message gets recalled at 14:00
        await bot.db.execute("UPDATE messages SET recalled = 1 WHERE id = ?", (m_w1,))

        m_aft = await _insert_user_msg(
            bot, gid, "u1", "甲", "下午继续聊", _ts(2026, 5, 2, 14, 2), "r3"
        )
        st_aft = await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(m_aft, _ts(2026, 5, 2, 14, 2))],
            sleep_wakeup_ts=wake_ts,
            now=_ts(2026, 5, 2, 14, 2),
        )
        assert st_aft.reset_reason == "continue"
        assert st_aft.session.compacted_prefix_summary == "上午话题压缩摘要"
        assert m_w2 > m_w1


async def test_branch_b_sleep_wakeup_compacts_over_max_post_wake_backlog(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path, max_msgs=6, keep_msgs=2)
    bot = SpectraBot(
        cfg,
        llm_client=_FakeLLM(),
        director_client=FakeDirectorClient(),
        adapter=_FakeAdapter(),
    )
    async with bot:
        assert bot.session_store is not None
        gid = "g_branch_b_compact"
        skey = f"group:{gid}"
        pre_ts = _ts(2026, 5, 2, 2, 0)
        pre_id = await _insert_user_msg(bot, gid, "u1", "甲", "睡前", pre_ts, "b0")
        st_init = await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(pre_id, pre_ts)],
            now=pre_ts,
        )
        extracted_before = st_init.session.last_extracted_id

        # Sleep message + 10 post-wake messages (> max_msgs=6)
        await _insert_user_msg(
            bot, gid, "u2", "乙", "[图片]", _ts(2026, 5, 2, 6, 0), "bs1"
        )
        wake_ids = [
            await _insert_user_msg(
                bot,
                gid,
                "u1",
                "甲",
                f"醒后消息{i}",
                _ts(2026, 5, 2, 8, 5) + i * 10,
                f"bw{i}",
            )
            for i in range(10)
        ]

        wake_ts = _ts(2026, 5, 2, 8, 0)
        last_ts = _ts(2026, 5, 2, 8, 5) + 90
        st_wake = await bot.session_store.prepare_director_group_context(
            session_key=skey,
            group_id=gid,
            batch_messages=[_StubMsg(wake_ids[-1], last_ts)],
            sleep_wakeup_ts=wake_ts,
            now=last_ts,
        )
        assert st_wake.reset_reason == "sleep_wakeup"
        assert st_wake.compacted is True
        assert st_wake.session.window_start_id == wake_ids[-2]
        assert st_wake.session.last_extracted_id == extracted_before
