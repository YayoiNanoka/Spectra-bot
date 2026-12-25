"""Tests for 2-tier group profile injection, speaker tracking, and bot wiring."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spectra.bot import SpectraBot
from spectra.config import (
    AppConfig,
    DatabaseConfig,
    DiaryConfig,
    GateConfig,
    LLMConfig,
    MemoryConfig,
    NapCatConfig,
    ProactiveConfig,
    SessionConfig,
    StickerConfig,
    TraceConfig,
    VisionConfig,
)
from spectra.db import Database
from spectra.gate import GateDecision
from spectra.llm import AgentResult, TokenUsage
from spectra.memory import MemoryStore, format_mid_episode_user_reminder
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.sessions import SessionStore


async def _zero_sleep(_: float) -> None:
    await asyncio.sleep(0)


@dataclass
class _StubAdapter:
    sent: list[dict[str, Any]]

    def is_dry_run(self, group_id: str | None = None) -> bool:
        return False

    def is_group_muted(self, group_id: str | None = None) -> bool:
        return False

    def consume_unmute_anchor(self, group_id: str) -> None:
        return None

    async def send_reply(self, text: str, **kwargs: Any) -> None:
        self.sent.append({"text": text, **kwargs})

    async def shutdown(self) -> None:
        return None


class _CapturingLLM:
    def __init__(self, reply: str = "收到啦") -> None:
        self.reply = reply
        self.fail_next = False
        self.captured_contexts: list[list[dict[str, Any]]] = []

    async def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = (),
        effort: str = "default",
        session_key: str = "",
        scene: str = "",
    ) -> AgentResult:
        snapshot = [dict(m) for m in messages]
        self.captured_contexts.append(snapshot)
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("simulated LLM outage")
        return AgentResult(
            content=self.reply,
            messages=[*snapshot, {"role": "assistant", "content": self.reply}],
            steps=1,
            usage=TokenUsage(input_other=50, input_cached=10, output=8),
        )

    async def close(self) -> None:
        return None


def _make_config(
    tmp_path: Path,
    *,
    group_top_active_users: int = 2,
    profile_synthesis_enabled: bool = False,
) -> AppConfig:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    (prompts_dir / "default.md").write_text("你是小谱。", encoding="utf-8")
    return AppConfig(
        db=DatabaseConfig(path=tmp_path / "test.db"),
        session=SessionConfig(
            prompts_dir=prompts_dir,
            group_idle_timeout_minutes=30,
            group_hard_timeout_hours=2,
            datetime_system_prompt=False,
        ),
        trace=TraceConfig(path=tmp_path / "traces.jsonl"),
        napcat=NapCatConfig(bot_name="小谱"),
        vision=VisionConfig(enabled=False),
        gate=GateConfig(),
        llm=LLMConfig(model="stub-model"),
        stickers=StickerConfig(enabled=False),
        diary=DiaryConfig(enabled=False),
        proactive=ProactiveConfig(enabled=False),
        memory=MemoryConfig(
            enabled=True,
            consolidation_enabled=False,
            profile_synthesis_enabled=profile_synthesis_enabled,
            group_top_active_users=group_top_active_users,
            group_top_users_window_days=14,
            profile_min_message_chars=2,
        ),
    )


async def test_render_group_snapshot_with_top_users_and_privacy(tmp_path: Path) -> None:
    db = Database(tmp_path / "mem.db")
    await db.connect()
    try:
        mem = MemoryStore(db, MemoryConfig())
        await mem.init()

        await mem.upsert_group_profile_summary(
            "g1",
            "【氛围】活跃技术群\n【话题】Python与咖啡",
            last_source_msg_id=10,
            now=1000,
        )
        await mem.upsert_user_brief_profile(
            "u1",
            "爱折腾异步框架的后端老哥",
            add_aliases=["阿哲"],
            now=1000,
        )
        await mem.upsert_user_detailed_profile(
            "u1",
            "PRIVATE_DETAILED_SECRET_U1",
            now=1000,
        )
        await mem.patch_user_profile(
            "u1",
            private_notes="PRIVATE_NOTES_SECRET_U1",
            now=1000,
        )
        await mem.upsert_user_brief_profile(
            "u2",
            "每天喝美式的早起打工人",
            add_aliases=["小明"],
            now=1000,
        )
        # u3 has only private data and no public brief -> must be skipped
        await mem.upsert_user_detailed_profile(
            "u3",
            "PRIVATE_ONLY_U3",
            now=1000,
        )

        snapshot, included = await mem.render_group_snapshot_with_top_users(
            "g1", ["u2", "u3", "u1", "u2"]
        )
        assert included == ("u2", "u1")
        assert "## 当前群聊画像" in snapshot
        assert "## 本群核心活跃成员印象" in snapshot
        idx_u2 = snapshot.index("- 小明(u2)：每天喝美式的早起打工人")
        idx_u1 = snapshot.index("- 阿哲(u1)：爱折腾异步框架的后端老哥")
        assert idx_u2 < idx_u1
        assert "PRIVATE_DETAILED_SECRET_U1" not in snapshot
        assert "PRIVATE_NOTES_SECRET_U1" not in snapshot
        assert "PRIVATE_ONLY_U3" not in snapshot

        reminder = format_mid_episode_user_reminder([("老王(u4)", "摄影爱好者")])
        assert "<system-reminder>" in reminder
        assert "</system-reminder>" in reminder
        assert "【新加入对话成员印象】" in reminder
        assert "- 老王(u4)：摄影爱好者" in reminder
        assert format_mid_episode_user_reminder([]) == ""
    finally:
        await db.close()


async def test_session_store_injected_speaker_ids_lifecycle(tmp_path: Path) -> None:
    db = Database(tmp_path / "sess.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(
            db,
            msg_store,
            SessionConfig(
                group_idle_timeout_minutes=10,
                group_hard_timeout_hours=1,
            ),
        )
        await sess_store.init()

        m1_id = await msg_store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="阿哲",
            role="user",
            content="大家好呀",
            created_at=1_700_000_000,
        )
        b1 = [
            InboundMessage(
                db_id=m1_id,
                message_id="pm1",
                group_id="g1",
                user_id="u1",
                sender_name="阿哲",
                content="大家好呀",
                timestamp=1_700_000_000,
                is_mentioned_bot=True,
                starts_with_at_other=False,
                self_id="bot1",
            )
        ]

        async def _loader_ep1() -> tuple[str, tuple[str, ...]]:
            return "SNAP_EP1", ("u1", "u2")

        res1 = await sess_store.resolve_episode(
            session_key="group:g1",
            group_id="g1",
            user_id="u1",
            batch_messages=b1,
            profile_loader=_loader_ep1,
        )
        assert res1.session.injected_speaker_ids == ("u1", "u2")

        merged = await sess_store.record_injected_speakers(
            "group:g1", ["u2", "u3", "u3"], now=1_700_000_060
        )
        assert merged == ("u1", "u2", "u3")

        # Continuing episode preserves injected_speaker_ids
        m2_id = await msg_store.append_message(
            group_id="g1",
            user_id="u3",
            sender_name="小王",
            role="user",
            content="我也来了",
            created_at=1_700_000_120,
        )
        b2 = [
            InboundMessage(
                db_id=m2_id,
                message_id="pm2",
                group_id="g1",
                user_id="u3",
                sender_name="小王",
                content="我也来了",
                timestamp=1_700_000_120,
                is_mentioned_bot=True,
                starts_with_at_other=False,
                self_id="bot1",
            )
        ]
        res2 = await sess_store.resolve_episode(
            session_key="group:g1",
            group_id="g1",
            user_id="u3",
            batch_messages=b2,
            profile_loader=_loader_ep1,
        )
        assert res2.new_episode is False
        assert res2.session.injected_speaker_ids == ("u1", "u2", "u3")

        # New episode (after hard timeout) resets injected_speaker_ids cleanly
        m3_id = await msg_store.append_message(
            group_id="g1",
            user_id="u4",
            sender_name="小李",
            role="user",
            content="隔天新话题",
            created_at=1_700_010_000,
        )
        b3 = [
            InboundMessage(
                db_id=m3_id,
                message_id="pm3",
                group_id="g1",
                user_id="u4",
                sender_name="小李",
                content="隔天新话题",
                timestamp=1_700_010_000,
                is_mentioned_bot=True,
                starts_with_at_other=False,
                self_id="bot1",
            )
        ]

        async def _loader_ep2() -> tuple[str, tuple[str, ...]]:
            return "SNAP_EP2", ("u4",)

        res3 = await sess_store.resolve_episode(
            session_key="group:g1",
            group_id="g1",
            user_id="u4",
            batch_messages=b3,
            profile_loader=_loader_ep2,
        )
        assert res3.new_episode is True
        assert res3.session.profile_snapshot == "SNAP_EP2"
        assert res3.session.injected_speaker_ids == ("u4",)
    finally:
        await db.close()


async def test_bot_two_tier_group_injection_and_episode_reset(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, group_top_active_users=2)
    llm = _CapturingLLM()
    adapter = _StubAdapter(sent=[])
    bot = SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        adapter=adapter,  # type: ignore[arg-type]
        sleep_fn=_zero_sleep,
    )
    await bot.start()
    try:
        assert bot.message_store is not None
        assert bot.memory_store is not None
        assert bot.session_store is not None

        base_ts = 1_700_000_000
        # Seed activity: u1 (5 msgs) > u2 (4 msgs) > u3 (1 msg)
        for i in range(5):
            await bot.message_store.append_message(
                group_id="g1",
                user_id="u1",
                sender_name="阿哲",
                role="user",
                content=f"阿哲发言第{i}条测试内容",
                created_at=base_ts - 300 + i,
            )
        for i in range(4):
            await bot.message_store.append_message(
                group_id="g1",
                user_id="u2",
                sender_name="小明",
                role="user",
                content=f"小明发言第{i}条测试内容",
                created_at=base_ts - 200 + i,
            )
        await bot.message_store.append_message(
            group_id="g1",
            user_id="u3",
            sender_name="新同学",
            role="user",
            content="新同学偶尔冒泡测试",
            created_at=base_ts - 100,
        )

        # Seed profiles (including private secrets that must NEVER leak into group)
        await bot.memory_store.upsert_group_profile_summary(
            "g1", "【氛围】轻松幽默的开发群", last_source_msg_id=5, now=base_ts
        )
        await bot.memory_store.upsert_user_brief_profile(
            "u1", "群里的代码主力", add_aliases=["阿哲"], now=base_ts
        )
        await bot.memory_store.upsert_user_detailed_profile(
            "u1", "DM_SECRET_U1_NEVER_LEAK", now=base_ts
        )
        await bot.memory_store.upsert_user_brief_profile(
            "u2", "热心答疑的咖啡控", add_aliases=["小明"], now=base_ts
        )
        await bot.memory_store.upsert_user_brief_profile(
            "u3", "低调潜水但懂摄影", add_aliases=["新同学"], now=base_ts
        )
        await bot.memory_store.upsert_user_detailed_profile(
            "u3", "DM_SECRET_U3_NEVER_LEAK", now=base_ts
        )
        await bot.memory_store.patch_user_profile(
            "u3", private_notes="PRIVATE_NOTE_U3_NEVER_LEAK", now=base_ts
        )

        async def _trigger_group_msg(
            uid: str, name: str, content: str, ts: int
        ) -> list[dict[str, Any]]:
            assert bot.message_store is not None
            mid = await bot.message_store.append_message(
                group_id="g1",
                user_id=uid,
                sender_name=name,
                role="user",
                content=content,
                created_at=ts,
            )
            msg = InboundMessage(
                db_id=mid,
                message_id=f"pm-{mid}",
                group_id="g1",
                user_id=uid,
                sender_name=name,
                content=content,
                timestamp=ts,
                is_mentioned_bot=True,
                starts_with_at_other=False,
                self_id="bot1",
            )
            decision = GateDecision(
                should_reply=True,
                reason="direct_mention",
                session_key="group:g1",
                group_id="g1",
                user_id=uid,
                self_id="bot1",
                messages=(msg,),
                reply_to_msg_id=None,
                batch_mentioned=True,
                shadow=False,
                effort="default",
            )
            ok = await bot._handle_trigger(decision)
            assert ok is True
            return llm.captured_contexts[-1]

        # Turn 1 (Ep 1 start): u1 speaks -> Tier 1 preloads Top-2 (u1, u2), no Tier 2
        ctx1 = await _trigger_group_msg("u1", "阿哲", "小谱在吗？", base_ts)
        sys1 = ctx1[0]["content"]
        assert "## 当前群聊画像" in sys1
        assert "## 本群核心活跃成员印象" in sys1
        assert sys1.index("阿哲(u1)") < sys1.index("小明(u2)")
        assert "新同学(u3)" not in sys1
        assert "DM_SECRET_U1_NEVER_LEAK" not in sys1
        assert "【新加入对话成员印象】" not in ctx1[-1]["content"]

        # Turn 2 (Ep 1 mid-episode): u3 joins -> Tier 2 injects u3 ONCE; sys frozen!
        ctx2 = await _trigger_group_msg("u3", "新同学", "我也来聊聊", base_ts + 60)
        assert ctx2[0]["content"] == sys1  # Byte-identical KV-cache prefix!
        assert "【新加入对话成员印象】" in ctx2[-1]["content"]
        assert "- 新同学(u3)：低调潜水但懂摄影" in ctx2[-1]["content"]
        assert "DM_SECRET_U3_NEVER_LEAK" not in ctx2[-1]["content"]
        assert "PRIVATE_NOTE_U3_NEVER_LEAK" not in ctx2[-1]["content"]

        # Turn 3 (Ep 1 continued, Director mode): u3 is non-Top-N and reminders are
        # ephemeral (not persisted in chat history), so u3 stays injected per-turn
        # without mutating system prefix or polluting injected_speaker_ids!
        ctx3 = await _trigger_group_msg("u3", "新同学", "再补一句", base_ts + 120)
        assert ctx3[0]["content"] == sys1
        assert "【新加入对话成员印象】" in ctx3[-1]["content"]
        assert "- 新同学(u3)：低调潜水但懂摄影" in ctx3[-1]["content"]

        sess_ep1 = await bot.session_store.get_or_create("group:g1")
        assert sess_ep1.injected_speaker_ids == ("u1", "u2")

        # Turn 4 (idle reset > 3h no active topics): resets injected_speaker_ids
        ep2_ts = base_ts + 4 * 3600
        ctx4 = await _trigger_group_msg("u1", "阿哲", "新一轮讨论开始", ep2_ts)
        assert "【新加入对话成员印象】" not in ctx4[-1]["content"]
        sess_ep2 = await bot.session_store.get_or_create("group:g1")
        assert sess_ep2.episode_start_id == 0
        assert sess_ep2.window_start_id > sess_ep1.window_start_id
        assert sess_ep2.injected_speaker_ids == ("u1", "u2")

        # Turn 5 (Ep 2 mid-episode): u3 speaks again -> freshly injected once in Ep 2!
        ctx5 = await _trigger_group_msg("u3", "新同学", "新回合冒泡", ep2_ts + 60)
        assert ctx5[0]["content"] == ctx4[0]["content"]
        assert "【新加入对话成员印象】" in ctx5[-1]["content"]
        assert "- 新同学(u3)：低调潜水但懂摄影" in ctx5[-1]["content"]
    finally:
        await bot.close()


async def test_bot_wires_and_closes_profile_synthesis_manager_cleanly(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, profile_synthesis_enabled=True)
    llm = _CapturingLLM()
    adapter = _StubAdapter(sent=[])
    bot = SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        adapter=adapter,  # type: ignore[arg-type]
        sleep_fn=_zero_sleep,
    )
    await bot.start()
    try:
        assert isinstance(bot.profile_synthesizer, ProfileSynthesisManager)
        assert bot.profile_synthesizer._task is not None
        assert not bot.profile_synthesizer._task.done()
    finally:
        await bot.close()

    assert bot.profile_synthesizer is not None
    assert bot.profile_synthesizer._task is None


async def test_bot_failed_llm_turn_does_not_mark_newcomer_injected(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, group_top_active_users=1)
    llm = _CapturingLLM()
    adapter = _StubAdapter(sent=[])
    bot = SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        adapter=adapter,  # type: ignore[arg-type]
        sleep_fn=_zero_sleep,
    )
    await bot.start()
    try:
        assert bot.message_store is not None
        assert bot.memory_store is not None
        assert bot.session_store is not None

        base_ts = 1_700_000_000
        for i in range(3):
            await bot.message_store.append_message(
                group_id="g1",
                user_id="u1",
                sender_name="阿哲",
                role="user",
                content=f"阿哲发言第{i}条测试内容",
                created_at=base_ts - 200 + i,
            )
        await bot.memory_store.upsert_user_brief_profile(
            "u1", "群里的代码主力", add_aliases=["阿哲"], now=base_ts
        )
        await bot.memory_store.upsert_user_brief_profile(
            "u2", "偶尔冒泡的摄影师", add_aliases=["小陈"], now=base_ts
        )

        async def _send(uid: str, name: str, content: str, ts: int) -> bool:
            assert bot.message_store is not None
            mid = await bot.message_store.append_message(
                group_id="g1",
                user_id=uid,
                sender_name=name,
                role="user",
                content=content,
                created_at=ts,
            )
            msg = InboundMessage(
                db_id=mid,
                message_id=f"pm-{mid}",
                group_id="g1",
                user_id=uid,
                sender_name=name,
                content=content,
                timestamp=ts,
                is_mentioned_bot=True,
                starts_with_at_other=False,
                self_id="bot1",
            )
            decision = GateDecision(
                should_reply=True,
                reason="direct_mention",
                session_key="group:g1",
                group_id="g1",
                user_id=uid,
                self_id="bot1",
                messages=(msg,),
                reply_to_msg_id=None,
                batch_mentioned=True,
                shadow=False,
                effort="default",
            )
            return await bot._handle_trigger(decision)

        # Turn 1: u1 starts episode (Top-1 preloaded: u1)
        assert await _send("u1", "阿哲", "先开个头", base_ts) is True

        # Turn 2: newcomer u2 speaks, LLM fails -> u2 must NOT be marked injected
        llm.fail_next = True
        assert await _send("u2", "小陈", "我也来说一句", base_ts + 30) is False
        assert "【新加入对话成员印象】" in llm.captured_contexts[-1][-1]["content"]
        sess_after_fail = await bot.session_store.get_or_create("group:g1")
        assert sess_after_fail.injected_speaker_ids == ("u1",)

        # Turn 3: u2 speaks again, LLM succeeds -> reminder IS injected; in Director
        # mode injected_speaker_ids stays scoped to frozen Top-N snapshot members.
        assert await _send("u2", "小陈", "刚刚网络断了重发", base_ts + 60) is True
        assert "【新加入对话成员印象】" in llm.captured_contexts[-1][-1]["content"]
        assert (
            "- 小陈(u2)：偶尔冒泡的摄影师" in llm.captured_contexts[-1][-1]["content"]
        )
        sess_after_ok = await bot.session_store.get_or_create("group:g1")
        assert sess_after_ok.injected_speaker_ids == ("u1",)
    finally:
        await bot.close()
