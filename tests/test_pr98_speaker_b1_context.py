"""PR #98 tests: Speaker B1 group context polish & non-Top-N newcomer persistence."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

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
from spectra.director import ReplyBrief
from spectra.gate import GateDecision
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage
from spectra.sessions import (
    SessionRecord,
    SessionStore,
    format_compacted_prefix_summary,
    format_director_dynamic_reminder,
)


async def _zero_sleep(_: float) -> None:
    await asyncio.sleep(0)


def test_compacted_prefix_summary_natural_format_no_brackets() -> None:
    summary = format_compacted_prefix_summary(
        active_topics=[
            SimpleNamespace(title="手冲咖啡", summary="大家在聊浅烘豆子的研磨度"),
            SimpleNamespace(title="周末爬山", summary=""),
        ],
        recent_archived_topics=[
            SimpleNamespace(title="午饭外卖", summary="最后都点了轻食沙拉"),
            SimpleNamespace(title="早起打卡", summary=""),
            SimpleNamespace(title="第三条应截断", summary="不应出现"),
        ],
    )
    assert summary.startswith("【之前聊到的前情】\n")
    assert "[活跃·" not in summary
    assert "[近期已结束·" not in summary
    assert "- 手冲咖啡：大家在聊浅烘豆子的研磨度" in summary
    assert "- 周末爬山" in summary
    assert "- 午饭外卖（已告一段落）：最后都点了轻食沙拉" in summary
    assert "- 早起打卡（已告一段落）" in summary
    assert "第三条应截断" not in summary
    assert format_compacted_prefix_summary([], []) == ""


@pytest.mark.asyncio
async def test_compacted_summary_in_system_no_fake_assistant_turn_and_prefix_stable(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "pr98_prefix.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        sess_store = SessionStore(
            db, msg_store, SessionConfig(timezone="Asia/Shanghai")
        )
        await msg_store.init()
        await sess_store.init()

        tz = ZoneInfo("Asia/Shanghai")
        ts1 = int(datetime(2026, 12, 22, 14, 20, tzinfo=tz).timestamp())
        m1 = await msg_store.append_message(
            group_id="g98",
            user_id="10001",
            sender_name="阿哲",
            role="user",
            content="刚泡了一杯手冲",
            created_at=ts1,
        )

        compacted = format_compacted_prefix_summary(
            active_topics=[SimpleNamespace(title="手冲咖啡", summary="讨论水温与研磨")]
        )
        session = SessionRecord(
            session_key="group:g98",
            episode_id=1,
            episode_start_id=0,
            window_start_id=m1,
            last_message_at=ts1,
            last_extracted_id=0,
            profile_snapshot="## 本群核心活跃成员印象\n- 阿哲(10001)：爱喝手冲",
            updated_at=ts1,
            injected_speaker_ids=("10001",),
            compacted_prefix_summary=compacted,
        )

        turn1 = await sess_store.build_director_group_messages(
            session=session,
            group_id="g98",
            system_prompt="你是群聊助手。",
            begin_dialogs=("你好", "嗨呀"),
            up_to_id=m1,
        )
        # Style examples & compacted summary live in system, zero fake turns.
        assert turn1[0]["role"] == "system"
        sys_text = turn1[0]["content"]
        assert "你是群聊助手。" in sys_text
        assert "<style-examples>" in sys_text
        assert "用户：你好\n回复：嗨呀" in sys_text
        assert "## 本群核心活跃成员印象" in sys_text
        assert "【之前聊到的前情】" in sys_text
        assert sys_text.index("<style-examples>") < sys_text.index(
            "## 本群核心活跃成员印象"
        )
        assert sys_text.index("## 本群核心活跃成员印象") < sys_text.index(
            "【之前聊到的前情】"
        )
        assert not any("已了解前情提要" in str(m.get("content", "")) for m in turn1)
        assert [m["role"] for m in turn1] == ["system", "user"]
        assert turn1[1]["content"] == "[14:20 #1] 阿哲: 刚泡了一杯手冲"

        # Turn 2 appends assistant + new user message -> prefix stays byte-identical.
        await msg_store.append_message(
            group_id="g98",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="香不香",
            created_at=ts1 + 5,
        )
        m2 = await msg_store.append_message(
            group_id="g98",
            user_id="10002",
            sender_name="小周",
            role="user",
            content="我也想喝",
            created_at=ts1 + 60,
        )
        turn2 = await sess_store.build_director_group_messages(
            session=session,
            group_id="g98",
            system_prompt="你是群聊助手。",
            begin_dialogs=("你好", "嗨呀"),
            up_to_id=m2,
        )
        assert turn2[:2] == turn1[:2]
        assert turn2[2] == {"role": "assistant", "content": "香不香"}
        assert turn2[3] == {"role": "user", "content": "[14:21 #3] 小周: 我也想喝"}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_group_speaker_name_format_and_collision_disambiguation(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "pr98_names.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        sess_store = SessionStore(
            db, msg_store, SessionConfig(timezone="Asia/Shanghai")
        )
        await msg_store.init()
        await sess_store.init()

        tz = ZoneInfo("Asia/Shanghai")
        ts = int(datetime(2026, 12, 22, 14, 22, tzinfo=tz).timestamp())

        # 1. Normal non-colliding + 2-digit suffix collision + 4-digit suffix collision
        #    + snapshot-predicted collision (only one of the pair speaks in window).
        m1 = await msg_store.append_message(
            group_id="g_col",
            user_id="100001",
            sender_name="独行侠",
            role="user",
            content="大家好",
            created_at=ts,
        )
        await msg_store.append_message(
            group_id="g_col",
            user_id="200011",
            sender_name="小明",
            role="user",
            content="我是11号小明",
            created_at=ts,
        )
        await msg_store.append_message(
            group_id="g_col",
            user_id="200022",
            sender_name="小明",
            role="user",
            content="我是22号小明",
            created_at=ts,
        )
        await msg_store.append_message(
            group_id="g_col",
            user_id="200011",
            sender_name="小明",
            role="user",
            content="我是11号小明再说一句",
            created_at=ts,
        )
        await msg_store.append_message(
            group_id="g_col",
            user_id="301299",
            sender_name="阿强",
            role="user",
            content="后两位都是99之A",
            created_at=ts,
        )
        await msg_store.append_message(
            group_id="g_col",
            user_id="303499",
            sender_name="阿强",
            role="user",
            content="后两位都是99之B",
            created_at=ts,
        )
        await msg_store.append_message(
            group_id="g_col",
            user_id="301299",
            sender_name="阿强",
            role="user",
            content="后两位都是99之A再说一句",
            created_at=ts,
        )
        m_last = await msg_store.append_message(
            group_id="g_col",
            user_id="400077",
            sender_name="小陈",
            role="user",
            content="群里还有另一个小陈在画像里",
            created_at=ts,
        )

        snapshot = (
            "## 本群核心活跃成员印象\n"
            "- 小陈(400077)：爱打球\n"
            "- 小陈(400088)：爱摄影\n"
            "- 独行侠(100001)：夜猫子"
        )
        session = SessionRecord(
            session_key="group:g_col",
            episode_id=1,
            episode_start_id=0,
            window_start_id=m1,
            last_message_at=ts,
            last_extracted_id=0,
            profile_snapshot=snapshot,
            updated_at=ts,
        )
        built = await sess_store.build_director_group_messages(
            session=session,
            group_id="g_col",
            system_prompt="人设",
            up_to_id=m_last,
        )
        lines = built[1]["content"].splitlines()
        assert lines == [
            "[14:22 #1] 独行侠: 大家好",
            "[14:22 #2] 小明: 我是11号小明",
            "[14:22 #3] 小明#22: 我是22号小明",
            "[14:22 #4] 小明#11: 我是11号小明再说一句",
            "[14:22 #5] 阿强: 后两位都是99之A",
            "[14:22 #6] 阿强#3499: 后两位都是99之B",
            "[14:22 #7] 阿强#1299: 后两位都是99之A再说一句",
            "[14:22 #8] 小陈#77: 群里还有另一个小陈在画像里",
        ]

        # 2. Fallback batch uses the exact same Speaker format + collision suffix.
        fb_session = SessionRecord(
            session_key="group:g_fb",
            episode_id=1,
            episode_start_id=0,
            window_start_id=999999,
            last_message_at=ts,
            last_extracted_id=0,
            profile_snapshot=snapshot,
            updated_at=ts,
        )
        fb_msgs = (
            SimpleNamespace(
                sender_name="独行侠",
                user_id="100001",
                content="兜底消息1",
                timestamp=ts,
            ),
            SimpleNamespace(
                sender_name="小陈",
                user_id="400077",
                content="兜底消息2",
                timestamp=ts,
            ),
        )
        fb_built = await sess_store.build_director_group_messages(
            session=fb_session,
            group_id="g_fb",
            system_prompt="人设",
            fallback_batch=fb_msgs,
        )
        assert fb_built[1]["content"] == (
            "[14:22] 独行侠: 兜底消息1\n[14:22] 小陈#77: 兜底消息2"
        )
    finally:
        await db.close()


def test_dynamic_reminder_chinese_datetime_full_year_and_no_english_tags() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    # 2026-12-22 is Tuesday (周二)
    ts = int(datetime(2026, 12, 22, 14, 22, tzinfo=tz).timestamp())
    topics = [SimpleNamespace(id=7, title="手冲咖啡")]

    # Without active topic
    rem_plain = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        target_sender="阿哲",
        target_timestamp=ts,
        reply_brief=ReplyBrief(intent="humor", avoid="别提价格"),
        reply_kind="initiation",
        mentioned_other_names=["小周"],
        active_other_bots=["外部机器人A"],
        recalled_memories=["阿哲喜欢浅烘"],
        sticker_nudge=True,
    )
    assert "现在是 2026-12-22 周二 14:22" in rem_plain
    assert "Current datetime:" not in rem_plain
    assert "Weekday:" not in rem_plain
    assert "候选消息：阿哲 (14:22)（可跳过；若开口，参考方向：玩梗吐槽）。" in rem_plain
    assert "(humor)" not in rem_plain
    assert "【回复对象】" not in rem_plain
    assert "- 注意避开：别提价格" in rem_plain
    assert (
        "- 身份提醒：本条提到其他群友 [小周]，不是说你，绝不认领或替其辩解。"
        in rem_plain
    )
    assert "外部机器人（仅背景参考" not in rem_plain
    assert (
        "相关记忆（仅背景参考，勿把他人特点套到自己头上）：\n- 阿哲喜欢浅烘"
        in rem_plain
    )
    assert "你只是旁观群友，默认不插话。" in rem_plain
    assert "任一点拿不准，就只输出 [NO_REPLY]。不要输出判断过程。" in rem_plain
    assert (
        "若决定开口：保持你当前人设的自然口吻，通常 1 条气泡为主，"
        "轻斗嘴或连击时最多 3 条，长度服从表达；"
        "说完就停，不向对方索取回答或查户口，允许自然的吐槽或反将式反问。" in rem_plain
    )
    assert (
        "若决定开口且适合配图：可在文字末尾另起一行加 &&通用画面动作&&"
        "（或只发一个 &&描述&&），表情标记另起一行，不占文字气泡。" in rem_plain
    )

    # With active topic merged into datetime line
    rem_topic = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        active_topics=topics,
        target_topic_id=7,
        target_sender="阿哲",
        reply_brief=ReplyBrief(intent="help"),
        reply_kind="mentioned",
    )
    assert "现在是 2026-12-22 周二 14:22（聊着：手冲咖啡）" in rem_topic
    assert "这句在接 阿哲 的话，帮忙解答。" in rem_topic
    assert "(help)" not in rem_topic
    assert (
        "对方在直接向你求助，可按需展开说明，口语自然不列清单，最多 1 个必要澄清问句。"
        in rem_topic
    )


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
    def __init__(self, reply: str = "收到") -> None:
        self.reply = reply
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
        return AgentResult(
            content=self.reply,
            messages=[*snapshot, {"role": "assistant", "content": self.reply}],
            steps=1,
            usage=TokenUsage(input_other=50, input_cached=10, output=5),
        )

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_director_non_top_n_newcomer_persists_across_consecutive_turns(
    tmp_path: Path,
) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    (prompts_dir / "default.md").write_text("你是群聊助手。", encoding="utf-8")
    cfg = AppConfig(
        db=DatabaseConfig(path=tmp_path / "pr98_newcomer.db"),
        napcat=NapCatConfig(bot_name="Bot"),
        llm=LLMConfig(api_key="test-key", base_url="http://127.0.0.1:1/v1"),
        session=SessionConfig(prompts_dir=prompts_dir, timezone="Asia/Shanghai"),
        gate=GateConfig(),
        memory=MemoryConfig(
            enabled=True,
            group_top_active_users=1,
            profile_synthesis_enabled=False,
        ),
        stickers=StickerConfig(enabled=False),
        vision=VisionConfig(enabled=False),
        diary=DiaryConfig(enabled=False),
        proactive=ProactiveConfig(enabled=False),
        trace=TraceConfig(enabled=False, path=tmp_path / "traces.jsonl"),
    )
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

        base_ts = 1_766_384_520  # 2025-12-22
        for i in range(4):
            await bot.message_store.append_message(
                group_id="g_new",
                user_id="u_top",
                sender_name="常驻群友",
                role="user",
                content=f"常驻历史发言{i}",
                created_at=base_ts - 300 + i,
            )
        await bot.memory_store.upsert_user_brief_profile(
            "u_top", "群内核心活跃成员", add_aliases=["常驻群友"], now=base_ts
        )
        await bot.memory_store.upsert_user_brief_profile(
            "u_rare", "偶尔冒泡的摄影大佬", add_aliases=["潜水摄影师"], now=base_ts
        )

        async def _trigger(
            uid: str, name: str, text: str, ts: int
        ) -> list[dict[str, Any]]:
            assert bot.message_store is not None
            mid = await bot.message_store.append_message(
                group_id="g_new",
                user_id=uid,
                sender_name=name,
                role="user",
                content=text,
                created_at=ts,
            )
            msg = InboundMessage(
                db_id=mid,
                message_id=f"pm-{mid}",
                group_id="g_new",
                user_id=uid,
                sender_name=name,
                content=text,
                timestamp=ts,
                is_mentioned_bot=True,
                starts_with_at_other=False,
                self_id="bot1",
            )
            decision = GateDecision(
                should_reply=True,
                reason="direct_mention",
                session_key="group:g_new",
                group_id="g_new",
                user_id=uid,
                self_id="bot1",
                messages=(msg,),
                reply_to_msg_id=None,
                batch_mentioned=True,
                shadow=False,
                effort="default",
            )
            assert await bot._handle_trigger(decision) is True
            return llm.captured_contexts[-1]

        # Turn 1: Top-1 member speaks -> frozen in system, NOT in newcomer reminder.
        ctx1 = await _trigger("u_top", "常驻群友", "开聊了", base_ts)
        sys1 = ctx1[0]["content"]
        assert "常驻群友(u_top)" in sys1
        assert "潜水摄影师(u_rare)" not in sys1
        assert "【新加入对话成员印象】" not in ctx1[-1]["content"]

        # Turn 2: Non-Top-1 member speaks -> injected in trailing <system-reminder>.
        ctx2 = await _trigger("u_rare", "潜水摄影师", "第一句冒泡", base_ts + 30)
        assert ctx2[0]["content"] == sys1
        assert "【新加入对话成员印象】" in ctx2[-1]["content"]
        assert "- 潜水摄影师(u_rare)：偶尔冒泡的摄影大佬" in ctx2[-1]["content"]

        # Turn 3: Non-Top-1 member speaks AGAIN -> STILL injected in trailing reminder!
        ctx3 = await _trigger("u_rare", "潜水摄影师", "第二句继续聊", base_ts + 60)
        assert ctx3[0]["content"] == sys1
        assert "【新加入对话成员印象】" in ctx3[-1]["content"]
        assert "- 潜水摄影师(u_rare)：偶尔冒泡的摄影大佬" in ctx3[-1]["content"]

        # Turn 4: Top-1 member speaks again -> NOT re-injected as newcomer.
        ctx4 = await _trigger("u_top", "常驻群友", "我也接一句", base_ts + 90)
        assert ctx4[0]["content"] == sys1
        assert "【新加入对话成员印象】" not in ctx4[-1]["content"]

        sess = await bot.session_store.get_or_create("group:g_new")
        assert sess.injected_speaker_ids == ("u_top",)
    finally:
        await bot.close()
