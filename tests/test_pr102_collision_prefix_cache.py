"""PR #102 tests: Causal prefix-invariant collision suffixes for KV prefix cache."""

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
from spectra.gate import GateDecision
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage
from spectra.sessions import SessionRecord, SessionStore


async def _zero_sleep(_: float) -> None:
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_causal_collision_suffix_preserves_turn1_prefix_byte_for_byte(
    tmp_path: Path,
) -> None:
    """Scenario 1: Late-arriving colliding speaker never rewrites Turn 1 history."""
    db = Database(tmp_path / "pr102_s1.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        sess_store = SessionStore(
            db, msg_store, SessionConfig(timezone="Asia/Shanghai")
        )
        await msg_store.init()
        await sess_store.init()

        tz = ZoneInfo("Asia/Shanghai")
        ts1 = int(datetime(2026, 12, 24, 9, 48, tzinfo=tz).timestamp())
        ts2 = int(datetime(2026, 12, 24, 11, 35, tzinfo=tz).timestamp())

        # Turn 1: only uid_a ("小云") speaks.
        m1 = await msg_store.append_message(
            group_id="g_s1",
            user_id="100111",
            sender_name="小云",
            role="user",
            content="早上好呀",
            created_at=ts1,
        )
        session = SessionRecord(
            session_key="group:g_s1",
            episode_id=1,
            episode_start_id=0,
            window_start_id=m1,
            last_message_at=ts1,
            last_extracted_id=0,
            profile_snapshot="## 本群核心活跃成员印象\n- 小云(100111)：常驻水群",
            updated_at=ts1,
        )
        turn1 = await sess_store.build_director_group_messages(
            session=session,
            group_id="g_s1",
            system_prompt="你是群聊助手。",
            up_to_id=m1,
        )
        assert turn1[1] == {"role": "user", "content": "[09:48 #1] 小云: 早上好呀"}

        # Assistant replies, then Turn 2 adds colliding uid_b ("小云") + uid_a again.
        await msg_store.append_message(
            group_id="g_s1",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="早呀",
            created_at=ts1 + 10,
        )
        await msg_store.append_message(
            group_id="g_s1",
            user_id="100222",
            sender_name="小云",
            role="user",
            content="我也来冒泡了",
            created_at=ts2,
        )
        m3 = await msg_store.append_message(
            group_id="g_s1",
            user_id="100111",
            sender_name="小云",
            role="user",
            content="居然撞名了",
            created_at=ts2 + 60,
        )
        turn2 = await sess_store.build_director_group_messages(
            session=session,
            group_id="g_s1",
            system_prompt="你是群聊助手。",
            up_to_id=m3,
        )

        # Prefix (system + Turn 1 user message) must be byte-identical!
        assert turn2[:2] == turn1[:2]
        assert turn2[2] == {"role": "assistant", "content": "早呀"}
        assert turn2[3] == {
            "role": "user",
            "content": (
                "[11:35 #3] 小云#22: 我也来冒泡了\n[11:36 #4] 小云#11: 居然撞名了"
            ),
        }
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_snapshot_preexisting_collision_is_stable_from_first_message(
    tmp_path: Path,
) -> None:
    """Scenario 2: Pre-existing snapshot collision gets suffixes from msg 0."""
    db = Database(tmp_path / "pr102_s2.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        sess_store = SessionStore(
            db, msg_store, SessionConfig(timezone="Asia/Shanghai")
        )
        await msg_store.init()
        await sess_store.init()

        tz = ZoneInfo("Asia/Shanghai")
        ts1 = int(datetime(2026, 12, 24, 10, 0, tzinfo=tz).timestamp())
        ts2 = int(datetime(2026, 12, 24, 10, 5, tzinfo=tz).timestamp())

        snapshot = (
            "## 本群核心活跃成员印象\n"
            "- 小云(100111)：爱喝奶茶\n"
            "- 小云(100222)：爱打游戏"
        )
        m1 = await msg_store.append_message(
            group_id="g_snap",
            user_id="100111",
            sender_name="小云",
            role="user",
            content="第一句",
            created_at=ts1,
        )
        session = SessionRecord(
            session_key="group:g_snap",
            episode_id=1,
            episode_start_id=0,
            window_start_id=m1,
            last_message_at=ts1,
            last_extracted_id=0,
            profile_snapshot=snapshot,
            updated_at=ts1,
        )
        turn1 = await sess_store.build_director_group_messages(
            session=session,
            group_id="g_snap",
            system_prompt="人设",
            up_to_id=m1,
        )
        assert turn1[1] == {"role": "user", "content": "[10:00 #1] 小云#11: 第一句"}

        await msg_store.append_message(
            group_id="g_snap",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="收到",
            created_at=ts1 + 5,
        )
        m2 = await msg_store.append_message(
            group_id="g_snap",
            user_id="100222",
            sender_name="小云",
            role="user",
            content="第二句",
            created_at=ts2,
        )
        turn2 = await sess_store.build_director_group_messages(
            session=session,
            group_id="g_snap",
            system_prompt="人设",
            up_to_id=m2,
        )
        assert turn2[:2] == turn1[:2]
        assert turn2[3] == {"role": "user", "content": "[10:05 #3] 小云#22: 第二句"}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_third_speaker_last2_and_last4_escalation_never_rewrites_history(
    tmp_path: Path,
) -> None:
    """Scenario 3: 3rd speaker last2->last4 escalation never rewrites history."""
    db = Database(tmp_path / "pr102_s3.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        sess_store = SessionStore(
            db, msg_store, SessionConfig(timezone="Asia/Shanghai")
        )
        await msg_store.init()
        await sess_store.init()

        tz = ZoneInfo("Asia/Shanghai")
        t1 = int(datetime(2026, 12, 24, 9, 0, tzinfo=tz).timestamp())
        t2 = int(datetime(2026, 12, 24, 9, 10, tzinfo=tz).timestamp())
        t3 = int(datetime(2026, 12, 24, 9, 20, tzinfo=tz).timestamp())
        t4 = int(datetime(2026, 12, 24, 9, 30, tzinfo=tz).timestamp())

        # Turn 1: uid_a ("100111") alone -> no suffix
        m1 = await msg_store.append_message(
            group_id="g_esc",
            user_id="100111",
            sender_name="小云",
            role="user",
            content="我是A",
            created_at=t1,
        )
        session = SessionRecord(
            session_key="group:g_esc",
            episode_id=1,
            episode_start_id=0,
            window_start_id=m1,
            last_message_at=t1,
            last_extracted_id=0,
            profile_snapshot="",
            updated_at=t1,
        )
        turn1 = await sess_store.build_director_group_messages(
            session=session, group_id="g_esc", system_prompt="人设", up_to_id=m1
        )
        assert turn1[1]["content"] == "[09:00 #1] 小云: 我是A"

        # Turn 2: uid_b ("100222") arrives -> #last2 suffices (#22 / #11)
        await msg_store.append_message(
            group_id="g_esc",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="嗨A",
            created_at=t1 + 5,
        )
        await msg_store.append_message(
            group_id="g_esc",
            user_id="100222",
            sender_name="小云",
            role="user",
            content="我是B",
            created_at=t2,
        )
        m2 = await msg_store.append_message(
            group_id="g_esc",
            user_id="100111",
            sender_name="小云",
            role="user",
            content="A再说一句",
            created_at=t2 + 60,
        )
        turn2 = await sess_store.build_director_group_messages(
            session=session, group_id="g_esc", system_prompt="人设", up_to_id=m2
        )
        assert turn2[:2] == turn1[:2]
        assert turn2[3]["content"] == (
            "[09:10 #3] 小云#22: 我是B\n[09:11 #4] 小云#11: A再说一句"
        )

        # Turn 3: uid_c ("100311") shares last2 "11" with uid_a -> escalates to #last4
        await msg_store.append_message(
            group_id="g_esc",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="两位好",
            created_at=t2 + 65,
        )
        await msg_store.append_message(
            group_id="g_esc",
            user_id="100311",
            sender_name="小云",
            role="user",
            content="我是C",
            created_at=t3,
        )
        m3 = await msg_store.append_message(
            group_id="g_esc",
            user_id="100111",
            sender_name="小云",
            role="user",
            content="A又来了",
            created_at=t3 + 60,
        )
        turn3 = await sess_store.build_director_group_messages(
            session=session, group_id="g_esc", system_prompt="人设", up_to_id=m3
        )
        # All earlier turns (system + Turn 1 + assistant + Turn 2) stay byte-identical!
        assert turn3[:4] == turn2[:4]
        assert turn3[5]["content"] == (
            "[09:20 #6] 小云#0311: 我是C\n[09:21 #7] 小云#0111: A又来了"
        )

        # Turn 4: uid_d ("990111") shares last4 "0111" with uid_a -> full #uid
        await msg_store.append_message(
            group_id="g_esc",
            user_id="bot",
            sender_name="Bot",
            role="assistant",
            content="三位好",
            created_at=t3 + 65,
        )
        m4 = await msg_store.append_message(
            group_id="g_esc",
            user_id="990111",
            sender_name="小云",
            role="user",
            content="我是D",
            created_at=t4,
        )
        turn4 = await sess_store.build_director_group_messages(
            session=session, group_id="g_esc", system_prompt="人设", up_to_id=m4
        )
        assert turn4[:6] == turn3[:6]
        assert turn4[7]["content"] == "[09:30 #9] 小云#990111: 我是D"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_fallback_batch_and_empty_messages_are_causal(tmp_path: Path) -> None:
    """Fallback batch tracks collisions causally; empty messages don't pollute state."""
    db = Database(tmp_path / "pr102_fb.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        sess_store = SessionStore(
            db, msg_store, SessionConfig(timezone="Asia/Shanghai")
        )
        await msg_store.init()
        await sess_store.init()

        tz = ZoneInfo("Asia/Shanghai")
        ts = int(datetime(2026, 12, 24, 14, 0, tzinfo=tz).timestamp())
        session = SessionRecord(
            session_key="group:g_fb",
            episode_id=1,
            episode_start_id=0,
            window_start_id=999999,
            last_message_at=ts,
            last_extracted_id=0,
            profile_snapshot="",
            updated_at=ts,
        )
        fb_msgs = (
            SimpleNamespace(
                sender_name="小云", user_id="100111", content="   ", timestamp=ts
            ),
            SimpleNamespace(
                sender_name="小云", user_id="100222", content="第一条非空", timestamp=ts
            ),
            SimpleNamespace(
                sender_name="小云", user_id="100111", content="第二条非空", timestamp=ts
            ),
        )
        built = await sess_store.build_director_group_messages(
            session=session,
            group_id="g_fb",
            system_prompt="人设",
            fallback_batch=fb_msgs,
        )
        assert built[1]["content"] == (
            "[14:00] 小云: 第一条非空\n[14:00] 小云#11: 第二条非空"
        )
    finally:
        await db.close()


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
async def test_bot_end_to_end_prefix_stability_and_target_sender_suffix(
    tmp_path: Path,
) -> None:
    """End-to-end: history prefix stays byte-identical & target_sender matches."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    (prompts_dir / "default.md").write_text("你是群聊助手。", encoding="utf-8")
    cfg = AppConfig(
        db=DatabaseConfig(path=tmp_path / "pr102_e2e.db"),
        napcat=NapCatConfig(bot_name="Bot"),
        llm=LLMConfig(api_key="test-key", base_url="http://127.0.0.1:1/v1"),
        session=SessionConfig(prompts_dir=prompts_dir, timezone="Asia/Shanghai"),
        gate=GateConfig(),
        memory=MemoryConfig(enabled=False),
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
        tz = ZoneInfo("Asia/Shanghai")
        t1 = int(datetime(2026, 12, 24, 9, 48, tzinfo=tz).timestamp())
        t2 = int(datetime(2026, 12, 24, 11, 35, tzinfo=tz).timestamp())
        t3 = int(datetime(2026, 12, 24, 11, 36, tzinfo=tz).timestamp())

        async def _trigger(
            uid: str, name: str, text: str, ts: int
        ) -> list[dict[str, Any]]:
            assert bot.message_store is not None
            mid = await bot.message_store.append_message(
                group_id="g_e2e",
                user_id=uid,
                sender_name=name,
                role="user",
                content=text,
                created_at=ts,
            )
            msg = InboundMessage(
                db_id=mid,
                message_id=f"pm-{mid}",
                group_id="g_e2e",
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
                session_key="group:g_e2e",
                group_id="g_e2e",
                user_id=uid,
                self_id="bot1",
                messages=(msg,),
                reply_to_msg_id=None,
                batch_mentioned=True,
                shadow=False,
                effort="default",
            )
            assert await bot._handle_trigger(decision) is True
            await bot.message_store.append_message(
                group_id="g_e2e",
                user_id="bot1",
                sender_name="Bot",
                role="assistant",
                content=llm.reply,
                created_at=ts + 1,
            )
            return llm.captured_contexts[-1]

        # Turn 1: uid_a ("100111", "小云") speaks alone -> no suffix
        ctx1 = await _trigger("100111", "小云", "早安", t1)
        assert ctx1[1]["content"].startswith(
            "[09:48 #1] 小云: 早安\n\n<system-reminder>"
        )
        assert "这句在接 #1 小云 (09:48) 的话" in ctx1[1]["content"]

        # Turn 2: uid_b ("100222", "小云") joins -> Turn 1 history stays "小云",
        # Turn 2 user message & <system-reminder> both use "小云#22".
        ctx2 = await _trigger("100222", "小云", "我也来了", t2)
        assert ctx2[0] == ctx1[0]
        assert ctx2[1] == {"role": "user", "content": "[09:48 #1] 小云: 早安"}
        assert ctx2[2] == {"role": "assistant", "content": "收到"}
        assert ctx2[3]["content"].startswith(
            "[11:35 #3] 小云#22: 我也来了\n\n<system-reminder>"
        )
        assert "这句在接 #3 小云#22 (11:35) 的话" in ctx2[3]["content"]

        # Turn 3: uid_a ("100111", "小云") speaks again -> Turn 1 & Turn 2 history stay
        # byte-identical, Turn 3 user message & <system-reminder> both use "小云#11".
        ctx3 = await _trigger("100111", "小云", "撞名啦", t3)
        assert ctx3[:3] == ctx2[:3]
        assert ctx3[3] == {"role": "user", "content": "[11:35 #3] 小云#22: 我也来了"}
        assert ctx3[4] == {"role": "assistant", "content": "收到"}
        assert ctx3[5]["content"].startswith(
            "[11:36 #5] 小云#11: 撞名啦\n\n<system-reminder>"
        )
        assert "这句在接 #5 小云#11 (11:36) 的话" in ctx3[5]["content"]
    finally:
        await bot.close()
