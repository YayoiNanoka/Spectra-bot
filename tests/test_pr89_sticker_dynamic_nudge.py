"""Tests for PR #89: dynamic sticker prompt nudge with cooldown & probability gate."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from spectra.bot import SpectraBot
from spectra.config import (
    DEFAULT_STICKER_USAGE_PROMPT,
    HOT_RELOAD_FIELDS_BY_SECTION,
    HOT_RELOAD_STICKERS_FIELDS,
    AppConfig,
    StickerConfig,
    config_change_requires_restart,
    save_config,
)
from spectra.db import Database
from spectra.director import DirectorDecision, DirectorResult, ReplyBrief
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage
from spectra.sessions import format_director_dynamic_reminder
from spectra.stickers import StickerRecord


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)
        await asyncio.sleep(0)


@dataclass
class _FakeUsage:
    input_other: int = 10
    input_cached: int = 5
    output: int = 12


@dataclass
class _FakeLLMResult:
    content: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 1
    usage: _FakeUsage = field(default_factory=_FakeUsage)


class _FakeLLM:
    def __init__(self, replies: list[str] | str = "收到啦。") -> None:
        self._replies = [replies] if isinstance(replies, str) else list(replies)
        self.calls: list[list[dict[str, Any]]] = []

    async def run_tool_loop(
        self, messages: list[dict[str, Any]], **kw: Any
    ) -> _FakeLLMResult:
        self.calls.append(list(messages))
        text = self._replies[min(len(self.calls) - 1, len(self._replies) - 1)]
        return _FakeLLMResult(content=text, messages=list(messages))

    async def shutdown(self) -> None:
        return None

    async def close(self) -> None:
        return None


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._ms: MessageStore | None = None
        self.wall_ts = 1_700_000_100

    def is_group_muted(self, group_id: str) -> bool:
        return False

    def consume_unmute_anchor(self, group_id: str) -> Any:
        return None

    async def send_reply(self, text: str, **kw: Any) -> int | None:
        self.sent.append({"text": text, **kw})
        if self._ms is not None and kw.get("group_id") is not None:
            stickers = kw.get("stickers") or ()
            media = [
                {"kind": "sticker", "description": getattr(s, "description", "")}
                for s in stickers
            ]
            return await self._ms.append_message(
                group_id=kw["group_id"],
                user_id=kw.get("self_id") or "bot1",
                sender_name="Bot",
                role="assistant",
                content=text,
                created_at=self.wall_ts,
                media=media,
            )
        return None

    async def start(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    async def close(self) -> None:
        return None


class _FakeDir:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.calls: list[dict[str, Any]] = []
        self.is_configured = True

    async def evaluate(self, **kw: Any) -> DirectorResult:
        self.calls.append(kw)
        return self._fn(kw)

    async def shutdown(self) -> None:
        return None

    async def close(self) -> None:
        return None


class _FakeStickerStore:
    def __init__(
        self,
        *,
        has_stickers: bool = True,
        resolved: list[StickerRecord] | None = None,
    ) -> None:
        self.has_stickers = has_stickers
        self.has_enabled_calls = 0
        self.resolve_calls: list[list[str]] = []
        self.used_ids: list[int] = []
        self._resolved = list(resolved or [])

    async def has_enabled_stickers(
        self, *, group_id: str | None = None, user_id: str = ""
    ) -> bool:
        del group_id, user_id
        self.has_enabled_calls += 1
        return self.has_stickers

    async def resolve_stickers_for_queries(
        self, queries: list[str], **kw: Any
    ) -> list[StickerRecord]:
        del kw
        self.resolve_calls.append(list(queries))
        return list(self._resolved)

    async def record_used(self, sticker_ids: list[int]) -> None:
        self.used_ids.extend(sticker_ids)


def _msg(
    db_id: int,
    group_id: str = "g_nudge",
    user_id: str = "u1",
    content: str = "今天发生件超好笑的事",
    *,
    mentioned: bool = False,
    msg_id: str | None = None,
    ts: int = 1_700_000_100,
) -> InboundMessage:
    return InboundMessage(
        db_id=db_id,
        message_id=msg_id or f"pm_{db_id}",
        self_id="bot1",
        group_id=group_id,
        user_id=user_id,
        sender_name=f"User_{user_id}",
        content=content,
        is_mentioned_bot=mentioned,
        starts_with_at_other=False,
        timestamp=ts,
        reply_to_message_id=None,
    )


async def _make_bot(
    tmp_path: Path,
    dir_fn: Any,
    replies: list[str] | str = "哈哈太真实了",
    *,
    sticker_overrides: dict[str, Any] | None = None,
    rand_values: list[float] | None = None,
    dry_run: bool = False,
) -> tuple[SpectraBot, _FakeLLM, _FakeAdapter, _FakeStickerStore]:
    clk = _FakeClock(start=1000.0)
    wts = [1_700_000_100.0]
    sticker_cfg: dict[str, Any] = {
        "enabled": True,
        "storage_dir": tmp_path / "stickers",
        "prompt_nudge_enabled": True,
        "prompt_nudge_cooldown_turns": 2,
        "prompt_nudge_probability": 0.35,
    }
    if sticker_overrides:
        sticker_cfg.update(sticker_overrides)
    cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        napcat={"dry_run": dry_run, "bot_name": "Bot"},
        gate={
            "proactive_mode": "on",
            "density_limit_enabled": False,
            "proactive_cooldown_sec": 0.0,
            "proactive_max_per_hour": 50,
        },
        director={"natural_batch_debounce_sec": 0.0},
        sleep={"enabled": False},
        memory={"enabled": False},
        stickers=sticker_cfg,
        trace={
            "enabled": True,
            "path": tmp_path / "traces.jsonl",
            "capture_payloads": True,
        },
    )
    llm = _FakeLLM(replies)
    adapter = _FakeAdapter()
    adapter.wall_ts = int(wts[0])
    vals = list(rand_values if rand_values is not None else [0.0])
    idx = [0]

    def _rand() -> float:
        v = vals[min(idx[0], len(vals) - 1)]
        idx[0] += 1
        return v

    bot = SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        adapter=adapter,  # type: ignore[arg-type]
        director_client=_FakeDir(dir_fn),  # type: ignore[arg-type]
        clock_fn=clk,
        sleep_fn=clk.sleep,
        wall_clock_fn=lambda: wts[0],
        rand_fn=_rand,
    )
    fake_store = _FakeStickerStore(has_stickers=True)
    return bot, llm, adapter, fake_store


def _make_dir_reply_fn(
    *,
    intent: str = "humor",
    degraded: bool = False,
    addressee: str = "open_to_group",
) -> Any:
    def _fn(kw: dict[str, Any]) -> DirectorResult:
        pending = kw["pending_messages"]
        target_id = int(pending[-1]["id"])
        return DirectorResult(
            message_updates=(),
            decision=DirectorDecision(
                action="reply",
                addressee=addressee,
                target_msg_id=target_id,
                should_quote=False,
                effort="low",
                reply_brief=ReplyBrief(intent=intent, avoid=""),
                reason="有具体梗点可接",
            ),
            degraded=degraded,
        )

    return _fn


async def _get_trace_payload(bot: SpectraBot, trace_id: str) -> dict[str, Any]:
    assert bot._trace_payload_store is not None
    detail = await bot._trace_payload_store.get_payload(trace_id)
    assert detail is not None
    return detail["payload"]


# ---------------------------------------------------------------------------
# 1. Config fields, validation, hot-reload, prompt slimming & config.example
# ---------------------------------------------------------------------------


def test_sticker_config_nudge_defaults_validation_and_hot_reload(
    tmp_path: Path,
) -> None:
    cfg = StickerConfig()
    assert cfg.prompt_nudge_enabled is True
    assert cfg.prompt_nudge_cooldown_turns == 2
    assert cfg.prompt_nudge_probability == pytest.approx(0.35)

    # Boundary validation
    assert StickerConfig(prompt_nudge_cooldown_turns=0).prompt_nudge_cooldown_turns == 0
    assert (
        StickerConfig(prompt_nudge_cooldown_turns=50).prompt_nudge_cooldown_turns == 50
    )
    assert StickerConfig(prompt_nudge_probability=0.0).prompt_nudge_probability == 0.0
    assert StickerConfig(prompt_nudge_probability=1.0).prompt_nudge_probability == 1.0

    with pytest.raises(ValidationError):
        StickerConfig(prompt_nudge_cooldown_turns=-1)
    with pytest.raises(ValidationError):
        StickerConfig(prompt_nudge_cooldown_turns=51)
    with pytest.raises(ValidationError):
        StickerConfig(prompt_nudge_probability=-0.01)
    with pytest.raises(ValidationError):
        StickerConfig(prompt_nudge_probability=1.01)
    with pytest.raises(ValidationError):
        StickerConfig(prompt_nudge_probability=float("nan"))

    # Hot-reload allowlist
    expected_hot = {
        "prompt_nudge_enabled",
        "prompt_nudge_cooldown_turns",
        "prompt_nudge_probability",
    }
    assert expected_hot <= HOT_RELOAD_STICKERS_FIELDS
    assert HOT_RELOAD_FIELDS_BY_SECTION["stickers"] == HOT_RELOAD_STICKERS_FIELDS

    before = AppConfig()
    after = AppConfig(
        stickers=StickerConfig(
            prompt_nudge_enabled=False,
            prompt_nudge_cooldown_turns=5,
            prompt_nudge_probability=0.6,
        )
    )
    assert config_change_requires_restart(before, after) is False

    # Non-hot sticker field still requires restart
    restart_after = AppConfig(stickers=StickerConfig(storage_dir=Path("data/other")))
    assert config_change_requires_restart(before, restart_after) is True

    # Slimmed usage prompt: self-throttling removed, 5 rules + format intact
    assert "每 3～4 轮" not in DEFAULT_STICKER_USAGE_PROMPT
    assert "&&简短态度或动作画面描述&&" in DEFAULT_STICKER_USAGE_PROMPT
    assert "每轮最多带 1 个" in DEFAULT_STICKER_USAGE_PROMPT
    assert "通用可见的表情或动作画面词" in DEFAULT_STICKER_USAGE_PROMPT
    assert "尾巴打卷" in DEFAULT_STICKER_USAGE_PROMPT
    assert "[动画表情]" in DEFAULT_STICKER_USAGE_PROMPT
    assert "[表情包: ...]" in DEFAULT_STICKER_USAGE_PROMPT

    # config.example.json stays byte-synced
    example_path = Path(__file__).resolve().parent.parent / "config.example.json"
    regenerated = tmp_path / "config.example.json"
    save_config(AppConfig(), regenerated)
    assert example_path.read_bytes() == regenerated.read_bytes()


# ---------------------------------------------------------------------------
# 2. MessageStore.count_assistant_turns_since_last_sticker
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_count_assistant_turns_since_last_sticker_edge_cases() -> None:
    async with Database(":memory:") as db:
        store = MessageStore(db)
        await store.init()

        # Empty history -> None
        assert (
            await store.count_assistant_turns_since_last_sticker(group_id="g1") is None
        )

        # Text-only assistant replies -> None
        await store.append_message(
            group_id="g1",
            user_id="bot1",
            sender_name="Bot",
            role="assistant",
            content="纯文字 1",
            created_at=100,
        )
        assert (
            await store.count_assistant_turns_since_last_sticker(group_id="g1") is None
        )

        # Assistant reply with a sticker -> 0
        sticker_msg_id = await store.append_message(
            group_id="g1",
            user_id="bot1",
            sender_name="Bot",
            role="assistant",
            content="哈哈",
            created_at=101,
            platform_message_id="pm_sticker_1",
            media=[{"kind": "sticker", "description": "笑喷"}],
        )
        assert await store.count_assistant_turns_since_last_sticker(group_id="g1") == 0

        # User messages do not increment assistant turn counter
        await store.append_message(
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="再聊一句",
            created_at=102,
            media=[{"kind": "sticker", "description": "用户发的表情包"}],
        )
        assert await store.count_assistant_turns_since_last_sticker(group_id="g1") == 0

        # 2 text-only assistant turns (including non-sticker media) -> 2
        await store.append_message(
            group_id="g1",
            user_id="bot1",
            sender_name="Bot",
            role="assistant",
            content="文字回复 A",
            created_at=103,
            media=[{"kind": "image", "description": "普通图片"}],
        )
        await store.append_message(
            group_id="g1",
            user_id="bot1",
            sender_name="Bot",
            role="assistant",
            content="文字回复 B",
            created_at=104,
        )
        assert await store.count_assistant_turns_since_last_sticker(group_id="g1") == 2

        # Invalid/corrupt media_json in DB is tolerated gracefully
        bad_id = await store.append_message(
            group_id="g1",
            user_id="bot1",
            sender_name="Bot",
            role="assistant",
            content="文字回复 C",
            created_at=105,
        )
        await db.execute(
            "UPDATE messages SET media_json = ? WHERE id = ?",
            ("{not valid json", bad_id),
        )
        assert await store.count_assistant_turns_since_last_sticker(group_id="g1") == 3

        # dry_run isolation: dry_run sticker ignored when include_dry_run=False
        await store.append_message(
            group_id="g1",
            user_id="bot1",
            sender_name="Bot",
            role="assistant",
            content="dry run 贴纸",
            created_at=106,
            media=[{"kind": "sticker", "description": "演练贴纸"}],
            is_dry_run=True,
        )
        assert (
            await store.count_assistant_turns_since_last_sticker(
                group_id="g1", include_dry_run=False
            )
            == 3
        )
        assert (
            await store.count_assistant_turns_since_last_sticker(
                group_id="g1", include_dry_run=True
            )
            == 0
        )

        # Recalled sticker row is excluded
        assert sticker_msg_id > 0
        recalled = await store.mark_message_recalled("pm_sticker_1", group_id="g1")
        assert recalled is not None
        assert (
            await store.count_assistant_turns_since_last_sticker(
                group_id="g1", include_dry_run=False
            )
            is None
        )

        # Private chat scoping isolates users
        await store.append_message(
            group_id=None,
            user_id="u_priv_1",
            sender_name="Bot",
            role="assistant",
            content="私聊贴纸",
            created_at=200,
            media=[{"kind": "sticker", "description": "抱抱"}],
        )
        assert (
            await store.count_assistant_turns_since_last_sticker(
                group_id=None, user_id="u_priv_1"
            )
            == 0
        )
        assert (
            await store.count_assistant_turns_since_last_sticker(
                group_id=None, user_id="u_priv_2"
            )
            is None
        )


# ---------------------------------------------------------------------------
# 3. format_director_dynamic_reminder rendering
# ---------------------------------------------------------------------------


def test_format_director_dynamic_reminder_sticker_nudge() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    ts = 1_700_000_100
    nudge_text_init = (
        "若决定开口且适合配图：可在文字末尾另起一行加 &&通用画面动作&&"
        "（或只发一个 &&描述&&），表情标记另起一行，不占文字气泡。"
    )
    nudge_text_solicited = (
        "这轮很适合配一个表情增强情绪：可在文字末尾另起一行加 &&通用画面动作&&"
        "（或只发一个 &&描述&&），表情标记另起一行，不占文字气泡。"
    )

    rem_off = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        reply_brief=ReplyBrief(intent="humor", avoid=""),
        reply_kind="initiation",
        sticker_nudge=False,
    )
    assert "若决定开口且适合配图" not in rem_off
    assert "这轮很适合配一个表情增强情绪" not in rem_off
    assert "&&" not in rem_off

    rem_on = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        reply_brief=ReplyBrief(intent="humor", avoid=""),
        reply_kind="initiation",
        sticker_nudge=True,
    )
    assert nudge_text_init in rem_on
    # Only adds the nudge line at the end of the reminder; prefix stays identical
    assert rem_on.replace(f"\n{nudge_text_init}", "") == rem_off

    rem_mentioned = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        reply_brief=ReplyBrief(intent="humor", avoid=""),
        reply_kind="mentioned",
        sticker_nudge=True,
    )
    assert nudge_text_solicited in rem_mentioned


# ---------------------------------------------------------------------------
# 4. End-to-end bot.py gating, trace payload, hot-reload & bubble budget
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bot_sticker_nudge_intent_cooldown_probability_and_trace(
    tmp_path: Path,
) -> None:
    nudge_marker = "这轮很适合配一个表情增强情绪：可在文字末尾另起一行加"

    # Case A: help intent NEVER nudges even with prob=1.0, cooldown=0
    bot, llm, adapter, fake_store = await _make_bot(
        tmp_path / "case_help",
        _make_dir_reply_fn(intent="help"),
        sticker_overrides={
            "prompt_nudge_enabled": True,
            "prompt_nudge_cooldown_turns": 0,
            "prompt_nudge_probability": 1.0,
        },
        rand_values=[0.0],
    )
    async with bot:
        adapter._ms = bot._message_store
        bot._sticker_store = fake_store  # type: ignore[assignment]
        assert bot._message_store is not None
        db_id = await bot._message_store.append_message(
            group_id="g_nudge",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="这个报错怎么修",
            created_at=1_700_000_100,
        )
        await bot._process_director_batch_body(
            "g_nudge",
            (_msg(db_id, content="这个报错怎么修"),),
            trace_id="tr_help",
        )

        assert len(llm.calls) == 1
        assert nudge_marker not in str(llm.calls[0][-1]["content"])
        assert fake_store.has_enabled_calls == 1
        payload_help = await _get_trace_payload(bot, "tr_help")
        assert payload_help["delivery"]["sticker_nudge"] is False
        assert payload_help["delivery"]["turns_since_last_sticker"] is None

    # Case A2: degraded director result NEVER nudges even with humor intent & prob=1.0
    bot_deg, llm_deg, adapter_deg, fake_store_deg = await _make_bot(
        tmp_path / "case_degraded",
        _make_dir_reply_fn(intent="humor", degraded=True),
        sticker_overrides={
            "prompt_nudge_enabled": True,
            "prompt_nudge_cooldown_turns": 0,
            "prompt_nudge_probability": 1.0,
        },
        rand_values=[0.0],
    )
    async with bot_deg:
        adapter_deg._ms = bot_deg._message_store
        bot_deg._sticker_store = fake_store_deg  # type: ignore[assignment]
        assert bot_deg._message_store is not None
        db_id = await bot_deg._message_store.append_message(
            group_id="g_nudge",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="降级兜底测试",
            created_at=1_700_000_100,
        )
        deg_msg = _msg(db_id, content="降级兜底测试", mentioned=True)
        deg_res = DirectorResult(
            message_updates=(),
            decision=DirectorDecision(
                action="reply",
                addressee="to_self",
                target_msg_id=db_id,
                should_quote=False,
                effort="low",
                reply_brief=ReplyBrief(intent="humor", avoid=""),
                reason="degraded_fallback",
            ),
            degraded=True,
        )
        from spectra.gate import GateDecision

        deg_dec = GateDecision(
            session_key="group:g_nudge",
            group_id="g_nudge",
            user_id=deg_msg.user_id,
            self_id=deg_msg.self_id,
            reply_to_msg_id=deg_msg.message_id,
            messages=(deg_msg,),
            batch_mentioned=True,
            should_reply=True,
            shadow=False,
            effort="low",
            reason="director_mentioned",
            trace_id="tr_degraded",
        )
        await bot_deg._handle_trigger_locked(
            deg_dec,
            director_ctx={
                "target_msg": deg_msg,
                "dir_res": deg_res,
                "director_payload": bot_deg._serialize_director_payload(deg_res),
                "recalled_memories": [],
                "recalled_memory_hits": [],
                "should_quote": False,
                "reply_kind": "mentioned",
                "would_backoff": False,
                "kb_recall": None,
                "focus_query_vec": None,
                "mentioned_other_names": [],
                "active_other_bots": [],
                "target_is_bot": False,
            },
        )
        assert len(llm_deg.calls) == 1
        assert nudge_marker not in str(llm_deg.calls[0][-1]["content"])
        payload_deg = await _get_trace_payload(bot_deg, "tr_degraded")
        assert payload_deg["director"]["degraded"] is True
        assert payload_deg["delivery"]["sticker_nudge"] is False
        assert payload_deg["delivery"]["turns_since_last_sticker"] is None

    # Case B: humor intent + cooldown=2:
    #   - 1 text turn after sticker -> blocked (turns_since_last_sticker=1)
    #   - 2 text turns after sticker -> allowed, controlled by probability
    bot2, llm2, adapter2, fake_store2 = await _make_bot(
        tmp_path / "case_cd",
        _make_dir_reply_fn(intent="humor", addressee="to_self"),
        sticker_overrides={
            "prompt_nudge_enabled": True,
            "prompt_nudge_cooldown_turns": 2,
            "prompt_nudge_probability": 0.4,
        },
        # Roll 1: 0.5 (>= 0.4 -> miss); Roll 2: 0.2 (< 0.4 -> hit)
        rand_values=[0.5, 0.2],
    )
    async with bot2:
        adapter2._ms = bot2._message_store
        bot2._sticker_store = fake_store2  # type: ignore[assignment]
        assert bot2._message_store is not None

        # Seed: 1 assistant sticker + 1 text-only turn (>15m ago) -> turns_since=1 (< 2)
        await bot2._message_store.append_message(
            group_id="g_nudge",
            user_id="bot1",
            sender_name="Bot",
            role="assistant",
            content="上一张贴纸",
            created_at=1_699_990_010,
            media=[{"kind": "sticker", "description": "笑喷"}],
        )
        await bot2._message_store.append_message(
            group_id="g_nudge",
            user_id="bot1",
            sender_name="Bot",
            role="assistant",
            content="纯文字回复 1",
            created_at=1_699_990_020,
        )

        # Turn 1: turns_since == 1 (< cooldown 2) -> NO nudge, rand not consumed
        id1 = await bot2._message_store.append_message(
            group_id="g_nudge",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="哈哈太离谱了",
            created_at=1_700_000_100,
        )
        await bot2._process_director_batch_body(
            "g_nudge",
            (_msg(id1, content="哈哈太离谱了", mentioned=False, ts=1_700_000_100),),
            trace_id="tr_cd_1",
        )

        assert len(llm2.calls) == 1
        assert nudge_marker not in str(llm2.calls[0][-1]["content"])
        p1 = await _get_trace_payload(bot2, "tr_cd_1")
        assert p1["delivery"]["sticker_nudge"] is False
        assert p1["delivery"]["turns_since_last_sticker"] == 1

        # Turn 2: now 2 text-only turns since sticker (>= 2), rand=0.5 >= 0.4 -> miss
        id2 = await bot2._message_store.append_message(
            group_id="g_nudge",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="而且他还摔了一跤",
            created_at=1_700_000_110,
        )
        await bot2._process_director_batch_body(
            "g_nudge",
            (_msg(id2, content="而且他还摔了一跤", mentioned=False, ts=1_700_000_110),),
            trace_id="tr_cd_2",
        )

        assert len(llm2.calls) == 2
        assert nudge_marker not in str(llm2.calls[1][-1]["content"])
        p2 = await _get_trace_payload(bot2, "tr_cd_2")
        assert p2["delivery"]["sticker_nudge"] is False
        assert p2["delivery"]["turns_since_last_sticker"] == 2

        # Turn 3: now 3 text-only turns since sticker (>= 2), rand=0.2 < 0.4 -> HIT!
        id3 = await bot2._message_store.append_message(
            group_id="g_nudge",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="笑死我了真的",
            created_at=1_700_000_120,
        )
        await bot2._process_director_batch_body(
            "g_nudge",
            (_msg(id3, content="笑死我了真的", mentioned=False, ts=1_700_000_120),),
            trace_id="tr_cd_3",
        )

        assert len(llm2.calls) == 3
        assert nudge_marker in str(llm2.calls[2][-1]["content"])
        p3 = await _get_trace_payload(bot2, "tr_cd_3")
        assert p3["delivery"]["sticker_nudge"] is True
        assert p3["delivery"]["turns_since_last_sticker"] == 3
        # Reused stickers_available: exactly 1 has_enabled_stickers call per turn
        assert fake_store2.has_enabled_calls == 3


@pytest.mark.asyncio
async def test_bot_sticker_nudge_disabled_or_no_stickers_and_hot_reload(
    tmp_path: Path,
) -> None:
    nudge_marker = "这轮很适合配一个表情增强情绪：可在文字末尾另起一行加"

    # Disabled via prompt_nudge_enabled=False -> never nudges; hot-reload turns it on
    bot, llm, adapter, fake_store = await _make_bot(
        tmp_path / "case_disabled",
        _make_dir_reply_fn(intent="react", addressee="to_self"),
        sticker_overrides={
            "prompt_nudge_enabled": False,
            "prompt_nudge_cooldown_turns": 0,
            "prompt_nudge_probability": 1.0,
        },
        rand_values=[0.0],
    )
    async with bot:
        adapter._ms = bot._message_store
        bot._sticker_store = fake_store  # type: ignore[assignment]
        assert bot._message_store is not None

        id1 = await bot._message_store.append_message(
            group_id="g_nudge",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="第一句测试",
            created_at=1_700_000_100,
        )
        await bot._process_director_batch_body(
            "g_nudge",
            (_msg(id1, content="第一句测试", mentioned=False, ts=1_700_000_100),),
            trace_id="tr_dis_1",
        )
        assert nudge_marker not in str(llm.calls[0][-1]["content"])

        # Hot-reload enables prompt_nudge_enabled
        updated_cfg = bot._config.model_copy(deep=True)
        updated_cfg.stickers.prompt_nudge_enabled = True
        updated_cfg.stickers.prompt_nudge_probability = 1.0
        await bot.apply_hot_config(updated_cfg)

        # No enabled stickers -> still never nudges
        fake_store.has_stickers = False
        id2 = await bot._message_store.append_message(
            group_id="g_nudge",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="第二句测试",
            created_at=1_700_000_110,
        )
        await bot._process_director_batch_body(
            "g_nudge",
            (_msg(id2, content="第二句测试", mentioned=False, ts=1_700_000_110),),
            trace_id="tr_dis_2",
        )
        assert nudge_marker not in str(llm.calls[1][-1]["content"])

        # Stickers available again -> now nudges!
        fake_store.has_stickers = True
        id3 = await bot._message_store.append_message(
            group_id="g_nudge",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="第三句测试",
            created_at=1_700_000_120,
        )
        await bot._process_director_batch_body(
            "g_nudge",
            (_msg(id3, content="第三句测试", mentioned=False, ts=1_700_000_120),),
            trace_id="tr_dis_3",
        )
        assert nudge_marker in str(llm.calls[2][-1]["content"])


@pytest.mark.asyncio
async def test_single_line_text_plus_sticker_not_suppressed_by_initiation_bubble_budget(
    tmp_path: Path,
) -> None:
    """Single-line text + &&desc&& on an initiation turn must keep its sticker query."""
    storage_dir = tmp_path / "case_budget" / "stickers"
    storage_dir.mkdir(parents=True, exist_ok=True)
    img_path = storage_dir / "laugh.png"
    # Minimal 1x1 PNG bytes
    img_path.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
        b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    fake_rec = StickerRecord(
        id=1,
        sha256="abc123",
        dhash="",
        scope="global",
        enabled=True,
        pack_id="",
        category="default",
        file_path="laugh.png",
        mime_type="image/png",
        is_animated=False,
        source="local",
        qq_res_id="",
        qq_md5="",
        description="笑喷",
        emotion_tags=("笑喷",),
        usage_scenarios=("吐槽",),
        ocr_text="",
        embedding=None,
        embedding_model="",
        use_count=0,
        last_used_at=0,
        created_at=1_700_000_000,
        updated_at=1_700_000_000,
    )

    bot, llm, adapter, _ = await _make_bot(
        tmp_path / "case_budget",
        _make_dir_reply_fn(intent="humor"),
        replies="这也太离谱了吧\n&&笑喷&&",
        sticker_overrides={
            "storage_dir": storage_dir,
            "prompt_nudge_enabled": True,
            "prompt_nudge_cooldown_turns": 0,
            "prompt_nudge_probability": 1.0,
            "send_probability": 1.0,
        },
        rand_values=[0.0],
    )
    fake_store = _FakeStickerStore(has_stickers=True, resolved=[fake_rec])
    async with bot:
        adapter._ms = bot._message_store
        bot._sticker_store = fake_store  # type: ignore[assignment]
        assert bot._message_store is not None

        db_id = await bot._message_store.append_message(
            group_id="g_nudge",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="我刚把咖啡倒进键盘里了",
            created_at=1_700_000_100,
        )
        await bot._process_director_batch_body(
            "g_nudge",
            (_msg(db_id, content="我刚把咖啡倒进键盘里了", mentioned=False),),
            trace_id="tr_budget",
        )

        assert len(llm.calls) == 1
        assert fake_store.resolve_calls == [["笑喷"]]
        assert len(adapter.sent) == 1
        assert adapter.sent[0]["text"] == "这也太离谱了吧"
        assert len(adapter.sent[0].get("stickers") or ()) == 1

        # Verify trace did NOT suppress for initiation_bubble_budget
        payload_budget = await _get_trace_payload(bot, "tr_budget")
        delivery = payload_budget["delivery"]
        assert delivery["sticker_nudge"] is True
        assert delivery["sticker_queries"] == ["笑喷"]
        assert not any(
            d.get("reason") == "initiation_bubble_budget"
            for d in delivery["sticker_debug"]
        )
