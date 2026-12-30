"""Tests for PR #139: direct @mention/quote-bot bypass & pre-send auto-quote."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from spectra.bot import SpectraBot, is_pure_sticker_content
from spectra.config import (
    HOT_RELOAD_DIRECTOR_FIELDS,
    AppConfig,
    DirectorConfig,
    config_change_requires_restart,
    save_config,
)
from spectra.director import DirectorDecision, DirectorResult
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import is_pure_sticker_content as messages_is_pure_sticker_content
from spectra.napcat import InboundMessage


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    async def sleep(self, sec: float) -> None:
        self.now += max(0.0, float(sec))


class _FakeDirector:
    def __init__(self, fn: Callable[[dict[str, Any]], DirectorResult]) -> None:
        self._fn = fn
        self.calls: list[dict[str, Any]] = []

    async def evaluate(self, **kwargs: Any) -> DirectorResult:
        self.calls.append(kwargs)
        return self._fn(kwargs)

    async def close(self) -> None:
        return None


class _FakeLLM:
    def __init__(
        self,
        reply: str = "收到啦！",
        *,
        on_call: Callable[[list[dict[str, Any]]], Awaitable[None]] | None = None,
    ) -> None:
        self._reply = reply
        self._on_call = on_call
        self.calls: list[list[dict[str, Any]]] = []

    async def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> AgentResult:
        del kwargs
        self.calls.append(messages)
        if self._on_call is not None:
            await self._on_call(messages)
        return AgentResult(
            content=self._reply,
            steps=1,
            usage=TokenUsage(input_other=50, input_cached=0, output=15),
            messages=[*messages, {"role": "assistant", "content": self._reply}],
            model="fake-speaker",
        )

    async def close(self) -> None:
        return None


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._ms: Any = None
        self.wall_ts = 1_700_000_100

    async def send_reply(
        self,
        text: str,
        *,
        group_id: str | None = None,
        user_id: str | None = None,
        reply_to_msg_id: str | None = None,
        self_id: str = "",
    ) -> int | None:
        self.sent.append(
            {
                "text": text,
                "group_id": group_id,
                "user_id": user_id,
                "reply_to_msg_id": reply_to_msg_id,
                "self_id": self_id,
            }
        )
        if self._ms is not None:
            return await self._ms.append_message(
                group_id=group_id,
                user_id=self_id or "bot1",
                sender_name="Spectra",
                role="assistant",
                content=text,
                created_at=self.wall_ts,
            )
        return 1

    async def shutdown(self) -> None:
        return None

    async def close(self) -> None:
        return None


def _make_cfg(
    tmp_path: Path,
    *,
    quote_threshold: int = 3,
    memory_enabled: bool = False,
    kb_enabled: bool = False,
) -> AppConfig:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    return AppConfig(
        db={"path": tmp_path / "bot.db"},
        napcat={"dry_run": False, "bot_name": "Spectra"},
        gate={
            "proactive_mode": "on",
            "density_limit_enabled": False,
            "proactive_cooldown_sec": 0.0,
            "proactive_max_per_hour": 50,
            "external_bot_anti_loop_window_sec": 300.0,
        },
        director={
            "natural_batch_debounce_sec": 0.0,
            "quote_after_intervening_messages": quote_threshold,
            "critic_gate_enabled": False,
        },
        session={"prompts_dir": prompts_dir, "timezone": "Asia/Shanghai"},
        sleep={"enabled": False},
        memory={"enabled": memory_enabled},
        kb={"enabled": kb_enabled},
        stickers={"enabled": False},
        trace={
            "enabled": True,
            "path": tmp_path / "traces.jsonl",
            "capture_payloads": True,
        },
    )


async def _append_user_msg(
    bot: SpectraBot,
    *,
    group_id: str,
    user_id: str,
    sender_name: str,
    content: str,
    ts: int,
    msg_id: str,
    is_mentioned_bot: bool = False,
    reply_to_message_id: str | None = None,
    media: list[dict[str, Any]] | None = None,
    recalled: bool = False,
) -> InboundMessage:
    assert bot._message_store is not None
    db_id = await bot._message_store.append_message(
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        role="user",
        content=content,
        created_at=ts,
        platform_message_id=msg_id,
        reply_to_message_id=reply_to_message_id,
        media=media,
    )
    if recalled:
        assert bot._db is not None
        await bot._db.execute(
            "UPDATE messages SET recalled = 1 WHERE id = ?",
            (db_id,),
        )
    return InboundMessage(
        db_id=db_id,
        message_id=msg_id,
        self_id="99999",
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        content=content,
        is_mentioned_bot=is_mentioned_bot,
        starts_with_at_other=False,
        timestamp=ts,
        reply_to_message_id=reply_to_message_id,
    )


async def _get_trace_payload(bot: SpectraBot, trace_id: str) -> dict[str, Any]:
    assert bot._trace_payload_store is not None
    detail = await bot._trace_payload_store.get_payload(trace_id)
    assert detail is not None
    return detail["payload"]


def _read_traces(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "traces.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# 1. Pure sticker helper unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "media", "expected"),
    [
        ("[表情包: 笑死]", (), True),
        ("[表情包：笑死]", (), True),
        ("[表情包]", (), True),
        ("[动画表情]", (), True),
        ("[动画表情: 猫猫跳舞]", (), True),
        ("[表情包识别中]", (), True),
        ("[表情包(初音未来): 开心挥手]", (), True),
        ("[表情包: A] [表情包: B]", (), True),
        ("  [表情包: A]\n[动画表情]  ", (), True),
        ("", ({"kind": "sticker", "description": "笑死"},), True),
        ("", ({"kind": "mface"},), True),
        ("哈哈 [表情包: A]", (), False),
        ("[表情包: A] 笑死我了", (), False),
        ("[图片: 蓝天白云]", (), False),
        ("[梗图: 熊猫头配字]", (), False),
        ("[分享卡片: 某篇文章]", (), False),
        ("[视频]", (), False),
        ("普通文本", (), False),
        ("", ({"kind": "image"},), False),
        ("", (), False),
        ("[表情包: A]", ({"kind": "sticker"}, {"kind": "image"}), False),
    ],
)
def test_is_pure_sticker_content(
    content: str, media: tuple[dict[str, Any], ...], expected: bool
) -> None:
    assert is_pure_sticker_content(content, media) is expected
    assert messages_is_pure_sticker_content(content, media) is expected


# ---------------------------------------------------------------------------
# 2. Config validation, hot-reload & config.example.json byte-sync
# ---------------------------------------------------------------------------


def test_director_quote_threshold_config_hot_reload_and_example_sync(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    assert cfg.director.quote_after_intervening_messages == 3
    assert "quote_after_intervening_messages" in HOT_RELOAD_DIRECTOR_FIELDS

    assert (
        DirectorConfig(
            quote_after_intervening_messages=0
        ).quote_after_intervening_messages
        == 0
    )
    assert (
        DirectorConfig(
            quote_after_intervening_messages=50
        ).quote_after_intervening_messages
        == 50
    )
    with pytest.raises(ValidationError):
        DirectorConfig(quote_after_intervening_messages=-1)
    with pytest.raises(ValidationError):
        DirectorConfig(quote_after_intervening_messages=51)

    after = cfg.model_copy(deep=True)
    after.director.quote_after_intervening_messages = 5
    assert config_change_requires_restart(cfg, after) is False

    generated = tmp_path / "config.example.generated.json"
    save_config(AppConfig(), generated)
    repo_example = Path(__file__).resolve().parent.parent / "config.example.json"
    assert generated.read_bytes() == repo_example.read_bytes()


# ---------------------------------------------------------------------------
# 3. Feature A: Direct @mention & quote-reply-to-bot bypass Director LLM
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_direct_mention_and_quote_bot_bypass_director_and_preserve_kb_and_memory(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    llm = _FakeLLM("星辰剑这把武器我记得！")
    director = _FakeDirector(
        lambda kw: (_ for _ in ()).throw(
            AssertionError("Director LLM must NOT be called on @mention / quote-bot")
        )
    )
    adapter = _FakeAdapter()
    cfg = _make_cfg(tmp_path, memory_enabled=True, kb_enabled=True)

    async with SpectraBot(
        cfg,
        llm_client=llm,
        director_client=director,  # type: ignore[arg-type]
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        adapter._ms = bot._message_store
        assert bot._kb is not None
        assert bot._message_store is not None

        t0 = 1_700_000_000
        ent_id, _ = await bot._kb.upsert_entity(
            scope="g139",
            name="星辰剑",
            card="群友常聊的一把毕业武器",
            basis="anchor",
            verified=True,
            now=t0,
        )

        # Case 1: Direct @bot mention
        m_at = await _append_user_msg(
            bot,
            group_id="g139",
            user_id="u1",
            sender_name="Alice",
            content="@Spectra 星辰剑怎么配装",
            ts=t0 + 10,
            msg_id="pm_at_1",
            is_mentioned_bot=True,
        )
        flags_1: dict[str, bool] = {}
        await bot._process_director_batch_body(
            "g139", (m_at,), trace_id="tr-bypass-at", stage_flags_out=flags_1
        )

        assert len(director.calls) == 0
        assert flags_1.get("director") is None
        assert flags_1.get("speaker") is True
        assert len(llm.calls) == 1
        assert "不提问、不以问句收尾" not in str(llm.calls[0][-1]["content"])
        assert len(adapter.sent) == 1

        p1 = await _get_trace_payload(bot, "tr-bypass-at")
        assert p1["director"]["bypassed_director"] is True
        assert p1["director"]["reply_kind"] == "mentioned"
        assert p1["director"]["decision"]["reason"] == "bypass_mentioned"
        assert ent_id in p1["director"]["kb_layer_hits"]["l1"]

        # Case 2: Quote-reply to bot's previous message (also is_mentioned_bot=True)
        bot_reply_id = await bot._message_store.append_message(
            group_id="g139",
            user_id="99999",
            sender_name="Spectra",
            role="assistant",
            content="我刚说过星辰剑要配暴击套",
            created_at=t0 + 20,
            platform_message_id="pm_bot_1",
        )
        assert bot_reply_id > 0
        m_quote = await _append_user_msg(
            bot,
            group_id="g139",
            user_id="u2",
            sender_name="Bob",
            content="那副词条怎么选",
            ts=t0 + 30,
            msg_id="pm_quote_1",
            is_mentioned_bot=True,
            reply_to_message_id="pm_bot_1",
        )
        flags_2: dict[str, bool] = {}
        await bot._process_director_batch_body(
            "g139", (m_quote,), trace_id="tr-bypass-quote", stage_flags_out=flags_2
        )

        assert len(director.calls) == 0
        assert flags_2.get("director") is None
        assert flags_2.get("speaker") is True
        assert len(llm.calls) == 2

    traces = {t["trace_id"]: t for t in _read_traces(tmp_path)}
    assert traces["tr-bypass-at"]["reason"] == "director_mentioned"
    assert traces["tr-bypass-at"]["reply_sent"] is True
    assert traces["tr-bypass-quote"]["reason"] == "director_mentioned"
    assert traces["tr-bypass-quote"]["reply_sent"] is True


# ---------------------------------------------------------------------------
# 4. Feature A safety: bot loop, refusal cooldown, human priority over ext bot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mention_bypass_preserves_bot_loop_refusal_and_human_priority(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    llm = _FakeLLM("好滴！")
    director = _FakeDirector(
        lambda kw: DirectorResult(
            [],
            DirectorDecision(action="ignore"),
        )
    )
    adapter = _FakeAdapter()
    cfg = _make_cfg(tmp_path, memory_enabled=True)

    async with SpectraBot(
        cfg,
        llm_client=llm,
        director_client=director,  # type: ignore[arg-type]
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        adapter._ms = bot._message_store
        assert bot._memory_store is not None
        assert bot._session_store is not None

        t0 = 1_700_000_000
        await bot._memory_store.set_user_bot_status(
            "40001", is_bot=True, reason="confirmed ext bot"
        )
        # Simulate recent reply to external bot so anti-loop window is active
        await bot._session_store.record_group_reply_target(
            "g_safe",
            is_dry_run=False,
            target_is_bot=True,
            replied_at=t0,
        )

        # 1) External bot @mentions us within anti-loop window -> blocked!
        m_ext_bot = await _append_user_msg(
            bot,
            group_id="g_safe",
            user_id="40001",
            sender_name="ExtBotX",
            content="@Spectra 你好呀",
            ts=t0 + 30,
            msg_id="pm_ext_1",
            is_mentioned_bot=True,
        )
        await bot._process_director_batch_body(
            "g_safe", (m_ext_bot,), trace_id="tr-bot-loop"
        )
        assert len(director.calls) == 0
        assert len(llm.calls) == 0

        # 2) Mixed batch (human @bot + ext bot @bot) -> human wins priority & replies!
        m_human = await _append_user_msg(
            bot,
            group_id="g_safe",
            user_id="10001",
            sender_name="Alice",
            content="@Spectra 帮我看一下",
            ts=t0 + 40,
            msg_id="pm_hum_1",
            is_mentioned_bot=True,
        )
        await bot._process_director_batch_body(
            "g_safe", (m_human, m_ext_bot), trace_id="tr-human-wins"
        )
        assert len(director.calls) == 0
        assert len(llm.calls) == 1
        assert "不提问、不以问句收尾" not in str(llm.calls[0][-1]["content"])
        assert len(adapter.sent) == 1

        # 3) Refusal cooldown ("@Spectra 闭嘴") arms _refusal_until during @mention
        #    bypass so subsequent proactive messages are blocked by refusal cooldown!
        m_shut_up = await _append_user_msg(
            bot,
            group_id="g_safe",
            user_id="10002",
            sender_name="Bob",
            content="@Spectra 闭嘴",
            ts=t0 + 50,
            msg_id="pm_refuse_1",
            is_mentioned_bot=True,
        )
        await bot._process_director_batch_body(
            "g_safe", (m_shut_up,), trace_id="tr-refusal-arm"
        )
        assert len(director.calls) == 0
        assert bot._gate is not None
        assert bot._gate._refusal_until.get("g_safe", 0.0) > clock.now

        # Subsequent non-mentioned message must be blocked by filtered_refusal_cooldown
        director._fn = lambda kw: DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(kw["pending_messages"][-1]["id"]),
                addressee="open_to_group",
            ),
        )
        m_after_refusal = await _append_user_msg(
            bot,
            group_id="g_safe",
            user_id="10002",
            sender_name="Bob",
            content="大家继续聊别的",
            ts=t0 + 60,
            msg_id="pm_after_refuse",
            is_mentioned_bot=False,
        )
        await bot._process_director_batch_body(
            "g_safe", (m_after_refusal,), trace_id="tr-refusal-blocked"
        )
        assert len(llm.calls) == 2  # blocked, did not invoke Speaker!

    traces = {t["trace_id"]: t for t in _read_traces(tmp_path)}
    assert traces["tr-bot-loop"]["skip_reason"] == "filtered_bot_loop"
    assert traces["tr-human-wins"]["reply_sent"] is True
    assert traces["tr-human-wins"]["user_id"] == "10001"
    assert traces["tr-refusal-arm"]["reply_sent"] is True
    assert traces["tr-refusal-blocked"]["skip_reason"] == "filtered_refusal_cooldown"


# ---------------------------------------------------------------------------
# 5. Feature B: Pre-send auto-quote boundary tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_name", "threshold", "intervening_specs", "expect_quote", "expect_count"),
    [
        (
            "3_effective_no_quote",
            3,
            [("u2", "消息1", False), ("u3", "消息2", False), ("u4", "消息3", False)],
            False,
            None,
        ),
        (
            "4_effective_auto_quotes",
            3,
            [
                ("u2", "消息1", False),
                ("u3", "消息2", False),
                ("u4", "消息3", False),
                ("u5", "消息4", False),
            ],
            True,
            4,
        ),
        (
            "3_effective_plus_5_stickers_no_quote",
            3,
            [
                ("u2", "消息1", False),
                ("u3", "[表情包: 笑死]", False),
                ("u4", "[动画表情]", False),
                ("u5", "消息2", False),
                ("u6", "[表情包识别中]", False),
                ("u7", "[表情包: A] [表情包: B]", False),
                ("u8", "[表情包(猫猫): 贴贴]", False),
                ("u9", "消息3", False),
            ],
            False,
            None,
        ),
        (
            "4_effective_with_1_recalled_no_quote",
            3,
            [
                ("u2", "消息1", False),
                ("u3", "消息2（已撤回）", True),
                ("u4", "消息3", False),
                ("u5", "消息4", False),
            ],
            False,
            None,
        ),
        (
            "threshold_zero_disables_auto_quote",
            0,
            [
                ("u2", "消息1", False),
                ("u3", "消息2", False),
                ("u4", "消息3", False),
                ("u5", "消息4", False),
                ("u6", "消息5", False),
            ],
            False,
            None,
        ),
        (
            "105_stickers_then_4_effective_still_auto_quotes",
            3,
            [
                *[("u2", "[表情包: 刷屏]", False) for _ in range(105)],
                ("u3", "有效消息1", False),
                ("u4", "有效消息2", False),
                ("u5", "有效消息3", False),
                ("u6", "有效消息4", False),
            ],
            True,
            4,
        ),
    ],
)
async def test_pre_send_auto_quote_boundaries(
    tmp_path: Path,
    case_name: str,
    threshold: int,
    intervening_specs: list[tuple[str, str, bool]],
    expect_quote: bool,
    expect_count: int | None,
) -> None:
    case_dir = tmp_path / case_name
    clock = _FakeClock()
    adapter = _FakeAdapter()
    director = _FakeDirector(
        lambda kw: DirectorResult([], DirectorDecision(action="ignore"))
    )
    cfg = _make_cfg(case_dir, quote_threshold=threshold)

    # Inject intervening messages DURING Speaker generation to prove the check
    # runs right before send_reply (after Speaker finishes)!
    bot_ref: list[SpectraBot] = []
    t0 = 1_700_000_000

    async def _on_speaker_call(messages: list[dict[str, Any]]) -> None:
        del messages
        bot = bot_ref[0]
        for idx, (uid, text, is_recalled) in enumerate(intervening_specs, start=1):
            await _append_user_msg(
                bot,
                group_id="g_quote",
                user_id=uid,
                sender_name=f"User_{uid}",
                content=text,
                ts=t0 + 10 + idx,
                msg_id=f"pm_mid_{idx}",
                recalled=is_recalled,
            )

    llm = _FakeLLM("这是回复内容", on_call=_on_speaker_call)

    async with SpectraBot(
        cfg,
        llm_client=llm,
        director_client=director,  # type: ignore[arg-type]
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        bot_ref.append(bot)
        adapter._ms = bot._message_store
        target_msg = await _append_user_msg(
            bot,
            group_id="g_quote",
            user_id="u1",
            sender_name="Alice",
            content="@Spectra 帮我看一下这个",
            ts=t0,
            msg_id="pm_target_1",
            is_mentioned_bot=True,
        )
        trace_id = f"tr-{case_name}"
        await bot._process_director_batch_body(
            "g_quote", (target_msg,), trace_id=trace_id
        )

        assert len(adapter.sent) == 1
        if expect_quote:
            assert adapter.sent[0]["reply_to_msg_id"] == "pm_target_1"
        else:
            assert adapter.sent[0]["reply_to_msg_id"] is None

        payload = await _get_trace_payload(bot, trace_id)
        assert payload["delivery"]["should_quote"] is expect_quote
        if expect_count is not None:
            assert payload["delivery"]["auto_quoted_intervening"] == expect_count
        else:
            assert "auto_quoted_intervening" not in payload["delivery"]
