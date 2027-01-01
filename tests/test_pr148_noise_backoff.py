"""Comprehensive tests for PR #148:
- 4 zero-LLM deterministic initiation pre-filters (bare URL, external bot target,
  external bot already replied, 30-min dropped target / media sha256 anti-reselect)
- Per-(group, target_user) exponential drop backoff + 4-drop 5m group freeze
- External bot visibility to Speaker without KV prefix cache breakage
- target_db_id-anchored non-tail auto-quote rules
- Trace & WebUI Chinese label coverage
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from spectra.bot import SpectraBot
from spectra.config import (
    HOT_RELOAD_GATE_FIELDS,
    AppConfig,
    config_change_requires_restart,
    save_config,
)
from spectra.db import Database
from spectra.director import DirectorDecision, DirectorResult
from spectra.director_batch import classify_director_lane, is_low_signal_message
from spectra.gate import EntryGate
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage
from spectra.trace import TRACE_REASON_LABELS, classify_trace_reason


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


class _FakeDirector:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.calls: list[dict[str, Any]] = []

    async def evaluate(self, **kwargs: Any) -> DirectorResult:
        self.calls.append(kwargs)
        return self._fn(kwargs)

    async def close(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None


class _FakeLLM:
    def __init__(
        self,
        replies: str | list[str] = "收到啦",
        *,
        on_call: Any = None,
    ) -> None:
        self._replies = [replies] if isinstance(replies, str) else list(replies)
        self._idx = 0
        self._on_call = on_call
        self.calls: list[list[dict[str, Any]]] = []
        self.critic_calls: list[list[dict[str, Any]]] = []
        self.config = type("_Cfg", (), {"model": "fake-speaker"})()

    async def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        *,
        scene: str = "chat_reply",
        **kwargs: Any,
    ) -> AgentResult:
        del kwargs
        if scene == "critic_gate":
            self.critic_calls.append(list(messages))
            return AgentResult(
                content='{"verdict": "DROP", "reason": "空泛附和"}',
                messages=list(messages),
                steps=1,
                usage=TokenUsage(input_other=20, output=10),
                model="fake-critic",
            )
        self.calls.append(list(messages))
        if self._on_call is not None:
            await self._on_call(messages)
        text = self._replies[min(self._idx, len(self._replies) - 1)]
        self._idx += 1
        return AgentResult(
            content=text,
            messages=list(messages),
            steps=1,
            usage=TokenUsage(input_other=50, output=12),
            model="fake-speaker",
        )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> Any:
        del kwargs
        self.critic_calls.append(list(messages))
        return type(
            "_CompletionResp",
            (),
            {
                "content": '{"verdict": "DROP", "reason": "空泛附和"}',
                "usage": TokenUsage(input_other=20, output=10),
                "model": "fake-critic",
            },
        )()

    async def close(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._ms: MessageStore | None = None

    async def send_group_msg(
        self,
        group_id: str,
        message: Any,
        *,
        reply_to_msg_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.sent.append(
            {
                "group_id": group_id,
                "message": message,
                "reply_to_msg_id": reply_to_msg_id,
                **kwargs,
            }
        )
        return {"message_id": f"sent_{len(self.sent)}"}

    async def send_reply(
        self,
        text: str,
        *,
        group_id: str | None = None,
        user_id: str | None = None,
        reply_to_msg_id: str | None = None,
        **kwargs: Any,
    ) -> str:
        self.sent.append(
            {
                "group_id": group_id,
                "user_id": user_id,
                "text": text,
                "reply_to_msg_id": reply_to_msg_id,
                **kwargs,
            }
        )
        return f"sent_{len(self.sent)}"

    async def close(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None


def _make_cfg(
    tmp_path: Path,
    *,
    memory_enabled: bool = False,
    critic_enabled: bool = False,
    quote_threshold: int = 3,
) -> AppConfig:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "pr148.db"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.trace.path = tmp_path / "trace.jsonl"
    cfg.trace.capture_payloads = True
    cfg.memory.enabled = memory_enabled
    cfg.memory.profile_synthesis_enabled = False
    cfg.kb.enabled = False
    cfg.stickers.enabled = False
    cfg.jev.still_fits_enabled = False
    cfg.jev.low_value_check_enabled = False
    cfg.director.natural_batch_debounce_sec = 0.0
    cfg.director.critic_gate_enabled = critic_enabled
    cfg.director.quote_after_intervening_messages = quote_threshold
    cfg.gate.proactive_cooldown_sec = 0.0
    cfg.gate.proactive_max_per_hour = 50
    cfg.gate.density_limit_enabled = False
    cfg.gate.unanswered_backoff_threshold = 0
    return cfg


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
    media: Sequence[dict[str, Any]] = (),
    recalled: bool = False,
    is_dry_run: bool = False,
) -> InboundMessage:
    assert bot._message_store is not None
    db_id, _ = await bot._message_store.append_message_with_seq(
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        role="user",
        content=content,
        media=list(media) if media else None,
        created_at=ts,
        platform_message_id=msg_id,
        reply_to_message_id=reply_to_message_id,
        is_dry_run=is_dry_run,
    )
    if recalled:
        await bot._message_store.mark_recalled(
            group_id=group_id, platform_message_id=msg_id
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


# ---------------------------------------------------------------------------
# 1. Rule ①: Bare URL low-signal detection (zero-LLM, zero keyword list)
# ---------------------------------------------------------------------------


def test_bare_url_low_signal_predicate() -> None:
    # Bare URLs (single, multiple, with punctuation/emoji/sticker) -> low-signal
    assert is_low_signal_message("https://b23.tv/abc123") is True
    assert is_low_signal_message("http://example.com/path?a=1&b=2") is True
    assert is_low_signal_message("www.bilibili.com/video/BV1xx") is True
    assert is_low_signal_message("https://t.co/ab https://x.cn/cd !!!") is True
    assert is_low_signal_message("https://b23.tv/abc 👍") is True
    assert is_low_signal_message("[表情包: 笑死] https://b23.tv/abc") is True

    # URLs with titles / captions / share cards / non-sticker media -> NEVER low-signal
    assert (
        is_low_signal_message("【杀戮尖塔2 MOD】新版本演示 https://b23.tv/abc123")
        is False
    )
    assert is_low_signal_message("看这个 https://t.co/ab") is False
    assert is_low_signal_message("[分享卡片: 标题: 杀戮尖塔2更新日志]") is False
    assert is_low_signal_message("[图片: 截图] https://b23.tv/abc") is False
    assert (
        is_low_signal_message(
            "https://b23.tv/abc",
            media=[{"kind": "image", "sha256": "aaa"}],
        )
        is False
    )


@pytest.mark.asyncio
async def test_bare_url_batch_skips_director_but_captioned_url_runs_director(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    director = _FakeDirector(
        lambda kw: DirectorResult([], DirectorDecision(action="ignore"))
    )
    cfg = _make_cfg(tmp_path)

    async with SpectraBot(
        cfg,
        llm_client=_FakeLLM(),
        director_client=director,  # type: ignore[arg-type]
        adapter=_FakeAdapter(),
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        traces: list[tuple[str, str | None]] = []

        async def _capture_trace(**kwargs: Any) -> None:
            traces.append((kwargs["decision"].reason, kwargs.get("skip_reason")))

        bot._emit_director_trace = _capture_trace  # type: ignore[method-assign]
        t0 = 1_750_000_000

        m_bare = await _append_user_msg(
            bot,
            group_id="g_url",
            user_id="u1",
            sender_name="Alice",
            content="https://b23.tv/bare123",
            ts=t0,
            msg_id="pm_bare",
        )
        await bot._process_director_batch_body("g_url", (m_bare,), trace_id="tr1")
        assert len(director.calls) == 0
        assert traces[-1] == ("skipped_low_signal", "skipped_low_signal")

        # Captioned URL must NOT be skipped
        m_cap = await _append_user_msg(
            bot,
            group_id="g_url",
            user_id="u1",
            sender_name="Alice",
            content="【杀戮尖塔2 MOD】太好玩了 https://b23.tv/mod123",
            ts=t0 + 5,
            msg_id="pm_cap",
        )
        await bot._process_director_batch_body("g_url", (m_cap,), trace_id="tr2")
        assert len(director.calls) == 1


# ---------------------------------------------------------------------------
# 2. Rules ② & ③: External bot target & external bot already replied
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_external_bot_target_and_replied_pre_speaker_filters(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()

    def _always_reply_first(kw: dict[str, Any]) -> DirectorResult:
        # Pick the first pending message as target_msg_id
        return DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(kw["pending_messages"][0]["id"]),
                addressee="open_to_group",
                reason="test",
            ),
        )

    director = _FakeDirector(_always_reply_first)
    llm = _FakeLLM("正常回复")
    adapter = _FakeAdapter()
    cfg = _make_cfg(tmp_path)

    async with SpectraBot(
        cfg,
        llm_client=llm,
        director_client=director,  # type: ignore[arg-type]
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        assert bot._memory_store is not None
        await bot._memory_store.set_user_bot_status(
            "40001", is_bot=True, reason="confirmed ext bot"
        )
        traces: list[tuple[str, str | None]] = []
        orig_trace = bot._emit_director_trace

        async def _capture_trace(**kwargs: Any) -> None:
            traces.append((kwargs["decision"].reason, kwargs.get("skip_reason")))
            await orig_trace(**kwargs)

        bot._emit_director_trace = _capture_trace  # type: ignore[method-assign]
        t0 = 1_750_000_000

        # Rule ②: initiation targeting external bot -> filtered_external_bot_target
        m_bot = await _append_user_msg(
            bot,
            group_id="g_ext",
            user_id="40001",
            sender_name="ExtBot",
            content="外部机器人发了一条长消息",
            ts=t0,
            msg_id="pm_bot_1",
        )
        await bot._process_director_batch_body("g_ext", (m_bot,), trace_id="tr_btarget")
        assert len(llm.calls) == 0
        assert traces[-1] == (
            "filtered_external_bot_target",
            "filtered_external_bot_target",
        )

        # Rule ③a: external bot quotes target_msg -> filtered_external_bot_replied
        m_hum1 = await _append_user_msg(
            bot,
            group_id="g_ext",
            user_id="u1",
            sender_name="Alice",
            content="大家知道这个报错怎么修吗",
            ts=t0 + 100,
            msg_id="pm_hum_1",
        )
        m_bot_quote = await _append_user_msg(
            bot,
            group_id="g_ext",
            user_id="40001",
            sender_name="ExtBot",
            content="你可以试试重启服务",
            ts=t0 + 200,  # > 60s, but quotes pm_hum_1!
            msg_id="pm_bot_q",
            reply_to_message_id="pm_hum_1",
        )
        await bot._process_director_batch_body(
            "g_ext", (m_hum1, m_bot_quote), trace_id="tr_breplied_quote"
        )
        assert len(llm.calls) == 0
        assert traces[-1] == (
            "filtered_external_bot_replied",
            "filtered_external_bot_replied",
        )

        # Rule ③b: external bot speaks within 60s and gap <= 2 -> blocked
        m_hum2 = await _append_user_msg(
            bot,
            group_id="g_ext",
            user_id="u2",
            sender_name="Bob",
            content="今晚吃火锅还是烧烤呀",
            ts=t0 + 300,
            msg_id="pm_hum_2",
        )
        m_mid1 = await _append_user_msg(
            bot,
            group_id="g_ext",
            user_id="u3",
            sender_name="Carol",
            content="我都行",
            ts=t0 + 310,
            msg_id="pm_mid_1",
        )
        m_bot_fast = await _append_user_msg(
            bot,
            group_id="g_ext",
            user_id="40001",
            sender_name="ExtBot",
            content="推荐吃火锅！",
            ts=t0 + 350,  # 50s <= 60s, gap = 1 <= 2
            msg_id="pm_bot_fast",
        )
        await bot._process_director_batch_body(
            "g_ext", (m_hum2, m_mid1, m_bot_fast), trace_id="tr_breplied_fast"
        )
        assert len(llm.calls) == 0
        assert traces[-1] == (
            "filtered_external_bot_replied",
            "filtered_external_bot_replied",
        )

        # Rule ③c: external bot speaks > 60s without quoting -> NOT blocked
        m_hum3 = await _append_user_msg(
            bot,
            group_id="g_ext",
            user_id="u2",
            sender_name="Bob",
            content="明天周末有什么安排",
            ts=t0 + 500,
            msg_id="pm_hum_3",
        )
        m_bot_late = await _append_user_msg(
            bot,
            group_id="g_ext",
            user_id="40001",
            sender_name="ExtBot",
            content="天气预报说明天晴",
            ts=t0 + 570,  # 70s > 60s, no quote
            msg_id="pm_bot_late",
        )
        await bot._process_director_batch_body(
            "g_ext", (m_hum3, m_bot_late), trace_id="tr_breplied_late"
        )
        assert len(llm.calls) == 1


# ---------------------------------------------------------------------------
# 3. Rule ④ & Req 2: Dropped target TTL, exponential drop backoff, 4-drop 5m
#    group freeze, cold lane, dry_run isolation, clock replay, & reset rules
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gate_drop_backoff_exponential_group_freeze_and_isolation(
    tmp_path: Path,
) -> None:
    clock = _FakeClock(start=1000.0)
    cfg = _make_cfg(tmp_path)
    cfg.gate.drop_backoff_base_sec = 90.0
    cfg.gate.drop_backoff_max_sec = 900.0
    cfg.gate.drop_backoff_group_threshold = 4
    cfg.gate.drop_backoff_group_freeze_sec = 300.0
    cfg.gate.dropped_target_ttl_sec = 1800.0

    db = Database(tmp_path / "gate.db")
    await db.connect()
    try:
        ms = MessageStore(db)
        await ms.init()
        gate = EntryGate(cfg, ms, clock_fn=clock, sleep_fn=clock.sleep)

        # 1) Exponential backoff for (g1, u1): 90 -> 180 -> 360 -> 720 -> 900
        expected_delays = [90.0, 180.0, 360.0, 720.0, 900.0]
        for idx, exp_delay in enumerate(expected_delays, start=1):
            t_now = clock.now
            gate.record_initiation_drop(
                "g1",
                target_user_id="u1",
                target_db_id=100 + idx,
                media_sha256s=["SHA_IMG_1"] if idx == 1 else (),
                dry_run=False,
            )
            # Formal quotas MUST remain completely untouched
            rhythm = gate.get_group_rhythm("g1")
            assert rhythm["proactive_used_this_hour"] == 0
            assert rhythm["recent_replies_in_window"] == 0
            assert rhythm["in_unanswered_backoff"] is False

            assert gate.is_drop_backoff_active("g1", target_user_id="u1") is True
            # Dry-run must be strictly isolated from live
            assert (
                gate.is_drop_backoff_active("g1", target_user_id="u1", dry_run=True)
                is False
            )
            # Verify group freeze right after 4th drop BEFORE advancing past 300s
            if idx == 4:
                assert (
                    gate.initiation_block_until("g1", now=t_now + 10.0) == t_now + 300.0
                )
            # Advance to just before expiry -> still active
            clock.advance(exp_delay - 1.0)
            assert gate.is_drop_backoff_active("g1", target_user_id="u1") is True
            # Advance past expiry -> user backoff cleared
            clock.advance(2.0)
            assert gate.is_drop_backoff_active("g1", target_user_id="u1") is False

        # 2) Dropped target & media sha256 anti-reselect (1800s TTL)
        gate.clear_group_runtime_state("g1")
        t_drop = clock.now
        gate.record_initiation_drop(
            "g1",
            target_user_id="u1",
            target_db_id=501,
            media_sha256s=["abc123"],
            dry_run=False,
        )
        assert gate.is_dropped_target("g1", target_db_id=501) is True
        assert (
            gate.is_dropped_target(
                "g1", target_db_id=502, media_sha256s=["ABC123"], has_new_text=False
            )
            is True
        )
        # Same sha256 WITH new text caption -> NOT blocked
        assert (
            gate.is_dropped_target(
                "g1", target_db_id=502, media_sha256s=["abc123"], has_new_text=True
            )
            is False
        )
        # Dry-run isolation
        assert gate.is_dropped_target("g1", target_db_id=501, dry_run=True) is False
        # After 1800s TTL -> expired
        assert (
            gate.is_dropped_target("g1", target_db_id=501, now=t_drop + 1801.0) is False
        )
        assert (
            gate.is_dropped_target(
                "g1",
                target_db_id=502,
                media_sha256s=["abc123"],
                has_new_text=False,
                now=t_drop + 1801.0,
            )
            is False
        )

        # 3) 4 consecutive drops across DIFFERENT users -> 5m group freeze -> cold lane
        gate.clear_group_runtime_state("g2")
        for i, uid in enumerate(["u1", "u2", "u3", "u4"], start=1):
            gate.record_initiation_drop("g2", target_user_id=uid, target_db_id=600 + i)
        assert gate.is_drop_backoff_active("g2", target_user_id="u5") is True
        block_end = gate.initiation_block_until("g2", now=clock.now, dry_run=False)
        assert block_end == pytest.approx(clock.now + 300.0)
        msg_u5 = InboundMessage(
            db_id=610,
            message_id="pm610",
            self_id="99999",
            group_id="g2",
            user_id="u5",
            sender_name="U5",
            content="大家好呀",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=int(clock.now),
        )
        lane, cold_end = classify_director_lane(
            msg_u5,
            gate=gate,
            group_id="g2",
            now=clock.now,
            bot_name="Spectra",
            dry_run=False,
        )
        assert lane == "cold"
        assert cold_end == pytest.approx(clock.now + 300.0)

        # Dry-run freeze is a deterministic hard block in dry_run=True regardless of
        # include_shadow_backoff, and stays strictly isolated from dry_run=False.
        gate.clear_group_runtime_state("g3")
        for i in range(4):
            gate.record_initiation_drop(
                "g3", target_user_id=f"u{i}", target_db_id=700 + i, dry_run=True
            )
        assert gate.initiation_block_until(
            "g3", now=clock.now, dry_run=True, include_shadow_backoff=True
        ) == pytest.approx(clock.now + 300.0)
        assert gate.initiation_block_until(
            "g3", now=clock.now, dry_run=True, include_shadow_backoff=False
        ) == pytest.approx(clock.now + 300.0)
        assert (
            gate.initiation_block_until(
                "g3", now=clock.now, dry_run=False, include_shadow_backoff=True
            )
            is None
        )
        assert (
            gate.initiation_block_until(
                "g3", now=clock.now, dry_run=False, include_shadow_backoff=False
            )
            is None
        )

        # Offline replay mode (shadow_backoff_only=True): drop_backoff still works
        # normally for live (dry_run=False), stays isolated from dry_run=True, and
        # clears cleanly on clear_group_drop_backoff / record_group_reply!
        replay_gate = EntryGate(
            cfg, ms, clock_fn=clock, sleep_fn=clock.sleep, shadow_backoff_only=True
        )
        for i in range(4):
            replay_gate.record_initiation_drop(
                "g_rep", target_user_id=f"u{i}", target_db_id=800 + i, dry_run=False
            )
        assert (
            replay_gate.is_drop_backoff_active(
                "g_rep", target_user_id="u5", dry_run=False
            )
            is True
        )
        assert (
            replay_gate.is_drop_backoff_active(
                "g_rep", target_user_id="u5", dry_run=True
            )
            is False
        )
        assert replay_gate.initiation_block_until(
            "g_rep", now=clock.now, dry_run=False, include_shadow_backoff=False
        ) == pytest.approx(clock.now + 300.0)
        assert (
            replay_gate.initiation_block_until(
                "g_rep", now=clock.now, dry_run=True, include_shadow_backoff=True
            )
            is None
        )
        replay_gate.clear_group_drop_backoff("g_rep", dry_run=False)
        assert (
            replay_gate.is_drop_backoff_active(
                "g_rep", target_user_id="u5", dry_run=False
            )
            is False
        )
        assert (
            replay_gate.initiation_block_until(
                "g_rep", now=clock.now, dry_run=False, include_shadow_backoff=False
            )
            is None
        )

        # 4) Any real reply clears drop streaks, user backoffs, and group freeze
        gate.record_group_reply(
            "g2", reply_kind="initiation", target_user_id="u5", dry_run=False
        )
        assert gate.is_drop_backoff_active("g2", target_user_id="u1") is False
        assert gate.is_drop_backoff_active("g2", target_user_id="u5") is False
        assert gate.initiation_block_until("g2", now=clock.now) is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_bot_e2e_dropped_target_drop_backoff_and_mention_reset(
    tmp_path: Path,
) -> None:
    clock = _FakeClock(start=2000.0)
    director = _FakeDirector(
        lambda kw: DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(kw["pending_messages"][-1]["id"]),
                addressee="open_to_group",
                reason="open",
            ),
        )
    )
    # Turn 1: Speaker abstains with [NO_REPLY]
    # Turn 2 (after @mention clears backoff): Speaker replies normally
    llm = _FakeLLM(["[NO_REPLY]", "收到，帮你看！", "继续聊起来！"])
    adapter = _FakeAdapter()
    cfg = _make_cfg(tmp_path)

    async with SpectraBot(
        cfg,
        llm_client=llm,
        director_client=director,  # type: ignore[arg-type]
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        traces: list[tuple[str, str | None]] = []
        orig_trace = bot._emit_director_trace

        async def _capture_trace(**kwargs: Any) -> None:
            traces.append((kwargs["decision"].reason, kwargs.get("skip_reason")))
            await orig_trace(**kwargs)

        bot._emit_director_trace = _capture_trace  # type: ignore[method-assign]
        t0 = 1_750_000_000

        # 1) u1 sends image -> [NO_REPLY] -> records dropped target + user backoff
        m1 = await _append_user_msg(
            bot,
            group_id="g_drop",
            user_id="u1",
            sender_name="Alice",
            content="[图片: 一只猫]",
            media=[{"kind": "image", "sha256": "deadbeef"}],
            ts=t0,
            msg_id="pm1",
        )
        await bot._process_director_batch_body("g_drop", (m1,), trace_id="tr1")
        assert len(adapter.sent) == 0
        assert len(llm.calls) == 1

        # 2) u2 resends same image sha256 WITHOUT new text -> filtered_dropped_target
        m2 = await _append_user_msg(
            bot,
            group_id="g_drop",
            user_id="u2",
            sender_name="Bob",
            content="[图片: 一只猫]",
            media=[{"kind": "image", "sha256": "deadbeef"}],
            ts=t0 + 10,
            msg_id="pm2",
        )
        await bot._process_director_batch_body("g_drop", (m2,), trace_id="tr2")
        assert len(llm.calls) == 1
        assert traces[-1] == ("filtered_dropped_target", "filtered_dropped_target")

        # 3) u1 sends a new text message within 90s -> filtered_drop_backoff
        m3 = await _append_user_msg(
            bot,
            group_id="g_drop",
            user_id="u1",
            sender_name="Alice",
            content="今天天气真不错呀",
            ts=t0 + 20,
            msg_id="pm3",
        )
        await bot._process_director_batch_body("g_drop", (m3,), trace_id="tr3")
        assert len(llm.calls) == 1
        assert traces[-1] == ("filtered_drop_backoff", "filtered_drop_backoff")

        # 4) @mention immediately clears drop backoff for the group!
        m_at = await _append_user_msg(
            bot,
            group_id="g_drop",
            user_id="u1",
            sender_name="Alice",
            content="@Spectra 帮我看一下这个",
            ts=t0 + 25,
            msg_id="pm_at",
            is_mentioned_bot=True,
        )
        await bot._process_director_batch_body("g_drop", (m_at,), trace_id="tr_at")
        assert len(adapter.sent) == 1
        assert bot._gate is not None
        assert bot._gate.is_drop_backoff_active("g_drop", target_user_id="u1") is False

        # 5) Now u1's next initiation is NOT blocked by drop_backoff!
        m4 = await _append_user_msg(
            bot,
            group_id="g_drop",
            user_id="u1",
            sender_name="Alice",
            content="那顺便聊聊周末去哪玩",
            ts=t0 + 30,
            msg_id="pm4",
        )
        await bot._process_director_batch_body("g_drop", (m4,), trace_id="tr4")
        assert len(adapter.sent) == 2


@pytest.mark.asyncio
async def test_critic_drop_records_dropped_target_and_backoff(tmp_path: Path) -> None:
    clock = _FakeClock(start=3000.0)
    director = _FakeDirector(
        lambda kw: DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(kw["pending_messages"][-1]["id"]),
                addressee="open_to_group",
                reason="open",
            ),
        )
    )
    llm = _FakeLLM("确实挺厉害的")
    adapter = _FakeAdapter()
    cfg = _make_cfg(tmp_path, critic_enabled=True)

    async with SpectraBot(
        cfg,
        llm_client=llm,
        director_client=director,  # type: ignore[arg-type]
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        t0 = 1_750_000_000
        m1 = await _append_user_msg(
            bot,
            group_id="g_critic",
            user_id="u1",
            sender_name="Alice",
            content="刚刚打完一把BOSS",
            ts=t0,
            msg_id="pm_c1",
        )
        await bot._process_director_batch_body("g_critic", (m1,), trace_id="tr_c1")
        assert len(adapter.sent) == 0
        assert len(llm.critic_calls) == 1
        assert bot._gate is not None
        assert bot._gate.is_dropped_target("g_critic", target_db_id=m1.db_id) is True
        assert bot._gate.is_drop_backoff_active("g_critic", target_user_id="u1") is True


# ---------------------------------------------------------------------------
# 4. Req 3: External bot visibility to Speaker (Zero KV Cache breakage)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_speaker_external_bot_visibility_frozen_and_mid_episode_zero_kv_break(
    tmp_path: Path,
) -> None:
    clock = _FakeClock(start=4000.0)
    llm = _FakeLLM(["第一句回复", "第二句回复"])
    director = _FakeDirector(
        lambda kw: DirectorResult([], DirectorDecision(action="ignore"))
    )
    adapter = _FakeAdapter()
    # Explicitly test with memory.enabled=False so profile_snapshot is empty!
    cfg = _make_cfg(tmp_path, memory_enabled=False)

    async with SpectraBot(
        cfg,
        llm_client=llm,
        director_client=director,  # type: ignore[arg-type]
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        assert bot._memory_store is not None
        assert bot._session_store is not None
        # Bot A is already known (L0 is_robot=true / manual) BEFORE episode freeze
        await bot._memory_store.set_user_bot_status(
            "40001", is_bot=True, reason="l0_is_robot"
        )
        t0 = 1_750_000_000

        await _append_user_msg(
            bot,
            group_id="g_vis",
            user_id="40001",
            sender_name="L0Bot",
            content="定时播报：早安",
            ts=t0,
            msg_id="pm_v1",
        )
        m_u1 = await _append_user_msg(
            bot,
            group_id="g_vis",
            user_id="u1",
            sender_name="Alice",
            content="@Spectra 刚才那个机器人说了啥",
            ts=t0 + 5,
            msg_id="pm_v2",
            is_mentioned_bot=True,
        )
        await bot._process_director_batch_body("g_vis", (m_u1,), trace_id="tr_v1")
        assert len(llm.calls) == 1
        msgs_turn1 = llm.calls[0]
        # Even with memory.enabled=False and empty profile_snapshot, L0Bot gets [bot]!
        assert "] [bot] L0Bot: 定时播报：早安" in msgs_turn1[1]["content"]
        # Already frozen -> NO extra unfrozen bot line in <system-reminder>
        assert "本群其他 AI（新识别" not in msgs_turn1[-1]["content"]

        # Capture frozen prefix (system + first user line before trailing reminder)
        sys_turn1 = msgs_turn1[0]["content"]
        first_user_line_turn1 = msgs_turn1[1]["content"].splitlines()[0]

        # Now Bot B is newly marked as external bot MID-EPISODE!
        await bot._memory_store.set_user_bot_status(
            "40002", is_bot=True, reason="manual_mid_episode"
        )
        m_bot_b = await _append_user_msg(
            bot,
            group_id="g_vis",
            user_id="40002",
            sender_name="LateBot",
            content="我是新识别的外部机器人",
            ts=t0 + 20,
            msg_id="pm_v3",
        )
        m_u2 = await _append_user_msg(
            bot,
            group_id="g_vis",
            user_id="u1",
            sender_name="Alice",
            content="@Spectra 你看 LateBot 说话了",
            ts=t0 + 25,
            msg_id="pm_v4",
            is_mentioned_bot=True,
        )
        await bot._process_director_batch_body(
            "g_vis", (m_bot_b, m_u2), trace_id="tr_v2"
        )
        assert len(llm.calls) == 2
        msgs_turn2 = llm.calls[1]

        # KV cache invariance: system prompt & historical L0Bot line unchanged;
        # LateBot does NOT retroactively mutate history with [bot]
        assert msgs_turn2[0]["content"] == sys_turn1
        assert msgs_turn2[1]["content"].splitlines()[0] == first_user_line_turn1
        assert "] [bot] LateBot:" not in msgs_turn2[-1]["content"]
        # Dynamic trailing <system-reminder> appends 1 compact line for LateBot
        assert (
            "本群其他 AI（新识别，历史行未标 [bot]）：LateBot"
            in msgs_turn2[-1]["content"]
        )


# ---------------------------------------------------------------------------
# 5. Req 4: Non-tail auto-quote anchored on target_db_id
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_name", "intervening_specs", "expect_quote", "expect_reason", "expect_count"),
    [
        (
            "other_sender_1_text_quotes",
            [("u2", "插一句话", (), False)],
            True,
            "other_sender_intervened",
            1,
        ),
        (
            "other_sender_only_sticker_no_quote",
            [("u2", "[表情包: 笑死]", ({"kind": "sticker"},), False)],
            False,
            None,
            None,
        ),
        (
            "same_sender_1_rich_media_quotes",
            [("u1", "[图片: 战绩截图]", ({"kind": "image"},), False)],
            True,
            "same_sender_rich_media",
            1,
        ),
        (
            "same_sender_1_share_card_quotes",
            [("u1", "[分享卡片: 标题: 攻略]", (), False)],
            True,
            "same_sender_rich_media",
            1,
        ),
        (
            "same_sender_2_text_no_quote",
            [("u1", "补充第一句", (), False), ("u1", "补充第二句", (), False)],
            False,
            None,
            None,
        ),
        (
            "same_sender_3_text_quotes",
            [
                ("u1", "补充第一句", (), False),
                ("u1", "补充第二句", (), False),
                ("u1", "补充第三句", (), False),
            ],
            True,
            "same_sender_text_burst",
            3,
        ),
    ],
)
async def test_non_tail_auto_quote_rules(
    tmp_path: Path,
    case_name: str,
    intervening_specs: list[tuple[str, str, tuple[dict[str, Any], ...], bool]],
    expect_quote: bool,
    expect_reason: str | None,
    expect_count: int | None,
) -> None:
    case_dir = tmp_path / case_name
    clock = _FakeClock()
    adapter = _FakeAdapter()
    director = _FakeDirector(
        lambda kw: DirectorResult([], DirectorDecision(action="ignore"))
    )
    cfg = _make_cfg(case_dir, quote_threshold=3)
    bot_ref: list[SpectraBot] = []
    t0 = 1_750_000_000

    async def _on_speaker_call(messages: list[dict[str, Any]]) -> None:
        del messages
        bot = bot_ref[0]
        for idx, (uid, text, media, recalled) in enumerate(intervening_specs, start=1):
            await _append_user_msg(
                bot,
                group_id="g_aq",
                user_id=uid,
                sender_name=f"User_{uid}",
                content=text,
                media=media,
                ts=t0 + 5 + idx,
                msg_id=f"pm_mid_{idx}",
                recalled=recalled,
            )

    llm = _FakeLLM("这是回复", on_call=_on_speaker_call)
    async with SpectraBot(
        cfg,
        llm_client=llm,
        director_client=director,  # type: ignore[arg-type]
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        bot_ref.append(bot)
        target_msg = await _append_user_msg(
            bot,
            group_id="g_aq",
            user_id="u1",
            sender_name="Alice",
            content="@Spectra 帮我看看",
            ts=t0,
            msg_id="pm_target",
            is_mentioned_bot=True,
        )
        await bot._process_director_batch_body(
            "g_aq", (target_msg,), trace_id=f"tr_{case_name}"
        )
        assert len(adapter.sent) == 1
        if expect_quote:
            assert adapter.sent[0]["reply_to_msg_id"] == "pm_target"
        else:
            assert adapter.sent[0]["reply_to_msg_id"] is None

        assert bot._trace_payload_store is not None
        row = await bot._trace_payload_store.get_payload(f"tr_{case_name}")
        assert row is not None
        delivery = row["payload"]["delivery"]
        assert delivery["should_quote"] is expect_quote
        if expect_reason is not None:
            assert delivery["auto_quote_reason"] == expect_reason
            assert delivery["auto_quoted_intervening"] == expect_count
        else:
            assert "auto_quote_reason" not in delivery
            assert "auto_quoted_intervening" not in delivery


# ---------------------------------------------------------------------------
# 6. Config hot-reload, example sync, Trace & WebUI labels
# ---------------------------------------------------------------------------


def test_pr148_config_hot_reload_and_trace_webui_labels(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert cfg.gate.drop_backoff_base_sec == 90.0
    assert cfg.gate.drop_backoff_max_sec == 900.0
    assert cfg.gate.drop_backoff_group_threshold == 4
    assert cfg.gate.drop_backoff_group_freeze_sec == 300.0
    assert cfg.gate.dropped_target_ttl_sec == 1800.0

    for field_name in (
        "drop_backoff_base_sec",
        "drop_backoff_max_sec",
        "drop_backoff_group_threshold",
        "drop_backoff_group_freeze_sec",
        "dropped_target_ttl_sec",
    ):
        assert field_name in HOT_RELOAD_GATE_FIELDS

    after = cfg.model_copy(deep=True)
    after.gate.drop_backoff_base_sec = 60.0
    after.gate.drop_backoff_group_threshold = 3
    assert config_change_requires_restart(cfg, after) is False

    generated = tmp_path / "config.example.json"
    save_config(AppConfig(), generated)
    repo_example = Path(__file__).resolve().parent.parent / "config.example.json"
    assert generated.read_bytes() == repo_example.read_bytes()

    new_reasons = (
        "filtered_external_bot_target",
        "filtered_external_bot_replied",
        "filtered_dropped_target",
        "filtered_drop_backoff",
    )
    js_text = (
        Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    ).read_text(encoding="utf-8")
    for r in new_reasons:
        assert r in TRACE_REASON_LABELS
        assert r in js_text
    assert (
        classify_trace_reason("filtered_external_bot_target") == "filtered_external_bot"
    )
    assert (
        classify_trace_reason("filtered_external_bot_replied")
        == "filtered_external_bot"
    )
    assert classify_trace_reason("filtered_dropped_target") == "filtered"
    assert classify_trace_reason("filtered_drop_backoff") == "filtered"


@pytest.mark.asyncio
async def test_readonly_legacy_v6_sessions_db_compat(tmp_path: Path) -> None:
    """Read-only immutable v6 DB without known_bot_user_ids_json degrades cleanly."""
    from spectra.config import SessionConfig
    from spectra.sessions import SessionStore

    db_path = tmp_path / "legacy_v6.db"
    db = Database(db_path)
    await db.connect()
    try:
        # Build legacy v6 sessions schema (no known_bot_user_ids_json column)
        await db.execute(
            """
            CREATE TABLE sessions (
                session_key TEXT PRIMARY KEY,
                episode_id INTEGER NOT NULL DEFAULT 1,
                episode_start_id INTEGER NOT NULL DEFAULT 0,
                window_start_id INTEGER NOT NULL DEFAULT 0,
                last_message_at INTEGER NOT NULL DEFAULT 0,
                last_extracted_id INTEGER NOT NULL DEFAULT 0,
                profile_snapshot TEXT NOT NULL DEFAULT '',
                injected_speaker_ids_json TEXT NOT NULL DEFAULT '[]',
                compacted_prefix_summary TEXT NOT NULL DEFAULT '',
                updated_at INTEGER NOT NULL
            )
            """
        )
        await db.execute(
            """
            INSERT INTO sessions (
                session_key, episode_id, episode_start_id, window_start_id,
                last_message_at, last_extracted_id, profile_snapshot,
                injected_speaker_ids_json, compacted_prefix_summary, updated_at
            ) VALUES ('group:100', 2, 10, 10, 1750000000, 9, '', '[]', '', 1750000000)
            """
        )
    finally:
        await db.close()

    ro_db = Database(db_path, read_only=True, immutable=True)
    await ro_db.connect()
    try:
        ms = MessageStore(ro_db)
        ss = SessionStore(ro_db, ms, SessionConfig())
        rec = await ss.get_or_create("group:100")
        assert rec.session_key == "group:100"
        assert rec.episode_id == 2
        assert rec.known_bot_user_ids == ()
    finally:
        await ro_db.close()


@pytest.mark.asyncio
async def test_dropped_media_skips_stickers_and_ext_bot_quoting_other_not_blocked(
    tmp_path: Path,
) -> None:
    """P2 fixes: sticker sha256 excluded; ext bot quoting another msg is not blocked."""
    from spectra.bot import _extract_media_sha256s

    assert _extract_media_sha256s(
        [
            {"kind": "image", "sha256": "IMG_A"},
            {"kind": "sticker", "sha256": "STK_1"},
            {"kind": "meme", "sha256": "MEME_B"},
        ]
    ) == ("img_a", "meme_b")

    clock = _FakeClock()

    def _reply_first(kw: dict[str, Any]) -> DirectorResult:
        return DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(kw["pending_messages"][0]["id"]),
                addressee="open_to_group",
                reason="test",
            ),
        )

    director = _FakeDirector(_reply_first)
    llm = _FakeLLM("正常回复")
    adapter = _FakeAdapter()
    cfg = _make_cfg(tmp_path)

    async with SpectraBot(
        cfg,
        llm_client=llm,
        director_client=director,  # type: ignore[arg-type]
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        assert bot._memory_store is not None
        await bot._memory_store.set_user_bot_status(
            "40001", is_bot=True, reason="confirmed ext bot"
        )
        t0 = 1_750_000_000
        m_old = await _append_user_msg(
            bot,
            group_id="g_p2",
            user_id="u9",
            sender_name="OldUser",
            content="更早的一条消息",
            ts=t0 - 100,
            msg_id="pm_old",
        )
        del m_old
        m_target = await _append_user_msg(
            bot,
            group_id="g_p2",
            user_id="u1",
            sender_name="Alice",
            content="大家周末想玩什么游戏",
            ts=t0,
            msg_id="pm_target",
        )
        # ExtBot explicitly quotes pm_old (NOT pm_target) within 60s -> must NOT block!
        m_ext_other = await _append_user_msg(
            bot,
            group_id="g_p2",
            user_id="40001",
            sender_name="ExtBot",
            content="回复更早那条",
            ts=t0 + 10,
            msg_id="pm_ext_other",
            reply_to_message_id="pm_old",
        )
        await bot._process_director_batch_body(
            "g_p2", (m_target, m_ext_other), trace_id="tr_p2_other_quote"
        )
        assert len(llm.calls) == 1
