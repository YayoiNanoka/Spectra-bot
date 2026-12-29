"""Regression tests for PR #70:
- Two-layer @other interception (pre-Director zero-cost filtered_at_other +
  mixed-batch starts_with_at_other signal, prompt identity boundary, and
  post-Director hard fallback for filtered_at_other / filtered_pair_private).
- Group-chat Speaker environment boundary prompt (group-only, private untouched).
- DEFAULT_DIRECTOR_PERSONA_CARD / DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT removal
  of self-referential "妈妈" / "妈妈雷达" wording.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from spectra.bot import _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT, SpectraBot
from spectra.config import (
    DEFAULT_DIRECTOR_PERSONA_CARD,
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    AppConfig,
)
from spectra.director import (
    DirectorDecision,
    DirectorMessageUpdate,
    DirectorResult,
    ReplyBrief,
)
from spectra.jev import JevDecision
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, UnmuteAnchor


class _FakeClock:
    def __init__(self, start: float = 10_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


class _FakeLLM:
    def __init__(self, reply: str = "收到，我来帮忙看看") -> None:
        self.reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    async def run_tool_loop(self, msgs: list[dict[str, Any]], **_: Any) -> AgentResult:
        self.calls.append([dict(m) for m in msgs])
        return AgentResult(
            content=self.reply,
            messages=[*msgs, {"role": "assistant", "content": self.reply}],
            steps=1,
            usage=TokenUsage(input_other=50, input_cached=20, output=10),
        )

    async def close(self) -> None:
        return None


class _FakeJev:
    async def evaluate_effort(self, **_: Any) -> JevDecision:
        return JevDecision(
            should_reply=True,
            effort="default",
            probability=1.0,
            raw_yes_prob=1.0,
            raw_no_prob=0.0,
            model="fake-jev",
            latency_ms=1.0,
        )

    async def close(self) -> None:
        return None


class _FakeDir:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.calls: list[dict[str, Any]] = []
        self.is_configured = True

    def set_usage_callback(self, cb: Any) -> None:
        return None

    async def evaluate(self, **kw: Any) -> DirectorResult:
        self.calls.append(kw)
        return self._fn(kw)

    async def close(self) -> None:
        return None


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._ms: MessageStore | None = None
        self._ts = 1_700_000_000
        self._unmute_anchors: dict[str, UnmuteAnchor] = {}

    def is_dry_run(self, group_id: str | None = None) -> bool:
        return False

    def consume_unmute_anchor(self, group_id: str) -> UnmuteAnchor | None:
        return self._unmute_anchors.pop(group_id, None)

    def get_cached_member_name(self, group_id: str | None, user_id: str) -> str | None:
        return f"User{user_id}"

    async def send_reply(
        self, text: str, *, group_id: str | None, user_id: str, **kw: Any
    ) -> int:
        self.sent.append({"text": text, "group_id": group_id, "user_id": user_id, **kw})
        self._ts += 1
        assert self._ms is not None
        uid = kw.get("self_id", "bot1") if group_id is not None else user_id
        return await self._ms.append_message(
            group_id=group_id,
            user_id=uid,
            sender_name="小鲸鱼",
            role="assistant",
            content=text,
            created_at=self._ts,
        )

    async def shutdown(self) -> None:
        return None


def _make_cfg(tmp_path: Path) -> AppConfig:
    return AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "spectra.db")},
            "napcat": {"dry_run": False},
            "trace": {
                "path": str(tmp_path / "traces.jsonl"),
                "capture_payloads": True,
            },
            "sleep": {"enabled": False},
            "memory": {"enabled": False},
            "stickers": {"enabled": False},
            "diary": {"enabled": False},
            "proactive": {"enabled": False},
            "jev": {"enabled": False, "still_fits_enabled": False},
            "director": {
                "natural_batch_debounce_sec": 0.0,
                "recall_top_k": 0,
            },
            "gate": {
                "private_debounce_sec": 0.0,
                "unanswered_backoff_threshold": 2,
                "unanswered_backoff_minutes": 20.0,
                "proactive_max_per_hour": 10,
                "density_limit_enabled": False,
            },
        }
    )


async def _persist_msg(
    bot: SpectraBot,
    *,
    group_id: str | None,
    user_id: str,
    content: str,
    ts: int,
    msg_id: str,
    is_mentioned_bot: bool = False,
    starts_with_at_other: bool = False,
) -> InboundMessage:
    assert bot._message_store is not None
    db_id = await bot._message_store.append_message(
        group_id=group_id,
        user_id=user_id,
        sender_name=f"User{user_id}",
        role="user",
        content=content,
        created_at=ts,
        platform_message_id=msg_id,
    )
    return InboundMessage(
        db_id=db_id,
        message_id=msg_id,
        self_id="bot1",
        group_id=group_id,
        user_id=user_id,
        sender_name=f"User{user_id}",
        content=content,
        is_mentioned_bot=is_mentioned_bot,
        starts_with_at_other=starts_with_at_other,
        timestamp=ts,
    )


def _dir_decision(
    *,
    action: str,
    addressee: str,
    target_msg_id: int | None = None,
    message_updates: list[DirectorMessageUpdate] | None = None,
) -> DirectorResult:
    return DirectorResult(
        message_updates=list(message_updates or []),
        decision=DirectorDecision(
            action=action,  # type: ignore[arg-type]
            addressee=addressee,  # type: ignore[arg-type]
            target_msg_id=target_msg_id,
            should_quote=True,
            effort="default",
            reason="test decision",
            reply_brief=(
                ReplyBrief(intent="engage", direction="顺着细节回应", avoid="")
                if action == "reply"
                else None
            ),
        ),
    )


def _read_traces(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "traces.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text("utf-8").splitlines()
        if line.strip()
    ]


def test_persona_card_and_director_prompts_pr70() -> None:
    """Verify persona card removes 妈妈/妈妈雷达 and prompt sets @other boundary."""
    assert "大肥鱼妈妈" not in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "妈妈雷达" not in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "大肥鱼" not in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "{bot_name}" in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "{bot_aliases}" in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "妈妈" not in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "自然第一人称「我」" in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "关怀雷达" in DEFAULT_DIRECTOR_PERSONA_CARD

    assert "妈妈雷达" not in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    assert "关怀雷达" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT

    assert "is_mentioned_bot=true" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "starts_with_at_other=true" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "鲸团" not in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "active_other_members" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "mentioned_other_names" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert 'addressee="pair_private"' in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert 'action="ignore"' in DEFAULT_DIRECTOR_SYSTEM_PROMPT

    # Maintain PR #63 de-bot invariant across default Director prompts.
    for blob in (
        DEFAULT_DIRECTOR_PERSONA_CARD,
        DEFAULT_DIRECTOR_SYSTEM_PROMPT,
        DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    ):
        assert re.search(r"\bbot\b", blob, flags=re.IGNORECASE) is None

    # Group speaker prompt contains environment boundary notice.
    assert "多人 QQ 群聊环境" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "当前提示" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "@他人" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT

    # WebUI trace labels include the new filter reasons.
    js = (
        Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    ).read_text("utf-8")
    assert "filtered_at_other" in js
    assert "filtered_pair_private" in js


@pytest.mark.asyncio
async def test_pre_director_zero_cost_filtered_at_other_single_and_multi(
    tmp_path: Path,
) -> None:
    """Pure @other single and multi batches are blocked pre-Director (0 LLM calls)."""
    clock = _FakeClock()
    llm = _FakeLLM()
    director = _FakeDir(lambda kw: _dir_decision(action="reply", addressee="to_self"))
    adapter = _FakeAdapter()

    async with SpectraBot(
        _make_cfg(tmp_path),
        llm_client=llm,
        director_client=director,
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        adapter._ms = bot._message_store
        assert bot._gate is not None
        # Enter unanswered backoff to verify pre-Director block does NOT reset it.
        bot._gate.record_group_reply("g70", proactive=True)
        bot._gate.record_group_reply("g70", proactive=True)
        assert bot._gate.get_group_rate_snapshot("g70")["in_unanswered_backoff"] is True

        # Single @other message
        m1 = await _persist_msg(
            bot,
            group_id="g70",
            user_id="u1",
            content="@鲸团(99999) 今天开黑吗",
            ts=1_700_000_010,
            msg_id="m1",
            is_mentioned_bot=False,
            starts_with_at_other=True,
        )
        await bot._process_director_batch_body("g70", (m1,), trace_id="tr-single")

        # Multi-message batch where every message is @other
        m2 = await _persist_msg(
            bot,
            group_id="g70",
            user_id="u2",
            content="@张三(12345) 帮我看下",
            ts=1_700_000_011,
            msg_id="m2",
            is_mentioned_bot=False,
            starts_with_at_other=True,
        )
        m3 = await _persist_msg(
            bot,
            group_id="g70",
            user_id="u3",
            content="@李四(67890) 你那边好了吗",
            ts=1_700_000_012,
            msg_id="m3",
            is_mentioned_bot=False,
            starts_with_at_other=True,
        )
        await bot._process_director_batch_body("g70", (m2, m3), trace_id="tr-multi")

        assert len(director.calls) == 0
        assert len(llm.calls) == 0
        assert len(adapter.sent) == 0
        assert bot._gate.get_group_rate_snapshot("g70")["in_unanswered_backoff"] is True

    traces = _read_traces(tmp_path)
    assert len(traces) == 2
    assert all(t["reason"] == "filtered_at_other" for t in traces)
    assert all(t["skip_reason"] == "filtered_at_other" for t in traces)
    assert all(t["should_reply"] is False for t in traces)


@pytest.mark.asyncio
async def test_at_other_plus_at_bot_is_not_blocked(tmp_path: Path) -> None:
    """Message starting with @other AND also @Bot passes through normally."""
    clock = _FakeClock()
    llm = _FakeLLM("来啦，这就帮你们看！")
    director = _FakeDir(
        lambda kw: _dir_decision(
            action="reply",
            addressee="to_self",
            target_msg_id=kw["pending_messages"][0]["id"],
        )
    )
    adapter = _FakeAdapter()

    async with SpectraBot(
        _make_cfg(tmp_path),
        llm_client=llm,
        director_client=director,
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        adapter._ms = bot._message_store
        m1 = await _persist_msg(
            bot,
            group_id="g70",
            user_id="u1",
            content="@张三(12345) @Bot 你们俩都来看下这个报错",
            ts=1_700_000_020,
            msg_id="m1",
            is_mentioned_bot=True,
            starts_with_at_other=True,
        )
        await bot._process_director_batch_body("g70", (m1,), trace_id="tr-both")

        assert len(director.calls) == 1
        assert director.calls[0]["pending_messages"][0]["starts_with_at_other"] is True
        assert director.calls[0]["pending_messages"][0]["is_mentioned_bot"] is True
        assert len(llm.calls) == 1
        assert len(adapter.sent) == 1


@pytest.mark.asyncio
async def test_mixed_batch_post_director_fallbacks_and_passthrough(
    tmp_path: Path,
) -> None:
    """Mixed batch forwards starts_with_at_other and runs post-Director fallbacks."""
    clock = _FakeClock()
    llm = _FakeLLM("这个报错我见过，试试清下缓存")
    next_decision: list[DirectorResult] = []
    director = _FakeDir(lambda kw: next_decision.pop(0))
    adapter = _FakeAdapter()

    async with SpectraBot(
        _make_cfg(tmp_path),
        llm_client=llm,
        director_client=director,
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        adapter._ms = bot._message_store
        assert bot._gate is not None
        # Trigger backoff to ensure bad to_self on @other does NOT reset it.
        bot._gate.record_group_reply("g70", proactive=True)
        bot._gate.record_group_reply("g70", proactive=True)
        assert bot._gate.get_group_rate_snapshot("g70")["in_unanswered_backoff"] is True

        m_at = await _persist_msg(
            bot,
            group_id="g70",
            user_id="u1",
            content="@鲸团(99999) 晚上打本吗",
            ts=1_700_000_030,
            msg_id="m_at",
            is_mentioned_bot=False,
            starts_with_at_other=True,
        )
        m_norm = await _persist_msg(
            bot,
            group_id="g70",
            user_id="u2",
            content="大家有没有遇到过 uv sync 报错",
            ts=1_700_000_031,
            msg_id="m_norm",
            is_mentioned_bot=False,
            starts_with_at_other=False,
        )

        # Case 1: Director picks @other with addressee="to_self" + action="reply"
        next_decision.append(
            _dir_decision(
                action="reply",
                addressee="to_self",
                target_msg_id=m_at.db_id,
            )
        )
        await bot._process_director_batch_body(
            "g70", (m_at, m_norm), trace_id="tr-bad-to-self"
        )
        assert len(director.calls) == 1
        assert [
            p.get("starts_with_at_other", False)
            for p in director.calls[0]["pending_messages"]
        ] == [True, False]
        assert len(llm.calls) == 0
        assert len(adapter.sent) == 0
        # Crucial: unanswered backoff MUST NOT have been reset!
        assert bot._gate.get_group_rate_snapshot("g70")["in_unanswered_backoff"] is True

        # Case 2 (real parse_director_response shape: target_msg_id=None on ignore):
        # (m_at, m_norm) where m_at is misclassified to_self in message_updates ->
        # blocked as filtered_at_other and MUST NOT reset unanswered backoff.
        next_decision.append(
            _dir_decision(
                action="ignore",
                addressee="to_self",
                target_msg_id=None,
                message_updates=[
                    DirectorMessageUpdate(msg_id=m_at.db_id, addressee="to_self"),
                    DirectorMessageUpdate(
                        msg_id=m_norm.db_id, addressee="open_to_group"
                    ),
                ],
            )
        )
        await bot._process_director_batch_body(
            "g70", (m_at, m_norm), trace_id="tr-bad-to-self-ignore"
        )
        assert len(llm.calls) == 0
        assert bot._gate.get_group_rate_snapshot("g70")["in_unanswered_backoff"] is True

        # Case 3: Contradictory addressee="pair_private" + action="reply"
        next_decision.append(
            _dir_decision(
                action="reply",
                addressee="pair_private",
                target_msg_id=m_norm.db_id,
            )
        )
        await bot._process_director_batch_body(
            "g70", (m_at, m_norm), trace_id="tr-bad-pair-private"
        )
        assert len(llm.calls) == 0
        assert len(adapter.sent) == 0

        # Case 4: Reverse mixed batch (m_norm, m_at) where m_norm is genuinely to_self
        # with action="wait", target_msg_id=None -> MUST pass as director_wait (not
        # falsely killed by trailing m_at), and under PR #75 `wait` does NOT run
        # guardrails or reset unanswered backoff from bare `to_self`.
        next_decision.append(
            _dir_decision(
                action="wait",
                addressee="to_self",
                target_msg_id=None,
                message_updates=[
                    DirectorMessageUpdate(msg_id=m_norm.db_id, addressee="to_self"),
                    DirectorMessageUpdate(msg_id=m_at.db_id, addressee="pair_private"),
                ],
            )
        )
        held = await bot._process_director_batch_body(
            "g70", (m_norm, m_at), trace_id="tr-reverse-wait-to-self"
        )
        assert held is True
        assert len(llm.calls) == 0
        assert bot._gate.get_group_rate_snapshot("g70")["in_unanswered_backoff"] is True

        # Clear backoff and advance past proactive cooldown before Case 5.
        bot._gate.record_group_engagement("g70")
        clock.now += 100.0

        # Case 5: Reverse mixed batch (m_norm, m_at) with action="reply" and omitted
        # target_msg_id=None -> falls back to m_norm and replies normally.
        next_decision.append(
            _dir_decision(
                action="reply",
                addressee="open_to_group",
                target_msg_id=None,
            )
        )
        await bot._process_director_batch_body(
            "g70", (m_norm, m_at), trace_id="tr-reverse-reply-none-target"
        )
        assert len(llm.calls) == 1
        assert len(adapter.sent) == 1
        assert adapter.sent[-1]["reply_to_msg_id"] == m_norm.message_id

        # Case 6: (m_at, m_at_bot) with batch_mentioned=True where Director mistakenly
        # sets target_msg_id=m_at.db_id -> anchor auto-corrects to m_at_bot.
        m_at_bot = await _persist_msg(
            bot,
            group_id="g70",
            user_id="u3",
            content="@Bot 帮我看下这个问题",
            ts=1_700_000_032,
            msg_id="m_at_bot",
            is_mentioned_bot=True,
            starts_with_at_other=False,
        )
        next_decision.append(
            _dir_decision(
                action="reply",
                addressee="to_self",
                target_msg_id=m_at.db_id,
            )
        )
        await bot._process_director_batch_body(
            "g70", (m_at, m_at_bot), trace_id="tr-mentioned-anchor-fix"
        )
        assert len(llm.calls) == 2
        assert len(adapter.sent) == 2
        assert adapter.sent[-1]["reply_to_msg_id"] == m_at_bot.message_id

    traces = {t["trace_id"]: t for t in _read_traces(tmp_path)}
    assert traces["tr-bad-to-self"]["reason"] == "filtered_at_other"
    assert traces["tr-bad-to-self"]["skip_reason"] == "filtered_at_other"
    assert traces["tr-bad-to-self-ignore"]["reason"] == "filtered_at_other"
    assert traces["tr-bad-to-self-ignore"]["skip_reason"] == "filtered_at_other"
    assert traces["tr-bad-pair-private"]["reason"] == "filtered_pair_private"
    assert traces["tr-bad-pair-private"]["skip_reason"] == "filtered_pair_private"
    assert traces["tr-reverse-wait-to-self"]["reason"] == "director_wait"
    assert traces["tr-reverse-reply-none-target"]["reply_sent"] is True
    assert traces["tr-mentioned-anchor-fix"]["reply_sent"] is True


@pytest.mark.asyncio
async def test_group_speaker_has_env_boundary_private_chat_untouched(
    tmp_path: Path,
) -> None:
    """Group Speaker gets group env boundary prompt; private chat does not."""
    clock = _FakeClock()
    llm = _FakeLLM("好呀")
    jev = _FakeJev()
    director = _FakeDir(
        lambda kw: _dir_decision(
            action="reply",
            addressee="open_to_group",
            target_msg_id=kw["pending_messages"][0]["id"],
        )
    )
    adapter = _FakeAdapter()

    async with SpectraBot(
        _make_cfg(tmp_path),
        llm_client=llm,
        jev_client=jev,  # type: ignore[arg-type]
        director_client=director,
        adapter=adapter,
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        adapter._ms = bot._message_store

        # 1) Group chat turn
        g_msg = await _persist_msg(
            bot,
            group_id="g70",
            user_id="u1",
            content="Python 3.12 的 asyncio 怎么用",
            ts=1_700_000_050,
            msg_id="gm1",
        )
        await bot._process_director_batch_body("g70", (g_msg,), trace_id="tr-grp")
        assert len(llm.calls) == 1
        group_sys = llm.calls[0][0]["content"]
        assert "多人 QQ 群聊环境" in group_sys
        assert "当前提示" in group_sys

        # 2) Private chat turn (PR #108: shared speaker_system.md applies to both)
        p_msg = await _persist_msg(
            bot,
            group_id=None,
            user_id="u_priv",
            content="你好呀",
            ts=1_700_000_060,
            msg_id="pm1",
        )
        assert bot._gate is not None
        await bot._gate.submit(p_msg)
        # Wait for private debounce task to complete
        while bot._gate._tasks:
            await clock.sleep(0.01)
            for task in list(bot._gate._tasks):
                await task

        assert len(llm.calls) == 2
        priv_sys = llm.calls[1][0]["content"]
        assert "【系统底座设定】" in priv_sys
        assert "【群聊环境与发言底线】" not in priv_sys
