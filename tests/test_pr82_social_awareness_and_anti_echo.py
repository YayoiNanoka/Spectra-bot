"""Regression tests for PR #82:
- Stateless two-tier ``continues_at_other`` inheritance (zero in-memory dict,
  preserves Director topic CRUD, deterministic ``filtered_at_other_followup``
  for strong tier, ``to_self`` hard ban for weak tier).
- Director ``_SCHEMA_BLOCK`` with ``reason`` before ``action`` (both non-reply
  and reply) and backward-compatible parsing.
- Demotion of pure forwarded meme / title-card messages and anti-echo gate.
- Deduplicated Speaker prompt with 3 ❌->✅ anti-echo examples & gentle attitude.
- ``<system-reminder>`` ``相关记忆`` cross-member boundary line.
- Genericized default prompts (zero DeepSeek/Claude/hardcoded name leftovers),
  group profile synthesis & memory extraction single-line additions, and
  byte-for-byte ``config.example.json`` sync.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from spectra.bot import (
    _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT,
    SpectraBot,
    _compute_at_other_followups,
    _extract_leading_reply_name,
    _parse_at_other_targets,
    _strip_leading_reply_prefix,
)
from spectra.config import (
    DEFAULT_DIRECTOR_PERSONA_CARD,
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT,
    DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT,
    AppConfig,
    save_config,
)
from spectra.director import (
    _SCHEMA_BLOCK,
    DirectorDecision,
    DirectorMessageUpdate,
    DirectorResult,
    ReplyBrief,
    _parse_director_json_object,
    build_director_system_prompt,
    parse_director_response,
)
from spectra.jev import JevDecision
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import MessageRecord, MessageStore
from spectra.napcat import InboundMessage, UnmuteAnchor
from spectra.sessions import format_director_dynamic_reminder


class _FakeClock:
    def __init__(self, start: float = 10_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


class _FakeLLM:
    def __init__(self, reply: str = "收到，我先看看") -> None:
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
            sender_name="Spectra",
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
            "napcat": {
                "dry_run": False,
                "bot_name": "Spectra",
                "bot_aliases": ["小谱"],
            },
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
                "enabled": True,
                "topic_promote_min_messages": 2,
                "natural_batch_debounce_sec": 0.0,
                "recall_top_k": 0,
            },
            "gate": {
                "private_debounce_sec": 0.0,
                "unanswered_backoff_threshold": 5,
                "unanswered_backoff_minutes": 20.0,
                "proactive_max_per_hour": 30,
                "density_limit_enabled": False,
            },
        }
    )


def _mk_inbound(
    db_id: int,
    *,
    user_id: str,
    sender_name: str,
    content: str,
    timestamp: int,
    message_id: str = "",
    group_id: str = "g82",
    self_id: str = "bot1",
    is_mentioned_bot: bool = False,
    starts_with_at_other: bool = False,
    reply_to_message_id: str | None = None,
) -> InboundMessage:
    return InboundMessage(
        db_id=db_id,
        message_id=message_id or f"plat_{db_id}",
        self_id=self_id,
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        content=content,
        is_mentioned_bot=is_mentioned_bot,
        starts_with_at_other=starts_with_at_other,
        timestamp=timestamp,
        reply_to_message_id=reply_to_message_id,
    )


# ---------------------------------------------------------------------------
# 1. Pure helper tests for continues_at_other
# ---------------------------------------------------------------------------


def test_strip_reply_prefix_and_parse_at_other_targets() -> None:
    assert (
        _strip_leading_reply_prefix("[回复 张三: [图片]] @李四(1002)") == "@李四(1002)"
    )
    assert _extract_leading_reply_name("[回复 [AFK]张三: 你好] 确实") == "[AFK]张三"
    assert _extract_leading_reply_name("[回复 [VIP]李四]") == "[VIP]李四"
    # Quoted @other inside [回复 ...] must NOT be mistaken for an @other target.
    targets, is_pure = _parse_at_other_targets(
        "[回复 张三: @王五(1003) 哈哈] 这张图不错", self_id="bot1"
    )
    assert targets == []
    assert is_pure is False

    # Pure @other (trailing spaces/punctuation allowed).
    targets, is_pure = _parse_at_other_targets("@张三(1002) ！ ", self_id="bot1")
    assert targets == [("1002", "张三")]
    assert is_pure is True

    # Text + @other -> not pure.
    targets, is_pure = _parse_at_other_targets("刀塔怎么样 @张三(1002)", self_id="bot1")
    assert targets == [("1002", "张三")]
    assert is_pure is False

    # Self QQ is ignored.
    targets, is_pure = _parse_at_other_targets("@Spectra(bot1)", self_id="bot1")
    assert targets == []
    assert is_pure is False


def test_compute_at_other_followups_clearing_and_tiers() -> None:
    base_ts = 1_700_000_000

    # (a) Pure @other + target replies "？" + followup image within 30s -> STRONG.
    history = [
        MessageRecord(
            id=1,
            group_id="g82",
            user_id="u10",
            sender_name="小甲",
            role="user",
            content="@小乙(u11)",
            created_at=base_ts,
            platform_message_id="p1",
        ),
        MessageRecord(
            id=2,
            group_id="g82",
            user_id="u11",
            sender_name="小乙",
            role="user",
            content="？",
            created_at=base_ts + 3,
            platform_message_id="p2",
        ),
    ]
    m3 = _mk_inbound(
        3,
        user_id="u10",
        sender_name="小甲",
        content="[图片: 截图]",
        timestamp=base_ts + 10,
    )
    res = _compute_at_other_followups(
        history,
        [m3],
        self_id="bot1",
        bot_name="Spectra",
        replied_authors={"p1": ("user", "u10"), "p2": ("user", "u11")},
    )
    assert 3 in res
    assert res[3].target_qq == "u11"
    assert res[3].target_name == "小乙"
    assert res[3].gap_sec == 10
    assert res[3].is_strong is True

    # (b) Same-batch: pure @other and image in the same batch -> STRONG.
    b1 = _mk_inbound(
        10,
        user_id="u10",
        sender_name="小甲",
        content="@小乙(u11)",
        timestamp=base_ts,
        starts_with_at_other=True,
    )
    b2 = _mk_inbound(
        11,
        user_id="u10",
        sender_name="小甲",
        content="[图片: 梗图]",
        timestamp=base_ts + 4,
    )
    res_batch = _compute_at_other_followups(
        [], [b1, b2], self_id="bot1", bot_name="Spectra"
    )
    assert 10 not in res_batch
    assert 11 in res_batch and res_batch[11].is_strong is True
    assert res_batch[11].target_name == "小乙"

    # (c) >= 2 unrelated third-party substantive messages -> CLEARED.
    history_busy = [
        history[0],
        MessageRecord(
            id=2,
            group_id="g82",
            user_id="u99",
            sender_name="路人甲",
            role="user",
            content="今天天气不错",
            created_at=base_ts + 2,
        ),
        MessageRecord(
            id=3,
            group_id="g82",
            user_id="u98",
            sender_name="路人乙",
            role="user",
            content="确实挺舒服的",
            created_at=base_ts + 4,
        ),
    ]
    m4 = _mk_inbound(
        4,
        user_id="u10",
        sender_name="小甲",
        content="[图片: 截图]",
        timestamp=base_ts + 8,
    )
    assert (
        _compute_at_other_followups(
            history_busy, [m4], self_id="bot1", bot_name="Spectra"
        )
        == {}
    )

    # (d) 1 substantive + 1 punctuation-only third-party -> NOT cleared.
    history_light = [
        history[0],
        MessageRecord(
            id=2,
            group_id="g82",
            user_id="u99",
            sender_name="路人甲",
            role="user",
            content="？",
            created_at=base_ts + 2,
        ),
        MessageRecord(
            id=3,
            group_id="g82",
            user_id="u98",
            sender_name="路人乙",
            role="user",
            content="哈哈哈哈",
            created_at=base_ts + 4,
        ),
    ]
    res_light = _compute_at_other_followups(
        history_light, [m4], self_id="bot1", bot_name="Spectra"
    )
    assert 4 in res_light and res_light[4].is_strong is True

    # (e) Reply to third party -> CLEARED; reply to original target -> KEPT.
    m_reply_third = _mk_inbound(
        5,
        user_id="u10",
        sender_name="小甲",
        content="[回复 路人甲: 今天天气不错] 确实",
        timestamp=base_ts + 8,
        reply_to_message_id="p_third",
    )
    assert (
        _compute_at_other_followups(
            [history[0]],
            [m_reply_third],
            self_id="bot1",
            bot_name="Spectra",
            replied_authors={"p_third": ("user", "u99")},
        )
        == {}
    )
    m_reply_target = _mk_inbound(
        6,
        user_id="u10",
        sender_name="小甲",
        content="[回复 小乙: ？] 看这张",
        timestamp=base_ts + 8,
        reply_to_message_id="p2",
    )
    res_reply_target = _compute_at_other_followups(
        history,
        [m_reply_target],
        self_id="bot1",
        bot_name="Spectra",
        replied_authors={"p2": ("user", "u11")},
    )
    assert 6 in res_reply_target and res_reply_target[6].is_strong is True

    # (f) Mentioning bot in M or in between -> CLEARED.
    m_at_bot = _mk_inbound(
        7,
        user_id="u10",
        sender_name="小甲",
        content="@Bot Spectra 帮我看看",
        timestamp=base_ts + 8,
        is_mentioned_bot=True,
    )
    assert (
        _compute_at_other_followups(
            [history[0]], [m_at_bot], self_id="bot1", bot_name="Spectra"
        )
        == {}
    )
    history_mid_bot = [
        history[0],
        MessageRecord(
            id=2,
            group_id="g82",
            user_id="u10",
            sender_name="小甲",
            role="user",
            content="Spectra 你在吗",
            created_at=base_ts + 4,
        ),
    ]
    assert (
        _compute_at_other_followups(
            history_mid_bot, [m4], self_id="bot1", bot_name="Spectra"
        )
        == {}
    )

    # (g) Weak tier: text + @other <= 60s, or pure @other in 31..60s.
    history_text_at = [
        MessageRecord(
            id=1,
            group_id="g82",
            user_id="u10",
            sender_name="小甲",
            role="user",
            content="刀塔怎么样 @小乙(u11)",
            created_at=base_ts,
        ),
    ]
    m_weak1 = _mk_inbound(
        2,
        user_id="u10",
        sender_name="小甲",
        content="昨晚那把真离谱",
        timestamp=base_ts + 6,
    )
    res_w1 = _compute_at_other_followups(
        history_text_at, [m_weak1], self_id="bot1", bot_name="Spectra"
    )
    assert 2 in res_w1 and res_w1[2].is_strong is False and res_w1[2].gap_sec == 6

    m_weak2 = _mk_inbound(
        3,
        user_id="u10",
        sender_name="小甲",
        content="[图片: 截图]",
        timestamp=base_ts + 45,
    )
    res_w2 = _compute_at_other_followups(
        [history[0]], [m_weak2], self_id="bot1", bot_name="Spectra"
    )
    assert 3 in res_w2 and res_w2[3].is_strong is False and res_w2[3].gap_sec == 45

    # (h) Expired > 60s -> CLEARED.
    m_expired = _mk_inbound(
        4,
        user_id="u10",
        sender_name="小甲",
        content="[图片: 截图]",
        timestamp=base_ts + 61,
    )
    assert (
        _compute_at_other_followups(
            [history[0]], [m_expired], self_id="bot1", bot_name="Spectra"
        )
        == {}
    )

    # (i) Peer nickname overlapping bot_name/bot_aliases MUST NOT false-clear.
    history_colliding = [
        MessageRecord(
            id=1,
            group_id="g82",
            user_id="u10",
            sender_name="小甲",
            role="user",
            content="@小谱同学(u22)",
            created_at=base_ts,
        ),
    ]
    m_col = _mk_inbound(
        2,
        user_id="u10",
        sender_name="小甲",
        content="[图片: 截图]",
        timestamp=base_ts + 5,
    )
    res_col = _compute_at_other_followups(
        history_colliding,
        [m_col],
        self_id="bot1",
        bot_name="Spectra",
        bot_aliases=["小谱"],
        active_other_members=[],
    )
    assert 2 in res_col
    assert res_col[2].target_qq == "u22"
    assert res_col[2].target_name == "小谱同学"
    assert res_col[2].is_strong is True

    # Explicitly addressing bot alias outside @other span DOES clear.
    history_col_and_bot = [
        MessageRecord(
            id=1,
            group_id="g82",
            user_id="u10",
            sender_name="小甲",
            role="user",
            content="@小谱同学(u22) 顺便问下小谱",
            created_at=base_ts,
        ),
    ]
    assert (
        _compute_at_other_followups(
            history_col_and_bot,
            [m_col],
            self_id="bot1",
            bot_name="Spectra",
            bot_aliases=["小谱"],
            active_other_members=[],
        )
        == {}
    )

    # (j) Intervening message by U replying to an unresolved third party -> CLEARED.
    history_mid_reply_third = [
        history[0],
        MessageRecord(
            id=2,
            group_id="g82",
            user_id="u10",
            sender_name="小甲",
            role="user",
            content="[回复 [AFK]路人丙: 哈哈] 确实",
            created_at=base_ts + 4,
            reply_to_message_id="p_missing_third",
        ),
    ]
    m_after_mid = _mk_inbound(
        3,
        user_id="u10",
        sender_name="小甲",
        content="[图片: 截图]",
        timestamp=base_ts + 8,
    )
    assert (
        _compute_at_other_followups(
            history_mid_reply_third,
            [m_after_mid],
            self_id="bot1",
            bot_name="Spectra",
            replied_authors={},
        )
        == {}
    )


# ---------------------------------------------------------------------------
# 2. End-to-end SpectraBot tests: strong tier preserves topic CRUD + blocks,
#    weak tier passes continues_at_other and hard-bans to_self
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_strong_at_other_followup_runs_director_crud_and_blocks(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path)
    clock = _FakeClock()
    adapter = _FakeAdapter()
    llm = _FakeLLM()
    director = _FakeDir(
        lambda kw: DirectorResult(
            message_updates=[
                DirectorMessageUpdate(
                    msg_id=kw["pending_messages"][-1]["id"],
                    topic_op="promote_new",
                    title="双人截图交流",
                    summary="小甲发图给小乙看",
                    seed_msg_ids=(
                        kw["history_messages"][0]["id"],
                        kw["pending_messages"][-1]["id"],
                    ),
                )
            ],
            decision=DirectorDecision(
                action="reply",
                addressee="open_to_group",
                target_msg_id=kw["pending_messages"][-1]["id"],
                reason="误判开放接话",
                reply_brief=ReplyBrief(intent="react", avoid=""),
            ),
        )
    )
    async with SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        adapter=adapter,  # type: ignore[arg-type]
        jev_client=_FakeJev(),  # type: ignore[arg-type]
        director_client=director,  # type: ignore[arg-type]
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        assert bot._message_store is not None
        assert bot._topic_store is not None
        adapter._ms = bot._message_store

        ts = 1_700_000_100
        id1 = await bot._message_store.append_message(
            group_id="g82",
            user_id="u10",
            sender_name="小甲",
            role="user",
            content="@小乙(u11)",
            created_at=ts,
            platform_message_id="p1",
        )
        id2 = await bot._message_store.append_message(
            group_id="g82",
            user_id="u10",
            sender_name="小甲",
            role="user",
            content="[图片: 一张搞笑截图]",
            created_at=ts + 7,
            platform_message_id="p2",
        )
        m2 = _mk_inbound(
            id2,
            user_id="u10",
            sender_name="小甲",
            content="[图片: 一张搞笑截图]",
            timestamp=ts + 7,
            message_id="p2",
        )
        await bot._process_director_batch_body("g82", (m2,), trace_id="tr-strong")

        # Director WAS called (topic CRUD preserved!) with continues_at_other.
        assert len(director.calls) == 1
        pending = director.calls[0]["pending_messages"]
        assert pending[0]["continues_at_other"] == "小乙"
        assert pending[0]["continues_at_other_gap_sec"] == 7

        # Topic CRUD was applied in DB!
        topics = await bot._topic_store.list_active_topics("group:g82")
        assert any(t.title == "双人截图交流" for t in topics)
        rec2 = await bot._message_store.get_message(id2)
        assert rec2 is not None and rec2.topic_id is not None
        assert id1 > 0

        # Speaker was NOT called and reply was blocked as filtered_at_other_followup.
        assert len(llm.calls) == 0
        assert len(adapter.sent) == 0

        trace_lines = [
            json.loads(line)
            for line in (tmp_path / "traces.jsonl").read_text("utf-8").splitlines()
            if line.strip()
        ]
        assert trace_lines
        assert trace_lines[-1]["skip_reason"] == "filtered_at_other_followup"
        assert trace_lines[-1]["reason"] == "filtered_at_other_followup"


@pytest.mark.asyncio
async def test_weak_at_other_followup_hard_bans_to_self(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    clock = _FakeClock()
    adapter = _FakeAdapter()
    llm = _FakeLLM("哈哈确实离谱")
    director = _FakeDir(
        lambda kw: DirectorResult(
            message_updates=[
                DirectorMessageUpdate(
                    msg_id=kw["pending_messages"][-1]["id"],
                    topic_op="none",
                )
            ],
            decision=DirectorDecision(
                action="reply",
                addressee="to_self",
                target_msg_id=kw["pending_messages"][-1]["id"],
                reason="误判为 to_self",
                reply_brief=ReplyBrief(intent="react", avoid=""),
            ),
        )
    )
    async with SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        adapter=adapter,  # type: ignore[arg-type]
        jev_client=_FakeJev(),  # type: ignore[arg-type]
        director_client=director,  # type: ignore[arg-type]
        clock_fn=clock,
        sleep_fn=clock.sleep,
    ) as bot:
        assert bot._message_store is not None
        adapter._ms = bot._message_store

        ts = 1_700_000_200
        await bot._message_store.append_message(
            group_id="g82",
            user_id="u10",
            sender_name="小甲",
            role="user",
            content="刀塔怎么样 @小乙(u11)",
            created_at=ts,
            platform_message_id="p1",
        )
        id2 = await bot._message_store.append_message(
            group_id="g82",
            user_id="u10",
            sender_name="小甲",
            role="user",
            content="昨晚那把翻盘太离谱了",
            created_at=ts + 12,
            platform_message_id="p2",
        )
        m2 = _mk_inbound(
            id2,
            user_id="u10",
            sender_name="小甲",
            content="昨晚那把翻盘太离谱了",
            timestamp=ts + 12,
            message_id="p2",
        )
        await bot._process_director_batch_body("g82", (m2,), trace_id="tr-weak")

        assert len(director.calls) == 1
        pending = director.calls[0]["pending_messages"]
        assert pending[0]["continues_at_other"] == "小乙"
        assert pending[0]["continues_at_other_gap_sec"] == 12

        # Weak tier does NOT block, but hard-bans to_self -> initiation.
        assert bot._trace_payload_store is not None
        payload_rec = await bot._trace_payload_store.get_payload("tr-weak")
        assert payload_rec is not None
        director_info = (payload_rec.get("payload") or {}).get("director") or {}
        assert director_info.get("reply_kind") == "initiation"
        assert director_info.get("addressee_overridden_from_to_self") is True
        assert director_info.get("continues_at_other") == "小乙"
        assert director_info.get("continues_at_other_gap_sec") == 12
        trace_lines = [
            json.loads(line)
            for line in (tmp_path / "traces.jsonl").read_text("utf-8").splitlines()
            if line.strip()
        ]
        assert trace_lines
        assert trace_lines[-1].get("skip_reason") != "filtered_at_other_followup"


# ---------------------------------------------------------------------------
# 3. Director schema key order & backward-compatible parsing
# ---------------------------------------------------------------------------


def test_director_schema_reason_before_action_and_compat_parsing() -> None:
    lines = [line for line in _SCHEMA_BLOCK.splitlines() if '"action"' in line]
    assert len(lines) == 2
    for line in lines:
        assert line.index('"reason"') < line.index('"action"')

    # New key order (reason before action)
    raw_new = json.dumps(
        {
            "message_updates": [{"msg_id": 101, "topic_op": "none"}],
            "decision": {
                "addressee": "open_to_group",
                "reason": "我手滑打翻过两次键盘可以自嘲接一句",
                "action": "reply",
                "target_msg_id": 101,
                "should_quote": False,
                "effort": "low",
                "reply_brief": {"intent": "humor", "avoid": ""},
            },
        },
        ensure_ascii=False,
    )
    parsed_new = _parse_director_json_object(raw_new)
    assert parsed_new is not None
    res_new = parse_director_response(parsed_new)
    assert res_new is not None
    _, dec_new = res_new
    assert dec_new.action == "reply"
    assert dec_new.reason == "我手滑打翻过两次键盘可以自嘲接一句"
    assert dec_new.target_msg_id == 101

    # Legacy key order (action before reason) still parses cleanly
    raw_old = json.dumps(
        {
            "message_updates": [],
            "decision": {
                "addressee": "open_to_group",
                "action": "ignore",
                "reason": "纯转发梗图无新角度",
            },
        },
        ensure_ascii=False,
    )
    parsed_old = _parse_director_json_object(raw_old)
    assert parsed_old is not None
    res_old = parse_director_response(parsed_old)
    assert res_old is not None
    _, dec_old = res_old
    assert dec_old.action == "ignore"
    assert dec_old.reason == "纯转发梗图无新角度"


# ---------------------------------------------------------------------------
# 4. Prompt invariants, Speaker reminder, config.example.json byte-for-byte sync
# ---------------------------------------------------------------------------


def test_speaker_reminder_memory_boundary_and_prompt_anti_echo() -> None:
    reminder = format_director_dynamic_reminder(recalled_memories=["群友A 擅长画画"])
    assert "相关记忆（仅背景参考，勿把他人特点套到自己头上）：" in reminder
    assert "- 群友A 擅长画画" in reminder

    assert "❌" not in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "✅" not in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "2–12 字" not in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "长度服从表达" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "换词复述" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "头皮发麻" not in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "噎得我先喝口水" not in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "穿搭" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "刻薄打分" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "[NO_REPLY]" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "&&" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT


def test_default_prompts_generic_and_example_config_sync(tmp_path: Path) -> None:
    forbidden = re.compile(
        r"DeepSeek|Claude|大模型对比调侃|鲸团|雷妮|小鲸鱼|大肥鱼|D指导"
    )
    for blob in (
        DEFAULT_DIRECTOR_PERSONA_CARD,
        DEFAULT_DIRECTOR_SYSTEM_PROMPT,
        DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
        DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT,
        DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT,
        _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT,
    ):
        assert forbidden.search(blob) is None, f"Forbidden token found in: {blob[:80]}"

    assert "continues_at_other" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "纯转发梗图" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    assert "先在 `reason` 写出不复述原话/图面文字的新角度" in (
        DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    )
    assert "existing_group_profile" in DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT
    assert "主动删除，严禁沿袭" in DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT
    assert "严禁凭外部常识把群内简称脑补成另一部作品名" in (
        DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT
    )

    # Render {bot_name} in criteria too!
    rendered = build_director_system_prompt(bot_name="Nova", bot_aliases=["小诺"])
    assert "{bot_name}" not in rendered
    assert "Nova" in rendered

    # still_fits_enabled stays False
    cfg = AppConfig()
    assert cfg.jev.still_fits_enabled is False

    # config.example.json 100% byte-for-byte identical to AppConfig()
    example_path = Path(__file__).resolve().parent.parent / "config.example.json"
    regenerated = tmp_path / "config.example.json"
    save_config(cfg, regenerated)
    assert example_path.read_bytes() == regenerated.read_bytes()
