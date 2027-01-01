"""PR #145 regression tests: two-stage Director/Speaker [NO_REPLY] & Vision focus."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from spectra.bot import SpectraBot
from spectra.config import (
    DEFAULT_DIRECTOR_PERSONA_CARD,
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    DEFAULT_VISION_OTHER_PROMPT,
    AppConfig,
    save_config,
)
from spectra.director import (
    _SCHEMA_BLOCK,
    DirectorDecision,
    DirectorResult,
    ReplyBrief,
    _parse_reply_brief,
    build_director_system_prompt,
    parse_director_response,
)
from spectra.gate import GateDecision
from spectra.llm import LLMResponse, TokenUsage
from spectra.napcat import InboundMessage
from spectra.prompts import DEFAULT_SPEAKER_SYSTEM_PROMPT
from spectra.sessions import format_director_dynamic_reminder


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent_group: list[tuple[str, str]] = []

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    async def send_group_msg(self, group_id: str, text: str, **kwargs: Any) -> str:
        del kwargs
        self.sent_group.append((group_id, text))
        return "out-1"

    async def send_private_msg(self, user_id: str, text: str, **kwargs: Any) -> str:
        del user_id, text, kwargs
        return "out-dm-1"

    async def send_group_image(self, group_id: str, path: Path, **kwargs: Any) -> str:
        del group_id, path, kwargs
        return "img-1"

    async def send_private_image(self, user_id: str, path: Path, **kwargs: Any) -> str:
        del user_id, path, kwargs
        return "img-dm-1"

    def get_group_member_name(self, group_id: str, user_id: str) -> str | None:
        del group_id, user_id
        return None


class _FakeDirectorClient:
    is_configured = True

    def __init__(self, decision: DirectorDecision) -> None:
        self._decision = decision

    async def evaluate(self, **kwargs: Any) -> DirectorResult:
        pm = kwargs["pending_messages"][-1]
        dec = DirectorDecision(
            action=self._decision.action,
            addressee=self._decision.addressee,
            target_msg_id=int(pm["id"]),
            should_quote=self._decision.should_quote,
            effort=self._decision.effort,
            reason=self._decision.reason,
            reply_brief=self._decision.reply_brief,
        )
        return DirectorResult(
            message_updates=[],
            decision=dec,
            model="fake-director",
            latency_ms=5.0,
        )

    async def close(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None


class _FakeSpeakerAndCriticLLM:
    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.speaker_calls: list[list[dict[str, Any]]] = []
        self.critic_calls = 0

    async def run_tool_loop(
        self,
        messages: Sequence[dict[str, Any]],
        **kwargs: Any,
    ) -> SimpleNamespace:
        del kwargs
        msg_list = list(messages)
        self.speaker_calls.append(msg_list)
        return SimpleNamespace(
            content=self.reply_text,
            model="fake-speaker",
            steps=1,
            tool_calls=[],
            usage=TokenUsage(input_other=20, input_cached=0, output=5, reasoning=0),
            messages=msg_list + [{"role": "assistant", "content": self.reply_text}],
        )

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        del messages, kwargs
        self.critic_calls += 1
        return LLMResponse(
            content='{"verdict": "PASS", "reason": "ok"}',
            model="fake-critic",
            usage=TokenUsage(input_other=10, output=5),
        )

    async def close(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None


class _RecordingReplyRefStore:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def recall(self, query: str, **kwargs: Any) -> list[Any]:
        self.calls.append({"query": query, **kwargs})
        return []


def test_reply_brief_and_schema_remove_focus_completely() -> None:
    """ReplyBrief & _SCHEMA_BLOCK have no focus field; legacy focus is ignored."""
    field_names = {f.name for f in fields(ReplyBrief)}
    assert "focus" not in field_names
    assert '"focus"' not in _SCHEMA_BLOCK
    assert (
        '"reply_brief":{"intent":"help|humor|care|react","avoid":""}' in _SCHEMA_BLOCK
    )

    # Unexpected legacy focus key is cleanly ignored without raising.
    parsed_brief = _parse_reply_brief(
        {"intent": "humor", "focus": "SENTINEL_FOCUS", "avoid": ""},
        (),
    )
    assert parsed_brief == ReplyBrief(intent="humor", direction="", avoid="")
    serialized = parsed_brief.to_dict()
    assert "focus" not in serialized
    assert "SENTINEL_FOCUS" not in json.dumps(serialized, ensure_ascii=False)

    # Full Director JSON response with legacy focus parses cleanly and drops focus.
    parsed_resp = parse_director_response(
        {
            "message_updates": [],
            "decision": {
                "addressee": "open_to_group",
                "reason": "群友分享了有实质内容的截图",
                "action": "reply",
                "target_msg_id": 55,
                "should_quote": False,
                "effort": "low",
                "reply_brief": {
                    "intent": "react",
                    "focus": "SENTINEL_FOCUS",
                    "avoid": "",
                },
            },
        }
    )
    assert parsed_resp is not None
    dec = parsed_resp[1]
    assert dec.reply_brief is not None
    assert "focus" not in dec.reply_brief.to_dict()

    # Neither mapping nor dataclass leaks focus into Speaker dynamic reminder.
    rem_dict = format_director_dynamic_reminder(
        target_sender="小甲",
        target_seq=5,
        reply_brief={"intent": "humor", "focus": "SENTINEL_FOCUS", "avoid": ""},
        reply_kind="initiation",
    )
    assert "SENTINEL_FOCUS" not in rem_dict
    assert "切入焦点" not in rem_dict


@pytest.mark.asyncio
async def test_reply_ref_recall_never_uses_reply_brief_focus_but_keeps_focus_query_vec(
    tmp_path: Path,
) -> None:
    """Short <8-char messages ignore reply_brief.focus; focus_query_vec stays intact."""
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    bot = SpectraBot(
        cfg,
        adapter=_FakeAdapter(),
        llm_client=_FakeSpeakerAndCriticLLM("ok"),  # type: ignore[arg-type]
    )
    rec_store = _RecordingReplyRefStore()
    bot._reply_ref_store = rec_store  # type: ignore[assignment]

    short_msg = InboundMessage(
        db_id=1,
        message_id="m1",
        self_id="99999",
        group_id="1001",
        user_id="2001",
        sender_name="小乙",
        content="哈哈",  # < 8 chars
        is_mentioned_bot=False,
        starts_with_at_other=False,
        timestamp=1_766_560_800,
    )
    decision = GateDecision(
        session_key="group:1001",
        group_id="1001",
        user_id="2001",
        self_id="99999",
        messages=(short_msg,),
        should_reply=True,
        reason="director_reply",
        effort="low",
        reply_to_msg_id="m1",
        batch_mentioned=False,
        shadow=False,
    )
    sentinel_vec = b"\x01\x02\x03\x04"
    dir_res = DirectorResult(
        message_updates=[],
        decision=DirectorDecision(
            action="reply",
            addressee="open_to_group",
            target_msg_id=1,
            reply_brief=ReplyBrief(intent="humor", avoid=""),
        ),
    )
    await bot._recall_reply_refs(
        decision=decision,
        persona=SimpleNamespace(persona_id="default"),  # type: ignore[arg-type]
        director_ctx={
            "dir_res": dir_res,
            "target_msg": short_msg,
            "focus_query_vec": sentinel_vec,
        },
        batch_ts=1_766_560_800,
    )

    assert len(rec_store.calls) == 1
    call = rec_store.calls[0]
    assert call["query"] == "哈哈"
    assert "SENTINEL_FOCUS" not in call["query"]
    assert call["precomputed_query_vec"] == sentinel_vec


def test_dynamic_reminder_initiation_vs_solicited_no_reply_gate() -> None:
    """Initiation injects default-[NO_REPLY] gate first; solicited kinds do not."""
    tz = ZoneInfo("Asia/Shanghai")
    ts = int(datetime(2026, 12, 30, 14, 0, tzinfo=tz).timestamp())

    rem_init = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        target_sender="阿哲",
        target_seq=8,
        target_timestamp=ts,
        reply_brief=ReplyBrief(intent="humor", avoid=""),
        reply_kind="initiation",
        sticker_nudge=True,
    )
    gate_phrase = (
        "你只是旁观群友，默认不插话。发言前先默想："
        "结合原话和图片，对方真正想表达或分享的亮点是什么？"
        "相关人物、因果、事实和机制，我真的理解且无需猜测吗？"
        "这句话是普通群友真想发的，有自己的意思，而非复述、同义反复或硬抬杠吗？"
        "任一点拿不准，就只输出 [NO_REPLY]。不要输出判断过程。"
    )
    assert gate_phrase in rem_init
    assert (
        "候选消息：#8 阿哲 (14:00)（可跳过；若开口，参考方向：玩梗吐槽）。" in rem_init
    )
    assert "若决定开口：保持你当前人设的自然口吻" in rem_init
    assert "若决定开口且适合配图：可在文字末尾另起一行加 &&通用画面动作&&" in rem_init
    assert "切入焦点" not in rem_init
    # Gate appears BEFORE bubble guidance and sticker nudge.
    assert rem_init.index(gate_phrase) < rem_init.index("若决定开口：")
    assert rem_init.index("若决定开口：") < rem_init.index("若决定开口且适合配图：")

    for solicited_kind in ("mentioned", "continuation"):
        rem_sol = format_director_dynamic_reminder(
            timestamp=ts,
            tz=tz,
            target_sender="阿哲",
            target_seq=8,
            target_timestamp=ts,
            reply_brief=ReplyBrief(intent="humor", avoid=""),
            reply_kind=solicited_kind,
            sticker_nudge=True,
        )
        assert "你只是旁观群友，默认不插话" not in rem_sol
        assert "[NO_REPLY]" not in rem_sol
        assert "若决定开口：" not in rem_sol
        assert "若决定开口且适合配图：" not in rem_sol
        assert "这句在接 #8 阿哲 (14:00) 的话，玩梗吐槽。" in rem_sol
        assert "这轮很适合配一个表情增强情绪：可在文字末尾另起一行加" in rem_sol


@pytest.mark.asyncio
async def test_e2e_speaker_no_reply_on_initiation_skips_critic_delivery_and_quota(
    tmp_path: Path,
) -> None:
    """Speaker [NO_REPLY] on initiation skips Critic Gate, delivery, and quota."""
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.trace.capture_payloads = True
    cfg.director.natural_batch_debounce_sec = 0.0
    cfg.director.critic_gate_enabled = True
    cfg.gate.proactive_max_per_hour = 3

    adapter = _FakeAdapter()
    llm = _FakeSpeakerAndCriticLLM("[NO_REPLY]")
    dir_client = _FakeDirectorClient(
        DirectorDecision(
            action="reply",
            addressee="open_to_group",
            should_quote=False,
            effort="default",
            reason="群友分享了一张有具体内容的截图",
            reply_brief=ReplyBrief(intent="react", avoid=""),
        )
    )
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=llm,  # type: ignore[arg-type]
        director_client=dir_client,  # type: ignore[arg-type]
    )

    async with bot:
        assert bot.message_store is not None
        assert bot._gate is not None
        group_id = "100145"
        mid, _seq = await bot.message_store.append_message_with_seq(
            group_id=group_id,
            user_id="20001",
            sender_name="小丙",
            role="user",
            content="[图片: 一张陌生界面的截图]",
            created_at=1_766_560_800,
        )
        inbound = InboundMessage(
            db_id=mid,
            message_id="m-init-1",
            self_id="99999",
            group_id=group_id,
            user_id="20001",
            sender_name="小丙",
            content="[图片: 一张陌生界面的截图]",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=1_766_560_800,
        )

        # Snapshot quota/rhythm before the abstained turn.
        rhythm_before = bot._gate.get_group_rhythm(group_id)
        assert rhythm_before["hourly_remaining"] == 3
        assert rhythm_before["in_unanswered_backoff"] is False

        await bot._process_director_batch_body(
            group_id, (inbound,), trace_id="tr_pr145_noreplay"
        )

        # 1. Speaker ran once; Critic Gate skipped; zero messages sent.
        assert len(llm.speaker_calls) == 1
        assert llm.critic_calls == 0
        assert adapter.sent_group == []

        # 2. Zero hourly quota / cooldown / unanswered backoff consumed.
        rhythm_after = bot._gate.get_group_rhythm(group_id)
        assert rhythm_after["hourly_remaining"] == 3
        assert rhythm_after["in_unanswered_backoff"] is False

        # 3. Trace records skip_reason="speaker_no_reply".
        trace_lines = [
            json.loads(line)
            for line in cfg.trace.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert trace_lines
        last_trace = trace_lines[-1]
        assert last_trace["skip_reason"] == "speaker_no_reply"
        assert last_trace.get("reply_chars", 0) == 0


def test_prompts_schema_vision_and_config_example_contracts(tmp_path: Path) -> None:
    """Verify Director, Speaker, Vision focal note & config.example.json contracts."""
    full_director = build_director_system_prompt()
    assert len(full_director) <= 4800

    # reason strictly before action in both non-reply & reply schema lines.
    action_lines = [ln for ln in _SCHEMA_BLOCK.splitlines() if '"action"' in ln]
    assert len(action_lines) == 2
    for ln in action_lines:
        assert ln.index('"reason"') < ln.index('"action"')
    assert "原文之外的新角度" not in _SCHEMA_BLOCK
    assert "原文外的新角度" not in _SCHEMA_BLOCK
    assert "≤30字简述放行理由" in _SCHEMA_BLOCK
    assert "≤30字简述等待或忽略理由" in _SCHEMA_BLOCK

    # No standalone 'bot' leak in Director system prompt.
    assert re.search(r"\bbot\b", DEFAULT_DIRECTOR_SYSTEM_PROMPT, re.IGNORECASE) is None
    assert "交给发言者自行判断是否开口" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "交给发言者自行判断是否开口" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    assert "无需提前想好回复、笑点或新角度" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    assert "交给后续发言阶段自行判断是否接话" in DEFAULT_DIRECTOR_PERSONA_CARD

    # All 10 reference Cases intact.
    for marker in (
        "❌ 1.",
        "❌ 2.",
        "❌ 3.",
        "❌ 4.",
        "❌ 5.",
        "✅ 6.",
        "✅ 7.",
        "✅ 8.",
        "✅ 9.",
        "❌ 10.",
    ):
        assert marker in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT

    # prompts/speaker_system.md stays byte-identical to DEFAULT_SPEAKER_SYSTEM_PROMPT.
    repo_root = Path(__file__).resolve().parent.parent
    md_text = (repo_root / "prompts" / "speaker_system.md").read_text(encoding="utf-8")
    assert md_text.strip() == DEFAULT_SPEAKER_SYSTEM_PROMPT.strip()
    assert "主动插话时" in DEFAULT_SPEAKER_SYSTEM_PROMPT
    assert "先理解对方为什么分享这张图或这个话题" in DEFAULT_SPEAKER_SYSTEM_PROMPT

    # Vision other prompt has the 1-sentence domain-agnostic focal highlight note.
    assert (
        "若画面有明显视觉焦点（如高亮选中项、报错弹窗或显著反差），"
        "在 summary 中客观指出；没有则不必强找。" in DEFAULT_VISION_OTHER_PROMPT
    )
    for overfit_term in ("原神", "崩铁", "明日方舟", "英雄联盟", "王者荣耀", "星露谷"):
        assert overfit_term not in DEFAULT_VISION_OTHER_PROMPT

    # config.example.json is byte-identical to save_config(AppConfig()).
    example_path = repo_root / "config.example.json"
    regenerated = tmp_path / "config.example.json"
    save_config(AppConfig(), regenerated)
    assert example_path.read_bytes() == regenerated.read_bytes()
