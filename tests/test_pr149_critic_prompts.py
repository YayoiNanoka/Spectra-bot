"""PR #149 unit tests: Critic Gate blind-spot patches, Speaker initiation neutral
target wording, and Director pure-screenshot ignore guidance.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from spectra.bot import SpectraBot
from spectra.config import (
    DEFAULT_CRITIC_GATE_PROMPT,
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    AppConfig,
    save_config,
)
from spectra.director import ReplyBrief, build_director_system_prompt
from spectra.gate import GateDecision, InboundMessage
from spectra.llm import LLMResponse
from spectra.sessions import format_director_dynamic_reminder


class _CaptureCriticClient:
    """Stub LLM client that records the exact messages passed to Critic Gate."""

    def __init__(self, verdict: str = "PASS", reason: str = "自然") -> None:
        self.config = SimpleNamespace(model="critic-test-model")
        self.calls: list[list[dict[str, Any]]] = []
        self._verdict = verdict
        self._reason = reason

    async def complete(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> LLMResponse:
        del kwargs
        self.calls.append(messages)
        return LLMResponse(
            content=f'{{"verdict": "{self._verdict}", "reason": "{self._reason}"}}',
            model="critic-test-model",
        )


def _make_decision(
    *,
    group_id: str = "200149",
    content: str = "新年快乐！",
    sender_name: str = "阿哲",
    ts: int = 1767196800,
) -> tuple[GateDecision, InboundMessage]:
    msg = InboundMessage(
        db_id=1,
        message_id="plat_1",
        self_id="99999",
        group_id=group_id,
        user_id="10001",
        sender_name=sender_name,
        content=content,
        is_mentioned_bot=False,
        starts_with_at_other=False,
        timestamp=ts,
    )
    decision = GateDecision(
        should_reply=True,
        effort="default",
        reason="director_reply",
        session_key=f"group:{group_id}",
        group_id=group_id,
        user_id="10001",
        self_id="99999",
        messages=(msg,),
        batch_mentioned=False,
        reply_to_msg_id="",
        shadow=False,
    )
    return decision, msg


@pytest.mark.asyncio
async def test_critic_gate_injects_virtual_clock_time_and_omits_empty_background() -> (
    None
):
    """Critic Gate prepends 【当前时间】 using session.timezone & wall_clock_fn,
    and omits 【已知背景参考】 when both memories and KB terms are empty.
    """
    tz = ZoneInfo("Asia/Shanghai")
    virtual_ts = int(datetime(2027, 1, 1, 0, 5, tzinfo=tz).timestamp())
    cfg = AppConfig()
    cfg.session.timezone = "Asia/Shanghai"
    bot = SpectraBot(cfg, wall_clock_fn=lambda: float(virtual_ts))
    decision, msg = _make_decision(ts=virtual_ts)
    client = _CaptureCriticClient()

    res = await bot._run_pre_send_critic_gate(
        decision=decision,
        group_id="200149",
        up_to_id=1,
        session_dry_run=False,
        target_msg=msg,
        draft_for_check="新年快乐呀！",
        llm_client=client,
    )
    assert res["verdict"] == "PASS"
    assert len(client.calls) == 1
    user_content = str(client.calls[0][1]["content"])
    first_line = user_content.splitlines()[0]
    assert first_line == "【当前时间】2027-01-01 周五 00:05"
    assert "【已知背景参考】" not in user_content
    assert "纯表情包情绪意图" not in user_content


@pytest.mark.asyncio
async def test_critic_gate_injects_bounded_memories_and_kb_terms_without_thought() -> (
    None
):
    """Critic Gate caps recalled_memories to <=3 items (each <=60 chars) and
    kb_terms to <=5 unique canonical names, comma-separated.
    """
    tz = ZoneInfo("Asia/Shanghai")
    virtual_ts = int(datetime(2026, 12, 31, 21, 30, tzinfo=tz).timestamp())
    cfg = AppConfig()
    bot = SpectraBot(cfg, wall_clock_fn=lambda: float(virtual_ts))
    decision, msg = _make_decision(
        content="今晚继续开荒塔2", sender_name="小明", ts=virtual_ts
    )
    client = _CaptureCriticClient()

    long_mem = (
        "小明上周提到他通宵打完高难副本后手抽筋到拿不稳鼠标，"
        "当时在群里郑重发誓这周绝对不再熬夜打本，结果今天凌晨两点又在群里喊大家继续开荒了"
    )
    assert len(long_mem) > 60
    memories = [
        long_mem,
        "  阿哲\n最近在玩杀戮尖塔2  ",
        "小蓝喜欢喝冰美式",
        "第四条应该被截断不出现",
    ]
    kb_terms = [
        "塔2",
        "杀戮尖塔2",
        "塔2",  # duplicate
        "高难",
        "开荒",
        "黑话5",
        "第六个应被截断",
    ]

    await bot._run_pre_send_critic_gate(
        decision=decision,
        group_id="200149",
        up_to_id=1,
        session_dry_run=False,
        target_msg=msg,
        draft_for_check="不是刚发誓这周不熬夜打本的嘛",
        recalled_memories=memories,
        kb_terms=kb_terms,
        llm_client=client,
    )

    user_content = str(client.calls[0][1]["content"])
    assert "【已知背景参考】" in user_content
    assert "第四条应该被截断不出现" not in user_content
    assert "第六个应被截断" not in user_content
    assert "<thought>" not in user_content

    bg_section = user_content.split("【已知背景参考】\n", 1)[1]
    bg_block = bg_section.split("\n\n【目标消息】", 1)[0]
    mem_lines = [line for line in bg_block.splitlines() if line.startswith("- ")]
    assert len(mem_lines) == 3
    for line in mem_lines:
        body = line[2:]
        assert len(body) <= 60
    assert mem_lines[0].endswith("…")
    assert mem_lines[1] == "- 阿哲 最近在玩杀戮尖塔2"
    assert mem_lines[2] == "- 小蓝喜欢喝冰美式"
    assert "命中词条：塔2, 杀戮尖塔2, 高难, 开荒, 黑话5" in bg_block


@pytest.mark.asyncio
async def test_critic_gate_pure_sticker_draft_explanation() -> None:
    """Pure sticker intent drafts include the concise sticker-intent note."""
    tz = ZoneInfo("Asia/Shanghai")
    virtual_ts = int(datetime(2026, 12, 31, 18, 0, tzinfo=tz).timestamp())
    cfg = AppConfig()
    bot = SpectraBot(cfg, wall_clock_fn=lambda: float(virtual_ts))
    decision, msg = _make_decision(content="太离谱了哈哈哈", ts=virtual_ts)
    client = _CaptureCriticClient()

    await bot._run_pre_send_critic_gate(
        decision=decision,
        group_id="200149",
        up_to_id=1,
        session_dry_run=False,
        target_msg=msg,
        draft_for_check="[表情意图:笑喷打滚]",
        is_pure_sticker_draft=True,
        llm_client=client,
    )

    user_content = str(client.calls[0][1]["content"])
    assert "【准备发出的草稿】\n[表情意图:笑喷打滚]" in user_content
    assert "纯表情包情绪意图，并非字面台词" in user_content
    assert "只需判断此时发这类表情回应是否自然贴合语境" in user_content


def test_default_critic_gate_prompt_redline_and_exemption() -> None:
    """DEFAULT_CRITIC_GATE_PROMPT includes physical capability honesty redline
    and general holiday/celebration exemption without overfitting specific holidays.
    """
    assert (
        "或声称/答应做了自己做不到的事（如看过视频、打开未抓取的链接、连麦语音、线下到场）。"
        in DEFAULT_CRITIC_GATE_PROMPT
    )
    exemption = (
        "例外：群里正集体互道节日祝福、生日或明确喜事祝贺时，"
        "只要切合当前时间语境、简短自然且「我」近期未说过，不算无增量，可判 PASS。"
    )
    assert exemption in DEFAULT_CRITIC_GATE_PROMPT
    assert DEFAULT_CRITIC_GATE_PROMPT.index(exemption) < (
        DEFAULT_CRITIC_GATE_PROMPT.index("只输出严格 JSON")
    )
    # Zero overfitting to specific holiday names
    for forbidden in ("元旦", "春节", "圣诞", "中秋"):
        assert forbidden not in DEFAULT_CRITIC_GATE_PROMPT


def test_speaker_initiation_neutral_candidate_and_solicited_unchanged() -> None:
    """Speaker initiation uses neutral 「候选消息」 phrasing while preserving
    3-question [NO_REPLY] reflection and leaving mentioned/continuation untouched.
    """
    tz = ZoneInfo("Asia/Shanghai")
    ts = int(datetime(2027, 1, 1, 12, 30, tzinfo=tz).timestamp())

    rem_init = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        target_sender="小乙",
        target_seq=15,
        target_timestamp=ts,
        reply_brief=ReplyBrief(intent="react", avoid=""),
        reply_kind="initiation",
    )
    assert (
        "候选消息：#15 小乙 (12:30)（可跳过；若开口，参考方向：随口接一句）。"
        in rem_init
    )
    assert "这句在接" not in rem_init
    assert "你只是旁观群友，默认不插话。" in rem_init
    assert "任一点拿不准，就只输出 [NO_REPLY]。不要输出判断过程。" in rem_init
    assert "若决定开口：保持你当前人设的自然口吻" in rem_init

    # Initiation without intent still uses neutral phrasing
    rem_init_no_intent = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        target_sender="小乙",
        target_seq=15,
        target_timestamp=ts,
        reply_brief=None,
        reply_kind="initiation",
    )
    assert "候选消息：#15 小乙 (12:30)（可跳过）。" in rem_init_no_intent
    assert "这句在接" not in rem_init_no_intent

    # Solicited kinds (mentioned / continuation) and reply_kind=None stay unchanged
    for kind in ("mentioned", "continuation", None):
        rem_other = format_director_dynamic_reminder(
            timestamp=ts,
            tz=tz,
            target_sender="小乙",
            target_seq=15,
            target_timestamp=ts,
            reply_brief=ReplyBrief(intent="humor", avoid=""),
            reply_kind=kind,
        )
        assert "这句在接 #15 小乙 (12:30) 的话，玩梗吐槽。" in rem_other
        assert "候选消息：" not in rem_other


def test_director_pure_screenshot_guidance_length_and_cases(tmp_path: Path) -> None:
    """Director prompt includes pure-screenshot ignore rule, stays <= 4,800 chars,
    retains all 10 positive/negative cases, and matches config.example.json.
    """
    rule = (
        "纯界面、数据或资讯截图且发图人无附言、无提问、无明显槽点或反差时，"
        "默认旁观判 ignore（不碰梗图）。"
    )
    assert rule in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT

    full_director = build_director_system_prompt()
    assert len(full_director) <= 4800
    assert rule in full_director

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

    repo_root = Path(__file__).resolve().parent.parent
    generated = tmp_path / "config.example.json"
    save_config(AppConfig(), generated)
    assert (repo_root / "config.example.json").read_text(
        encoding="utf-8"
    ) == generated.read_text(encoding="utf-8")
