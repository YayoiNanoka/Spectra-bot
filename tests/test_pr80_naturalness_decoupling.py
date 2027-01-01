"""Unit tests for PR #80: group-chat naturalness and Director/Speaker decoupling."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from spectra.bot import (
    _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT,
    is_allowed_rhetorical_question,
    trim_initiation_tail_bubbles,
)
from spectra.config import (
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT,
    DirectorConfig,
    SegmentedReplyConfig,
)
from spectra.director import _SCHEMA_BLOCK, ReplyBrief, parse_director_response
from spectra.sessions import (
    filter_recalled_memories_for_window,
    format_director_dynamic_reminder,
)


def test_director_schema_prompt_and_compat() -> None:
    # Schema omits direction and focus from reply_brief and retains intent + avoid.
    assert (
        '"reply_brief":{"intent":"help|humor|care|react","avoid":""}' in _SCHEMA_BLOCK
    )
    assert '"direction"' not in _SCHEMA_BLOCK
    assert '"focus"' not in _SCHEMA_BLOCK

    # Director prompt enforces identity isolation and empty-by-default avoid.
    assert "assistant" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "严禁借用或认领其他群成员" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "默认留空字符串" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "严禁代写台词或句式" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert re.search(r"\bbot\b", DEFAULT_DIRECTOR_SYSTEM_PROMPT, re.IGNORECASE) is None

    # Default Director max_tokens leaves room for reasoning tokens.
    assert DirectorConfig().max_tokens >= 2048

    # New slim reply_brief without direction parses cleanly.
    parsed_new = parse_director_response(
        {
            "message_updates": [],
            "decision": {
                "addressee": "open_to_group",
                "action": "reply",
                "target_msg_id": 42,
                "should_quote": False,
                "effort": "low",
                "reply_brief": {"intent": "react", "avoid": ""},
                "reason": "有梗",
            },
        }
    )
    assert parsed_new is not None
    assert parsed_new[1].reply_brief == ReplyBrief(
        intent="react", direction="", avoid=""
    )

    # Legacy reply_brief with direction still parses without error.
    parsed_old = parse_director_response(
        {
            "message_updates": [],
            "decision": {
                "addressee": "open_to_group",
                "action": "reply",
                "target_msg_id": 43,
                "reply_brief": {
                    "intent": "humor",
                    "direction": "旧模型偶发代写",
                    "avoid": "不要认领别人翻车",
                },
            },
        }
    )
    assert parsed_old is not None
    assert parsed_old[1].reply_brief == ReplyBrief(
        intent="humor", direction="旧模型偶发代写", avoid="不要认领别人翻车"
    )


def test_dynamic_reminder_decoupling_and_no_ghostwriting() -> None:
    # 1. Intent is NOT swallowed when direction and avoid are both empty.
    rem = format_director_dynamic_reminder(
        reply_brief=ReplyBrief(intent="humor", direction="", avoid=""),
        target_sender="Alice",
        target_seq=17,
        active_topics=[
            SimpleNamespace(id=1, title="新版本讨论", summary="绝对不能泄漏的摘要"),
            SimpleNamespace(id=2, title="午饭吃啥", summary="另一个摘要"),
        ],
        target_topic_id=1,
        reply_kind="initiation",
    )
    assert "【本轮回复交接单】" not in rem
    assert "切入方向" not in rem
    assert "候选消息：#17 Alice（可跳过；若开口，参考方向：玩梗吐槽）。" in rem
    assert "玩梗吐槽" in rem
    assert "(humor)" not in rem
    assert "注意避开" not in rem
    # PR #81: only the matched target topic title is shown, never unrelated topics.
    assert "当前聊着：新版本讨论" in rem
    assert "午饭吃啥" not in rem
    assert "绝对不能泄漏的摘要" not in rem
    assert "另一个摘要" not in rem
    # PR #109: natural rhetorical banter/teasing allowed without mechanical bans.
    assert "允许自然的吐槽或反将式反问" in rem
    assert "[NO_REPLY]" in rem

    # 2. Legacy direction & reply_aspects are NEVER injected into Speaker reminder.
    rem_legacy = format_director_dynamic_reminder(
        reply_brief={"intent": "react", "direction": "不要输出的代写指令", "avoid": ""},
        reply_aspects=("不要输出的方面A", "不要输出的方面B"),
        target_sender="Bob",
    )
    assert "这句在接 Bob 的话" in rem_legacy
    assert "随口接一句" in rem_legacy
    assert "(react)" not in rem_legacy
    assert "不要输出的代写指令" not in rem_legacy
    assert "不要输出的方面A" not in rem_legacy
    assert "场控回复方向指导" not in rem_legacy

    # 3. reply_brief=None with reply_aspects does NOT fall back; #seq renders cleanly.
    rem_none = format_director_dynamic_reminder(
        reply_brief=None,
        reply_aspects=("旧回退",),
        target_seq=9,
    )
    assert "这句在接 #9 的话。" in rem_none
    assert "旧回退" not in rem_none

    # 4. care / unsolicited help forbid trailing questions; solicited help allows 1.
    rem_care = format_director_dynamic_reminder(
        reply_brief=ReplyBrief(intent="care"),
        reply_kind="initiation",
    )
    assert "不提问、不以问句收尾" in rem_care

    rem_help_init = format_director_dynamic_reminder(
        reply_brief=ReplyBrief(intent="help"),
        reply_kind="initiation",
    )
    assert "不提问、不以问句收尾" in rem_help_init

    rem_help_sol = format_director_dynamic_reminder(
        reply_brief=ReplyBrief(intent="help"),
        reply_kind="mentioned",
    )
    assert "最多 1 个必要澄清问句" in rem_help_sol


def test_filter_recalled_memories_for_window() -> None:
    def _hit(
        *,
        start: int | None = None,
        end: int | None = None,
        gid: str | None = "g1",
    ) -> SimpleNamespace:
        return SimpleNamespace(
            item=SimpleNamespace(
                source_msg_start_id=start,
                source_msg_end_id=end,
                source_group_id=gid,
            )
        )

    mems = [
        "[fact] 远期记忆，昨天说的喜欢喝拿铁",
        "[event] 刚在窗口里发生的抽卡翻车",
        "[event] 跨边界部分仍在窗口内",
        "[fact] 别的群的同号段记忆",
        "[fact] 仅end_id在窗口内",
        "[fact] 无ID但刚在窗口里说过完全一样的话",
        "[fact] 无ID的远期长期记忆，与当前窗口无关",
        "[fact] 短词",
    ]
    hits = [
        _hit(start=10, end=15, gid="g1"),
        _hit(start=52, end=55, gid="g1"),
        _hit(start=45, end=51, gid="g1"),
        _hit(start=52, end=55, gid="g_other"),
        _hit(start=None, end=58, gid="g1"),
        _hit(start=None, end=None, gid="g1"),
        _hit(start=None, end=None, gid="g1"),
        _hit(start=None, end=None, gid="g1"),
    ]
    kept = filter_recalled_memories_for_window(
        mems,
        memory_hits=hits,
        group_id="g1",
        window_start_id=50,
        up_to_id=60,
        visible_messages=[
            "无ID但刚在窗口里说过完全一样的话，哈哈",
            "今天天气真不错",
        ],
    )
    assert kept == [
        "[fact] 远期记忆，昨天说的喜欢喝拿铁",
        "[fact] 别的群的同号段记忆",
        "[fact] 无ID的远期长期记忆，与当前窗口无关",
        "[fact] 短词",
    ]

    # format_director_dynamic_reminder filters inline when visible_messages is passed.
    rem = format_director_dynamic_reminder(
        recalled_memories=[
            "[fact] 小明刚买了新的机械键盘红轴",
            "[fact] 小红上周去了京都旅游",
        ],
        visible_messages=["小明刚买了新的机械键盘红轴！"],
    )
    assert "机械键盘红轴" not in rem
    assert "京都旅游" in rem


def test_speaker_prompt_and_rhetorical_question_boundaries() -> None:
    assert "只说有具体内容的话" not in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "2–12 字" not in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "长度服从表达" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "头皮发麻" not in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "噎得我先喝口水" not in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "换词复述" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    assert "[NO_REPLY]" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT

    for ok in (
        "这也能赢？",
        "1血还贪？ &&震惊&&",
        "一二三四五六七八九十十一十二？",
        "是不是 bug？！",
        "你是认真的？",
        "真的吗？",
        "Really?~",
    ):
        assert is_allowed_rhetorical_question(ok), f"Expected allowed: {ok}"

    for bad in (
        "",
        "这也能赢",
        "？？？",
        "一二三四五六七八九十一二三四五六七八九十一二三四五？",
        "要不要去？",
        "准备跑路？",
        "打算怎么打？",
    ):
        assert not is_allowed_rhetorical_question(bad), f"Expected rejected: {bad}"

    seg = SegmentedReplyConfig()
    # Allowed rhetorical question kept for humor, react, and None.
    for intent in ("humor", "react", None):
        out, trimmed, shadow = trim_initiation_tail_bubbles(
            "太离谱了。这也能赢？", intent=intent, seg_cfg=seg
        )
        assert out == "太离谱了。这也能赢？"
        assert trimmed == []
        assert shadow is True

    # Disallowed for care and help.
    for intent in ("care", "help"):
        out, trimmed, shadow = trim_initiation_tail_bubbles(
            "慢慢来吧。这也能赢？", intent=intent, seg_cfg=seg
        )
        assert out == "慢慢来吧。"
        assert trimmed == ["这也能赢？"]
        assert shadow is False

    # Disallowed question (>8 chars or forbidden token) stripped, statement kept.
    out, trimmed, shadow = trim_initiation_tail_bubbles(
        "这局打得挺稳。你准备明天继续打吗？", intent="react", seg_cfg=seg
    )
    assert out == "这局打得挺稳。"
    assert trimmed == ["你准备明天继续打吗？"]
    assert shadow is False

    # Short customer-service question still stripped even though <=8 chars.
    out_cs, trim_cs, _ = trim_initiation_tail_bubbles(
        "看着有点怪。卡在哪？", intent="react", seg_cfg=seg
    )
    assert out_cs == "看着有点怪。"
    assert trim_cs == ["卡在哪？"]

    # Sole first bubble is never deleted even if disallowed.
    out_one, trim_one, shadow_one = trim_initiation_tail_bubbles(
        "你准备什么时候去吃晚饭啊？", intent="react", seg_cfg=seg
    )
    assert out_one == "你准备什么时候去吃晚饭啊？"
    assert trim_one == []
    assert shadow_one is True


def test_profile_synthesis_and_no_hardcoded_names() -> None:
    assert "严禁把单个成员的个人口癖或句尾语气词泛化写成全群语言习惯" in (
        DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT
    )
    spectra_dir = Path(__file__).resolve().parent.parent / "spectra"
    pattern = re.compile(r"鲸团|雷妮|小鲸鱼|大肥鱼|DeepSeek 娘|D指导")
    hits: list[str] = []
    for py in spectra_dir.rglob("*.py"):
        text = py.read_text("utf-8")
        if pattern.search(text):
            hits.append(str(py.relative_to(spectra_dir.parent)))
    assert hits == []
