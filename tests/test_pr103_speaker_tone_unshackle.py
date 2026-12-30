"""Tests for PR #103: unshackle Speaker tone/verbal-habits and add logic baselines."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from spectra.bot import _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
from spectra.director import ReplyBrief
from spectra.sessions import format_director_dynamic_reminder


def test_speaker_prompt_unshackled_and_has_logic_baselines() -> None:
    prompt = _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT

    # Old length cap, neutral straight-guy examples, and verbal-habit ban removed.
    for removed in (
        "≤12字",
        "2–12 字",
        "酸完了",
        "超模了吧",
        "听着就好困",
        "专属句尾口癖",
        "「喵」「捏」「的说」",
    ):
        assert removed not in prompt, f"Unexpected legacy phrase in prompt: {removed}"

    # Identity isolation and natural length guidance preserved/added.
    assert "只能依据真实的 `assistant` 发言" in prompt
    assert "绝不认领其身份、外号或经历" in prompt
    assert "像在聊天里随手发消息一样，通常一句话就够" in prompt
    assert "长度服从表达，绝不为凑短把语气、人设和笑点砍没了" in prompt
    assert "[NO_REPLY]" in prompt
    assert "&&动作描述&&" in prompt

    # 4 content & logic anti-stupidity baselines present.
    assert "只接原话或图片之外的新一层意思" in prompt
    assert "严禁把图描述、卡牌说明或对方原话换词复述" in prompt
    assert "万能空评价敷衍" in prompt
    assert "涉及数字、人物和因果关系时先核对清楚再开口，不看反、不胡说" in prompt
    assert "不熟悉的游戏或领域不装懂、不凭截图念面板说明书" in prompt
    assert "别人已经分析过的内容不再重复讲解" in prompt
    assert "回复前先在心里核对数字、时间与主客体归属（不要输出思考）" in prompt
    assert "五、常见 AI 味反例对照" in prompt

    # Capability & tone boundaries preserved.
    assert "只在群里文字聊天" in prompt
    assert "看不到视频画面与未抓取链接正文" in prompt
    assert "搜索/查证工具" in prompt
    assert "对群友认真分享的穿搭、照片或作品保持温和" in prompt


def test_system_reminder_unshackled_tone_anchor_and_external_bot_isolation() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    ts = int(datetime(2026, 12, 24, 15, 0, tzinfo=tz).timestamp())

    # Rhetorical-allowed branch (humor / react)
    rem_humor = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        target_sender="阿哲",
        target_timestamp=ts,
        reply_brief=ReplyBrief(intent="humor"),
        reply_kind="initiation",
        active_other_bots=["外部AI小甲"],
        sticker_nudge=True,
    )
    assert "≤12字" not in rem_humor
    assert "模仿其口癖" not in rem_humor
    # PR #108: external bot identity moved to inline [bot] badges; reminder stays clean.
    assert "外部机器人（仅背景参考" not in rem_humor
    assert (
        "若决定开口：保持你当前人设的自然口吻，通常 1 条气泡为主，"
        "轻斗嘴或连击时最多 3 条，长度服从表达；"
        "说完就停，不向对方索取回答或查户口，允许自然的吐槽或反将式反问。" in rem_humor
    )
    assert "你只是旁观群友，默认不插话。" in rem_humor
    assert "任一点拿不准，就只输出 [NO_REPLY]。不要输出判断过程。" in rem_humor
    assert "若决定开口且适合配图：可在文字末尾另起一行加 &&通用画面动作&&" in rem_humor

    # Else branch (e.g. care or initiation + help)
    rem_care = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        target_sender="小周",
        target_timestamp=ts,
        reply_brief=ReplyBrief(intent="care"),
        reply_kind="mentioned",
    )
    assert "≤12字" not in rem_care
    assert (
        "保持你当前人设的自然口吻，通常 1 条气泡为主，轻斗嘴或连击时最多 3 条，"
        "长度服从表达；"
        "说完就停，不提问、不以问句收尾。" in rem_care
    )
    assert "[NO_REPLY]" not in rem_care

    # Question-allowed branch (solicited + help) unchanged
    rem_help = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        target_sender="小周",
        target_timestamp=ts,
        reply_brief=ReplyBrief(intent="help"),
        reply_kind="mentioned",
    )
    assert "对方在直接向你求助，可按需展开说明，口语自然不列清单" in rem_help
    assert "≤12字" not in rem_help
