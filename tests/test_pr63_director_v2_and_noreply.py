"""Regression tests for PR #63: Director v2 3-segment context, persona card,
reply_brief handoff, single-layer <system-reminder>, and Speaker [NO_REPLY].
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from spectra.bot import SpectraBot, _is_speaker_no_reply
from spectra.config import (
    DEFAULT_DIRECTOR_PERSONA_CARD,
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    HOT_RELOAD_DIRECTOR_FIELDS,
    AppConfig,
    DirectorConfig,
    config_change_requires_restart,
)
from spectra.director import (
    _SCHEMA_BLOCK,
    DirectorClient,
    DirectorDecision,
    DirectorResult,
    ReplyBrief,
    build_director_history_messages,
    build_director_system_prompt,
    parse_director_response,
)
from spectra.llm import AgentResult, TokenUsage
from spectra.memory import (
    JargonEntry,
    format_jargon_reminder,
    format_mid_episode_user_reminder,
)
from spectra.napcat import InboundMessage, UnmuteAnchor
from spectra.sessions import format_director_dynamic_reminder


class _FakeLLM:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict[str, Any]]] = []

    async def run_tool_loop(self, msgs: list[dict[str, Any]], **_: Any) -> AgentResult:
        self.calls.append([dict(m) for m in msgs])
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return AgentResult(
            content=text,
            messages=[*msgs, {"role": "assistant", "content": text}],
            steps=1,
            usage=TokenUsage(input_other=60, input_cached=30, output=8),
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
        self._ms: Any = None
        self._ts = 1_700_000_000
        self._unmute_anchors: dict[str, UnmuteAnchor] = {}

    def consume_unmute_anchor(self, group_id: str) -> UnmuteAnchor | None:
        return self._unmute_anchors.pop(group_id, None)

    async def send_reply(
        self, text: str, *, group_id: str | None, user_id: str, **kw: Any
    ) -> int:
        self.sent.append({"text": text, "group_id": group_id, **kw})
        self._ts += 1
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


def _make_cfg(tmp: Path, **extra_session: Any) -> AppConfig:
    pdir = tmp / "prompts"
    pdir.mkdir(exist_ok=True)
    # Deliberately > 600 chars so Director never uses persona.system_prompt[:600].
    (pdir / "default.md").write_text(
        "UNIQUE_FULL_PERSONA_MARKER_" + ("长人设正文" * 200),
        encoding="utf-8",
    )
    return AppConfig.model_validate(
        {
            "db": {"path": str(tmp / "bot.db")},
            "vision": {"enabled": False},
            "llm": {"api_key": "k", "model": "m"},
            "jev": {"enabled": False, "still_fits_enabled": False},
            "gate": {
                "private_debounce_sec": 0.0,
                "group_debounce_sec": 0.0,
                "proactive_max_per_hour": 5,
            },
            "session": {
                "prompts_dir": str(pdir),
                "timezone": "Asia/Shanghai",
                **extra_session,
            },
            "memory": {"enabled": True, "profile_synthesis_enabled": False},
            "stickers": {"enabled": False},
            "trace": {"path": str(tmp / "traces.jsonl"), "capture_payloads": True},
            "sleep": {"enabled": False, "nightly_context_reset_enabled": True},
            "director": {
                "natural_batch_debounce_sec": 0.0,
                "recall_top_k": 0,
            },
        }
    )


async def _push(
    bot: SpectraBot,
    gid: str,
    uid: str,
    name: str,
    txt: str,
    ts: int,
    mid: str,
    at: bool = False,
) -> InboundMessage:
    assert bot.message_store is not None
    db_id = await bot.message_store.append_message(
        group_id=gid,
        user_id=uid,
        sender_name=name,
        role="user",
        content=txt,
        created_at=ts,
        platform_message_id=mid,
    )
    msg = InboundMessage(db_id, mid, "bot1", gid, uid, name, txt, at, False, ts)
    await bot._handle_inbound_message(msg)
    return msg


def test_director_stage1_persona_card_zero_bot_words_and_hot_reload() -> None:
    cfg = AppConfig()
    assert "persona_card" in HOT_RELOAD_DIRECTOR_FIELDS
    after = cfg.model_copy(deep=True)
    after.director.persona_card = "自定义精简内核卡"
    assert config_change_requires_restart(cfg, after) is False

    sys_prompt = build_director_system_prompt(group_profile="二次元技术闲聊群")
    assert "【角色内核卡】" in sys_prompt
    assert "【这个群的氛围与熟人】" in sys_prompt
    assert "【机器人人设精简卡】" not in sys_prompt
    assert "【本群核心黑话】" not in sys_prompt
    assert "Spectra" in sys_prompt
    assert "大肥鱼" not in sys_prompt
    assert "大肥鱼妈妈" not in sys_prompt
    assert "关怀雷达" in sys_prompt
    assert "华莱士" in sys_prompt and "ConnectTimeout" in sys_prompt
    assert "Claude" not in sys_prompt and "DeepSeek" not in sys_prompt
    assert "凌晨三点" in sys_prompt
    assert "刚吃完晚饭" in sys_prompt and "好困啊" in sys_prompt
    assert "persona_fit" not in _SCHEMA_BLOCK
    assert "knowledge_fit" not in _SCHEMA_BLOCK
    assert "completeness" not in _SCHEMA_BLOCK

    for blob in (
        DEFAULT_DIRECTOR_PERSONA_CARD,
        DEFAULT_DIRECTOR_SYSTEM_PROMPT,
        DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
        _SCHEMA_BLOCK,
        sys_prompt,
    ):
        assert "机器人" not in blob
        assert "AI助手" not in blob and "AI 助手" not in blob
        assert re.search(r"\bbot\b", blob, flags=re.IGNORECASE) is None


def test_director_stage2_history_and_slim_schema_parsing() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    turns = build_director_history_messages(
        [
            {
                "id": 1,
                "role": "assistant",
                "sender_name": "小鲸鱼",
                "content": "跳过开头",
            },
            {
                "id": 2,
                "role": "user",
                "sender_name": "小明",
                "content": "吃华莱士了",
                "created_at": 1_700_000_000,
                "topic_id": 99,
            },
            {
                "id": 3,
                "role": "user",
                "sender_name": "小红",
                "content": "勇士",
                "created_at": 1_700_000_060,
                "topic_id": 99,
            },
            {
                "id": 4,
                "role": "assistant",
                "sender_name": "小鲸鱼",
                "content": "速效救心丸备好没~",
                "created_at": 1_700_000_120,
            },
        ],
        tz=tz,
    )
    assert len(turns) == 2
    assert turns[0]["role"] == "user"
    assert "#2 小明: 吃华莱士了" in turns[0]["content"]
    assert "#3 小红: 勇士" in turns[0]["content"]
    assert "[#99]" not in turns[0]["content"]
    assert turns[1] == {"role": "assistant", "content": "速效救心丸备好没~"}

    # Slim ignore (3 fields only)
    ign = parse_director_response(
        {
            "message_updates": [{"msg_id": 10, "topic_op": "none"}],
            "decision": {
                "addressee": "pair_private",
                "action": "ignore",
                "reason": "双人互捧收尾",
            },
        }
    )
    assert ign is not None
    _, dec_ign = ign
    assert dec_ign.action == "ignore"
    assert dec_ign.addressee == "pair_private"
    assert dec_ign.reply_brief is None and dec_ign.target_msg_id is None

    # Reply with reply_brief & effort=low -> default
    rep = parse_director_response(
        {
            "message_updates": [{"msg_id": 11, "topic_op": "assign", "topic_id": 3}],
            "decision": {
                "addressee": "to_self",
                "action": "reply",
                "target_msg_id": 11,
                "should_quote": False,
                "effort": "low",
                "reply_brief": {
                    "intent": "humor",
                    "direction": "顺着 DeepSeek 梗反杀一句",
                    "avoid": "别说教",
                },
                "reason": "命中招牌梗",
            },
        }
    )
    assert rep is not None
    _, dec_rep = rep
    assert dec_rep.action == "reply" and dec_rep.effort == "default"
    assert dec_rep.addressee == "to_self"
    assert dec_rep.reply_brief == ReplyBrief(
        intent="humor", direction="顺着 DeepSeek 梗反杀一句", avoid="别说教"
    )

    # Legacy compat: to_bot -> to_self, to_other -> pair_private, reply_aspects
    leg = parse_director_response(
        {
            "message_updates": [
                {"msg_id": 20, "topic_op": "none", "addressee": "to_other"},
                {"msg_id": 21, "topic_op": "none", "addressee": "to_bot"},
            ],
            "decision": {
                "action": "reply",
                "target_msg_id": 21,
                "reply_aspects": ["排查代理", "检查防火墙"],
                "effort": "high",
            },
        }
    )
    assert leg is not None
    ups_leg, dec_leg = leg
    assert ups_leg[0].addressee == "pair_private"
    assert ups_leg[1].addressee == "to_self"
    assert dec_leg.addressee == "to_self" and dec_leg.effort == "high"
    assert dec_leg.reply_brief == ReplyBrief(
        intent="react", direction="排查代理；检查防火墙", avoid=""
    )


@pytest.mark.asyncio
async def test_director_client_sends_session_header_and_3_segments() -> None:
    captured_headers: list[dict[str, str]] = []
    captured_bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(req.headers))
        captured_bodies.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "deepseek-chat",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "message_updates": [],
                                    "decision": {
                                        "addressee": "open_to_group",
                                        "action": "ignore",
                                        "reason": "流水账",
                                    },
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
            },
        )

    cfg = DirectorConfig(
        base_url="https://opencode.ai/zen/go/v1",
        api_key="sk-test",
        model="deepseek-chat",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        async with DirectorClient(cfg, http_client=hc) as client:
            await client.evaluate(
                history_messages=[
                    {"id": 1, "role": "user", "sender_name": "小明", "content": "hi"},
                    {
                        "id": 2,
                        "role": "assistant",
                        "sender_name": "小鲸鱼",
                        "content": "嗯哼",
                    },
                ],
                unassigned_msg_ids=[1],
                matched_jargon=[{"term": "坐牢", "meaning": "卡关"}],
                pending_messages=[{"id": 3, "content": "刚吃完晚饭"}],
                session_key="group:12345",
            )
            await client.evaluate(pending_messages=[{"id": 4, "content": "好困"}])

    assert captured_headers[0].get("x-opencode-session") == "group:12345"
    assert captured_headers[1].get("x-opencode-session") == "spectra:director"
    msgs0 = captured_bodies[0]["messages"]
    assert [m["role"] for m in msgs0] == ["system", "user", "assistant", "user"]
    stage3 = json.loads(msgs0[-1]["content"])
    assert stage3["unassigned_msg_ids"] == [1]
    assert stage3["matched_jargon"] == [{"term": "坐牢", "meaning": "卡关"}]
    assert "recent_messages" not in stage3


def test_single_layer_system_reminder_and_reply_brief_formatting() -> None:
    jargon_txt = format_jargon_reminder(
        [JargonEntry(1, "g1", "坐牢", "卡关", 0.9, 1, 100)],
        wrap_tag=False,
    )
    newcomer_txt = format_mid_episode_user_reminder(
        [("小明", "爱喝拿铁")], wrap_tag=False
    )
    assert "<system_reminder>" not in jargon_txt
    assert "<system_reminder>" not in newcomer_txt

    # Even if a caller passes an already-wrapped block, outer tag is stripped cleanly.
    wrapped_unmute = "<system_reminder>\n【群状态提示】刚刚解禁\n</system_reminder>"
    reminder = format_director_dynamic_reminder(
        timestamp=1_700_000_000,
        tz=ZoneInfo("Asia/Shanghai"),
        newcomer_profiles_text=newcomer_txt,
        jargon_text=jargon_txt,
        unmute_text=wrapped_unmute,
        reply_brief=ReplyBrief(
            intent="care",
            direction="温柔接住，问问他现在吃药没有",
            avoid="不要调侃也别说教",
        ),
    )
    assert reminder.startswith("<system-reminder>\n")
    assert reminder.endswith("\n</system-reminder>")
    assert reminder.count("<system-reminder>") == 1
    assert reminder.count("</system-reminder>") == 1
    assert "<system_reminder>" not in reminder
    assert "</system_reminder>" not in reminder
    assert "【本轮回复交接单】" not in reminder
    assert "温柔接住" in reminder
    assert "(care)" not in reminder
    assert "温柔接住，问问他现在吃药没有" not in reminder
    assert "不要调侃也别说教" in reminder


def test_is_speaker_no_reply_strict_matching() -> None:
    for hit in (
        "[NO_REPLY]",
        "NO_REPLY",
        "  [NO_REPLY]  ",
        "`[NO_REPLY]`",
        "**[NO_REPLY]**",
        "[NO_REPLY]。",
    ):
        assert _is_speaker_no_reply(hit) is True
    for miss in (
        "",
        "   ",
        "我觉得这里不应该输出 [NO_REPLY] 呀",
        "NO_REPLY 是什么意思？",
        "好的收到啦",
    ):
        assert _is_speaker_no_reply(miss) is False


@pytest.mark.asyncio
async def test_bot_director_v2_60_to_20_anchor_stage3_and_noreply_e2e(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path)
    llm = _FakeLLM(["[NO_REPLY]", "关于 NO_REPLY 这件事我正常回复你~"])
    ad = _FakeAdapter()

    def _decide(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        if last["content"].startswith("触发弃权"):
            return DirectorResult(
                [],
                DirectorDecision(
                    action="reply",
                    target_msg_id=last["id"],
                    should_quote=False,
                    addressee="open_to_group",
                    reply_brief=ReplyBrief(
                        intent="engage",
                        direction="顺着细节聊一句",
                        avoid="不要空泛附和",
                    ),
                    reason="测试交接单与弃权",
                ),
                model="fake-dir",
            )
        if last["content"].startswith("正常提到"):
            return DirectorResult(
                [],
                DirectorDecision(
                    action="reply",
                    target_msg_id=last["id"],
                    should_quote=False,
                    addressee="to_self",
                    reply_brief=ReplyBrief(intent="help", direction="解释一下"),
                    reason="明确提问",
                ),
                model="fake-dir",
            )
        return DirectorResult([], DirectorDecision(action="ignore"), model="fake-dir")

    d = _FakeDir(_decide)
    async with SpectraBot(cfg, llm_client=llm, director_client=d, adapter=ad) as bot:
        ad._ms = bot.message_store
        assert bot.memory_store and bot.topic_store and bot.message_store and bot.gate
        await bot.memory_store.upsert_jargon(
            "g63", "鸽王", "爱放鸽子", confidence=0.9, now=100
        )
        await bot.memory_store.upsert_jargon(
            "g63", "无关词", "不该命中", confidence=0.9, now=100
        )

        # Seed a topic with a bot reply to verify self_participated & delta.
        m_a, _ = await bot.message_store.append_message_with_seq(
            group_id="g63",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="聊话题A",
            created_at=1_700_000_001,
        )
        m_b, s_b = await bot.message_store.append_message_with_seq(
            group_id="g63",
            user_id="bot1",
            sender_name="小鲸鱼",
            role="assistant",
            content="我插过一句",
            created_at=1_700_000_002,
        )
        assert s_b is not None
        await bot.topic_store.promote_topic(
            "group:g63",
            [m_a, m_b],
            title="话题A",
            summary="测试话题",
            current_seq=s_b,
            min_messages=2,
            now=1_700_000_002,
        )

        # Turn 1: Speaker returns [NO_REPLY] -> silent abort, no send/DB/quota.
        await _push(bot, "g63", "u1", "小明", "触发弃权 别当鸽王", 1_700_000_010, "m1")
        await bot.wait_director_idle("g63")
        assert len(ad.sent) == 0
        assert bot.gate.get_group_rhythm("g63")["proactive_used_this_hour"] == 0

        # Verify Director call payload: persona_card, dynamic matched_jargon,
        # active_topics self_participated & msgs_since_self_reply, session_key.
        call1 = d.calls[-1]
        assert "UNIQUE_FULL_PERSONA_MARKER" not in call1["persona_card"]
        assert "Spectra" in call1["persona_card"]
        assert "大肥鱼" not in call1["persona_card"]
        assert "大肥鱼妈妈" not in call1["persona_card"]
        assert call1["session_key"] == "spectra:director:group:g63"
        assert call1["matched_jargon"] == [{"term": "鸽王", "meaning": "爱放鸽子"}]
        t_info = call1["active_topics"][0]
        assert t_info["self_participated"] is True
        assert t_info["msgs_since_self_reply"] == 1

        # Verify Speaker input: single <system-reminder>, reply_brief, [NO_REPLY] rule.
        spk_msgs = llm.calls[0]
        assert "[NO_REPLY]" in spk_msgs[0]["content"]
        assert spk_msgs[-1]["content"].count("<system-reminder>") == 1
        assert "<system_reminder>" not in spk_msgs[-1]["content"]
        assert "【本轮回复交接单】" not in spk_msgs[-1]["content"]
        assert "顺着细节聊一句" not in spk_msgs[-1]["content"]
        assert "这句在接 #3 小明" in spk_msgs[-1]["content"]

        # Verify trace recorded speaker_no_reply and DB has no assistant reply for m1.
        traces = [
            json.loads(ln)
            for ln in (tmp_path / "traces.jsonl").read_text("utf-8").splitlines()
            if ln.strip()
        ]
        assert traces[-1]["skip_reason"] == "speaker_no_reply"
        assert traces[-1]["reply_sent"] is False
        all_rows = await bot.message_store.get_group_messages("g63", limit=50)
        assert not any(r.content == "[NO_REPLY]" for r in all_rows)

        # Turn 2: Normal sentence containing "NO_REPLY" is NOT blocked.
        # Use a different user (u2) since u1 is in PR #148 per-user drop backoff.
        await _push(bot, "g63", "u2", "小红", "正常提到 NO_REPLY", 1_700_000_020, "m2")
        await bot.wait_director_idle("g63")
        assert len(ad.sent) == 1
        assert "正常回复你" in ad.sent[0]["text"]

        # Verify 60 -> 20 fixed-anchor rollover and nightly reset clearing anchor.
        for idx in range(62):
            await bot.message_store.append_message(
                group_id="g63",
                user_id="u2",
                sender_name="小红",
                role="user",
                content=f"滚动消息{idx}",
                created_at=1_700_000_100 + idx,
            )
        anchor_before = bot._director_window_start_id.get("g63")
        assert anchor_before is not None
        await _push(bot, "g63", "u2", "小红", "触发滚动", 1_700_000_200, "m_roll")
        await bot.wait_director_idle("g63")
        assert len(d.calls[-1]["history_messages"]) == 20
        assert bot._director_window_start_id["g63"] > anchor_before

        # Nightly reset clears the Director anchor.
        await bot.run_nightly_context_reset_once(now_ts=1_700_010_000, force=True)
        assert "g63" not in bot._director_window_start_id


def test_webui_js_pr63_trace_contract_and_csp_safety() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    js = (repo_root / "spectra" / "static" / "webui.js").read_text(encoding="utf-8")
    for token in (
        "reply_brief",
        "DIRECTOR_INTENT_LABELS",
        "to_self",
        "pair_private",
        "speaker_no_reply",
        "发言阶段主动弃权 [NO_REPLY]",
    ):
        assert token in js
    assert "innerHTML" not in js
    assert "outerHTML" not in js
    assert "res.json(" not in js


@pytest.mark.asyncio
async def test_p1_strict_alternation_prefix_cache_sticker_noreply_and_before_id(
    tmp_path: Path,
) -> None:
    # P1-1: history ending with `user` merges Stage-3 JSON into last user turn.
    bodies: list[dict[str, Any]] = []

    def _h(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "message_updates": [],
                                    "decision": {
                                        "action": "ignore",
                                        "addressee": "open_to_group",
                                        "reason": "ok",
                                    },
                                }
                            )
                        }
                    }
                ],
            },
        )

    cfg_d = DirectorConfig(
        base_url="https://api.example.invalid/v1", api_key="k", model="m"
    )
    h1 = [
        {"id": 1, "role": "user", "sender_name": "小明", "content": "第一句"},
        {"id": 2, "role": "assistant", "sender_name": "小鲸鱼", "content": "回应"},
        {"id": 3, "role": "user", "sender_name": "小红", "content": "第二句"},
    ]
    h2 = [*h1, {"id": 4, "role": "user", "sender_name": "小明", "content": "第三句"}]
    async with httpx.AsyncClient(transport=httpx.MockTransport(_h)) as hc:
        async with DirectorClient(cfg_d, http_client=hc) as dc:
            await dc.evaluate(
                history_messages=h1, pending_messages=[{"id": 4, "content": "第三句"}]
            )
            await dc.evaluate(
                history_messages=h2, pending_messages=[{"id": 5, "content": "第四句"}]
            )
    m1, m2 = bodies[0]["messages"], bodies[1]["messages"]
    assert [m["role"] for m in m1] == ["system", "user", "assistant", "user"]
    assert [m["role"] for m in m2] == ["system", "user", "assistant", "user"]
    assert m1[:-1] == m2[:-1]
    assert "【当前场控台状态 JSON】" in m1[-1]["content"]
    assert m2[-1]["content"].startswith(
        m1[-1]["content"].split("\n\n【当前场控台状态 JSON】")[0]
    )

    # P1-2 & P1-3: group [NO_REPLY]+sticker blocked, private [NO_REPLY] NOT blocked,
    # and cold-start history/unassigned strictly respect id < batch_min_id.
    cfg = _make_cfg(tmp_path)
    cfg.stickers.enabled = True
    llm = _FakeLLM(["[NO_REPLY] &&摆烂&&", "[NO_REPLY]"])
    ad = _FakeAdapter()
    d = _FakeDir(
        lambda kw: DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=kw["pending_messages"][-1]["id"],
                should_quote=False,
            ),
            model="fake-dir",
        )
    )
    async with SpectraBot(cfg, llm_client=llm, director_client=d, adapter=ad) as bot:
        ad._ms = bot.message_store
        assert bot.message_store is not None
        for i in range(25):
            await bot.message_store.append_message(
                group_id="g_back",
                user_id="u1",
                sender_name="小明",
                role="user",
                content=f"旧消息{i}",
                created_at=1_700_000_000 + i,
            )
        target_id = await bot.message_store.append_message(
            group_id="g_back",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="目标批消息测试内容",
            created_at=1_700_000_100,
            platform_message_id="mt",
        )
        for i in range(10):
            await bot.message_store.append_message(
                group_id="g_back",
                user_id="u2",
                sender_name="小红",
                role="user",
                content=f"未来积压{i}",
                created_at=1_700_000_200 + i,
            )
        batch_msg = InboundMessage(
            target_id,
            "mt",
            "bot1",
            "g_back",
            "u1",
            "小明",
            "目标批消息测试内容",
            False,
            False,
            1_700_000_100,
        )
        await bot._handle_inbound_message(batch_msg)
        await bot.wait_director_idle("g_back")

        # P1-3: exact 20 prior msgs, zero future IDs in history or unassigned_msg_ids.
        call = d.calls[-1]
        assert len(call["history_messages"]) == 20
        assert all(m["id"] < target_id for m in call["history_messages"])
        assert all(i < target_id for i in call["unassigned_msg_ids"])
        # P1-2: "[NO_REPLY] &&摆烂&&" silently aborted (no send, no sticker).
        assert len(ad.sent) == 0

        # P1-2: private chat returning "[NO_REPLY]" is NOT swallowed.
        pid = await bot.message_store.append_message(
            group_id=None,
            user_id="u9",
            sender_name="私聊友",
            role="user",
            content="测试私聊",
            created_at=1_700_000_300,
            platform_message_id="mp",
        )
        await bot._handle_inbound_message(
            InboundMessage(
                pid,
                "mp",
                "bot1",
                None,
                "u9",
                "私聊友",
                "测试私聊",
                True,
                False,
                1_700_000_300,
            )
        )
        await asyncio.sleep(0.05)
        assert len(ad.sent) == 1 and ad.sent[0]["text"] == "[NO_REPLY]"
