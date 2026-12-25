"""Tests for PR #109: paired Director persona card, #group_seq + focus handoff,
Pre-Send Critic Gate, and Speaker prompt/tail de-confliction.
"""

from __future__ import annotations

import asyncio
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from spectra.bot import (
    SpectraBot,
    _parse_critic_gate_verdict,
    is_allowed_rhetorical_question,
    trim_initiation_tail_bubbles,
)
from spectra.config import (
    DEFAULT_CRITIC_GATE_PROMPT,
    DEFAULT_DIRECTOR_PERSONA_CARD,
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    AppConfig,
    DirectorConfig,
    SegmentedReplyConfig,
    SessionConfig,
    config_change_requires_restart,
    save_config,
)
from spectra.db import Database
from spectra.director import (
    _SCHEMA_BLOCK,
    DirectorDecision,
    DirectorResult,
    ReplyBrief,
    parse_director_response,
)
from spectra.gate import GateDecision
from spectra.llm import LLMResponse, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage
from spectra.personas import _MIGRATIONS as _PERSONA_MIGRATIONS
from spectra.personas import PersonaStore
from spectra.prompts import DEFAULT_SPEAKER_SYSTEM_PROMPT, PromptLoader
from spectra.sessions import (
    SessionRecord,
    SessionStore,
    format_director_dynamic_reminder,
)
from spectra.trace import TRACE_REASON_LABELS, classify_trace_reason
from spectra.usage import resolve_usage_agent
from spectra.webui import create_webui_app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._ms: MessageStore | None = None
        self.wall_ts = 1_766_560_805

    def is_dry_run(
        self, group_id: str | None = None, user_id: str | None = None
    ) -> bool:
        del group_id, user_id
        return False

    def is_group_muted(self, group_id: str) -> bool:
        del group_id
        return False

    def consume_unmute_anchor(self, group_id: str) -> Any:
        del group_id
        return None

    async def send_reply(self, text: str, **kw: Any) -> int | None:
        self.sent.append({"text": text, **kw})
        if self._ms is not None:
            return await self._ms.append_message(
                group_id=kw.get("group_id"),
                user_id=kw.get("self_id") or kw.get("user_id") or "99999",
                sender_name="星芽",
                role="assistant",
                content=text,
                created_at=self.wall_ts,
            )
        return None

    async def start(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None


class _FakeDirectorClient:
    def __init__(self, decision_fn: Any) -> None:
        self.is_configured = True
        self._decision_fn = decision_fn
        self.calls: list[dict[str, Any]] = []

    async def evaluate(self, **kwargs: Any) -> DirectorResult:
        self.calls.append(kwargs)
        dec = self._decision_fn(kwargs)
        return DirectorResult(
            message_updates=[],
            decision=dec,
            model="fake-director",
            latency_ms=5.0,
        )

    async def close(self) -> None:
        return None


class _FakeLLMClient:
    def __init__(
        self,
        *,
        reply_text: str = "这波确实离谱",
        critic_behavior: Any = '{"verdict": "PASS", "reason": "自然有增量"}',
    ) -> None:
        self.reply_text = reply_text
        self.critic_behavior = critic_behavior
        self.tool_loop_calls: list[list[dict[str, Any]]] = []
        self.complete_calls: list[dict[str, Any]] = []

    async def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> SimpleNamespace:
        self.tool_loop_calls.append(messages)
        return SimpleNamespace(
            content=self.reply_text,
            model="fake-speaker",
            steps=1,
            tool_calls=[],
            usage=TokenUsage(
                input_other=50,
                input_cached=20,
                output=12,
                reasoning=0,
            ),
            messages=list(messages)
            + [{"role": "assistant", "content": self.reply_text}],
        )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        self.complete_calls.append({"messages": messages, "kwargs": kwargs})
        behavior = self.critic_behavior
        if callable(behavior):
            res = behavior(messages, kwargs)
            if asyncio.iscoroutine(res):
                res = await res
            content = str(res)
        elif isinstance(behavior, Exception):
            raise behavior
        else:
            content = str(behavior)
        return LLMResponse(
            content=content,
            model="fake-critic",
            usage=TokenUsage(input_other=30, input_cached=0, output=15),
        )

    async def close(self) -> None:
        return None


def _make_inbound(
    db_id: int,
    *,
    group_id: str | None = "100101",
    user_id: str = "20001",
    sender_name: str = "小甲",
    content: str = "今天这局逆风翻盘太绝了",
    mentioned: bool = False,
    ts: int = 1_766_560_800,
    group_seq: int | None = None,
) -> InboundMessage:
    del group_seq
    return InboundMessage(
        db_id=db_id,
        message_id=f"plat_{db_id}",
        self_id="99999",
        group_id=group_id,
        user_id=user_id,
        sender_name=sender_name,
        content=content,
        is_mentioned_bot=mentioned,
        starts_with_at_other=False,
        timestamp=ts,
    )


# ---------------------------------------------------------------------------
# 1. Paired Director Persona Card (migration, legacy RO DB, bot wiring, API)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_personas_v1_to_v2_migration_and_legacy_readonly_compat(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "personas_v1.db"

    # Seed a legacy v1 DB (migration v1 only, without director_persona_card).
    db_v1 = Database(db_path)
    await db_v1.connect()
    try:
        await db_v1.migrate("personas", _PERSONA_MIGRATIONS[:1])
        await db_v1.execute(
            """
            INSERT INTO personas (
                persona_id, system_prompt, begin_dialogs, custom_error_message,
                created_at, updated_at
            )
            VALUES ('default', '默认旧人设', '[]', '', 1700000000, 1700000000),
                   ('xingya', '我是星芽', '[]', '稍等呀', 1700000001, 1700000001)
            """
        )
        await db_v1.execute(
            """
            INSERT INTO persona_bindings (session_key, persona_id, updated_at)
            VALUES ('group:100101', 'xingya', 1700000002)
            """
        )
    finally:
        await db_v1.close()

    # Read-only access BEFORE migration must gracefully fall back to "".
    db_ro = Database(db_path, read_only=True)
    await db_ro.connect()
    try:
        ro_store = PersonaStore(db_ro, prompts_dir=tmp_path / "prompts")
        await ro_store.init()
        rec = await ro_store.get_persona("xingya")
        assert rec is not None
        assert rec.director_persona_card == ""
        eff = await ro_store.resolve_effective_persona(
            group_id="100101", user_id="20001"
        )
        assert eff.persona_id == "xingya"
        assert eff.director_persona_card == ""
    finally:
        await db_ro.close()

    # Now run v2 migration and verify lossless upgrade + CRUD.
    db_rw = Database(db_path)
    await db_rw.connect()
    try:
        store = PersonaStore(db_rw, prompts_dir=tmp_path / "prompts")
        await store.init()
        existing = await store.get_persona("xingya")
        assert existing is not None
        assert existing.system_prompt == "我是星芽"
        assert existing.director_persona_card == ""

        updated = await store.update_persona(
            "xingya",
            system_prompt="我是星芽 v2",
            director_persona_card="  角色内核：{bot_name} 活泼毒舌  ",
        )
        assert updated.director_persona_card == "角色内核：{bot_name} 活泼毒舌"
        assert (
            updated.to_dict()["director_persona_card"]
            == "角色内核：{bot_name} 活泼毒舌"
        )

        created = await store.create_persona(
            persona_id="calm",
            system_prompt="冷静搭子",
            director_persona_card="冷静理性，只在技术求助时开口",
        )
        assert created.director_persona_card == "冷静理性，只在技术求助时开口"

        eff_bound = await store.resolve_effective_persona(
            group_id="100101", user_id="20001"
        )
        assert eff_bound.director_persona_card == "角色内核：{bot_name} 活泼毒舌"
    finally:
        await db_rw.close()


@pytest.mark.asyncio
async def test_webui_personas_api_director_persona_card_crud(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig()
    cfg.db.path = tmp_path / "api_personas.db"
    cfg.webui.auth_token = "test-secret"
    save_config(cfg, cfg_path)

    app = create_webui_app(cfg.webui, config_path=cfg_path)
    headers = {
        "Authorization": "Bearer test-secret",
        "Origin": "http://127.0.0.1",
        "Host": "127.0.0.1",
    }
    async with app.test_app():
        client = app.test_client()
        resp = await client.post(
            "/api/personas",
            headers=headers,
            json={
                "persona_id": "xingya",
                "system_prompt": "你是星芽",
                "begin_dialogs": [],
                "custom_error_message": "",
                "director_persona_card": "  星芽场控卡  ",
            },
        )
        assert resp.status_code == 201
        data = await resp.get_json()
        assert data["persona"]["director_persona_card"] == "星芽场控卡"

        # Invalid type -> 422
        bad = await client.put(
            "/api/personas/xingya",
            headers=headers,
            json={
                "system_prompt": "你是星芽",
                "director_persona_card": 12345,
            },
        )
        assert bad.status_code == 422

        # Valid update
        upd = await client.put(
            "/api/personas/xingya",
            headers=headers,
            json={
                "system_prompt": "你是星芽（新）",
                "director_persona_card": "更新后的场控卡",
            },
        )
        assert upd.status_code == 200
        upd_data = await upd.get_json()
        assert upd_data["persona"]["director_persona_card"] == "更新后的场控卡"

        lst = await client.get("/api/personas", headers=headers)
        assert lst.status_code == 200
        lst_data = await lst.get_json()
        matched = [p for p in lst_data["personas"] if p["persona_id"] == "xingya"]
        assert len(matched) == 1
        assert matched[0]["director_persona_card"] == "更新后的场控卡"


@pytest.mark.asyncio
async def test_bot_paired_director_persona_card_priority_and_fallback(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "paired.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.napcat.bot_name = "星芽"
    cfg.napcat.bot_aliases = ["芽芽"]
    cfg.director.persona_card = "全局场控卡：{bot_name}"
    cfg.director.natural_batch_debounce_sec = 0.0

    dir_client = _FakeDirectorClient(
        lambda kw: DirectorDecision(action="ignore", reason="跳过")
    )
    llm = _FakeLLMClient()
    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        adapter=adapter,
        llm_client=llm,  # type: ignore[arg-type]
        director_client=dir_client,  # type: ignore[arg-type]
    )
    async with bot:
        assert bot.persona_store is not None and bot.message_store is not None
        await bot.persona_store.create_persona(
            persona_id="custom_p",
            system_prompt="我是专属人设",
            director_persona_card="专属场控卡：{bot_name}({bot_aliases})",
        )
        await bot.persona_store.set_binding("group", "100101", "custom_p")

        m1, seq1 = await bot.message_store.append_message_with_seq(
            group_id="100101",
            user_id="20001",
            sender_name="小甲",
            role="user",
            content="测试专属场控卡",
            created_at=1_766_560_800,
        )
        await bot._process_director_batch_body(
            "100101",
            (_make_inbound(m1, group_id="100101", group_seq=seq1),),
            trace_id="tr_paired_1",
        )
        assert len(dir_client.calls) == 1
        assert dir_client.calls[0]["persona_card"] == "专属场控卡：星芽(芽芽)"

        # Group without custom director_persona_card falls back to cfg.persona_card
        m2, seq2 = await bot.message_store.append_message_with_seq(
            group_id="100102",
            user_id="20002",
            sender_name="小乙",
            role="user",
            content="测试回退全局",
            created_at=1_766_560_810,
        )
        await bot._process_director_batch_body(
            "100102",
            (
                _make_inbound(
                    m2,
                    group_id="100102",
                    user_id="20002",
                    sender_name="小乙",
                    group_seq=seq2,
                ),
            ),
            trace_id="tr_paired_2",
        )
        assert len(dir_client.calls) == 2
        assert dir_client.calls[1]["persona_card"] == "全局场控卡：星芽"

    # Neutral default card has zero legacy persona remnants.
    assert "妈妈" not in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "奶糯" not in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "微骚" not in DEFAULT_DIRECTOR_PERSONA_CARD


# ---------------------------------------------------------------------------
# 2. #group_seq stable numbering + focus handoff + tightened criteria
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_group_seq_stable_rendering_and_focus_handoff(tmp_path: Path) -> None:
    db = Database(tmp_path / "seq_focus.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        sess_store = SessionStore(
            db, msg_store, SessionConfig(timezone="Asia/Shanghai")
        )
        await msg_store.init()
        await sess_store.init()

        tz = ZoneInfo("Asia/Shanghai")
        ts1 = int(datetime(2026, 12, 24, 14, 10, tzinfo=tz).timestamp())
        ts2 = int(datetime(2026, 12, 24, 14, 12, tzinfo=tz).timestamp())

        m1, s1 = await msg_store.append_message_with_seq(
            group_id="100101",
            user_id="20001",
            sender_name="小甲",
            role="user",
            content="今天写了个脚本",
            created_at=ts1,
            sender_role="admin",
        )
        m2, s2 = await msg_store.append_message_with_seq(
            group_id="100101",
            user_id="20002",
            sender_name="小乙",
            role="user",
            content="结果把自己电脑跑卡死了",
            created_at=ts2,
        )
        assert (s1, s2) == (1, 2)

        session = SessionRecord(
            session_key="group:100101",
            episode_id=1,
            episode_start_id=0,
            window_start_id=m1,
            last_message_at=ts2,
            last_extracted_id=0,
            profile_snapshot="",
            updated_at=ts2,
        )
        turn1 = await sess_store.build_director_group_messages(
            session=session,
            group_id="100101",
            system_prompt="你是星芽。",
            up_to_id=m2,
        )
        assert turn1[1]["content"] == (
            "[14:10 #1] [管理员] 小甲: 今天写了个脚本\n"
            "[14:12 #2] 小乙: 结果把自己电脑跑卡死了"
        )
        # Zero arrows/highlights in history rows -> KV prefix stays byte-identical.
        await msg_store.append_message(
            group_id="100101",
            user_id="99999",
            sender_name="星芽",
            role="assistant",
            content="自损一千",
            created_at=ts2 + 5,
        )
        m3, s3 = await msg_store.append_message_with_seq(
            group_id="100101",
            user_id="20001",
            sender_name="小甲",
            role="user",
            content="重启好了",
            created_at=ts2 + 60,
        )
        assert s3 == 4
        turn2 = await sess_store.build_director_group_messages(
            session=session,
            group_id="100101",
            system_prompt="你是星芽。",
            up_to_id=m3,
        )
        assert turn2[:2] == turn1[:2]
        assert turn2[3]["content"] == "[14:13 #4] 小甲: 重启好了"
    finally:
        await db.close()

    # ReplyBrief focus parsing (80-char cap + to_dict) & dynamic reminder rendering.
    long_focus = "反差焦点" * 30
    parsed = parse_director_response(
        {
            "message_updates": [],
            "decision": {
                "addressee": "open_to_group",
                "action": "reply",
                "target_msg_id": 12,
                "reply_brief": {
                    "intent": "humor",
                    "focus": f"  {long_focus}  ",
                    "avoid": "",
                },
            },
        }
    )
    assert parsed is not None
    brief = parsed[1].reply_brief
    assert brief is not None
    assert len(brief.focus) == 80
    assert brief.to_dict()["focus"] == brief.focus

    tz = ZoneInfo("Asia/Shanghai")
    ts = int(datetime(2026, 12, 24, 14, 12, tzinfo=tz).timestamp())
    rem = format_director_dynamic_reminder(
        timestamp=ts,
        tz=tz,
        target_sender="小乙",
        target_seq=2,
        target_timestamp=ts,
        reply_brief=ReplyBrief(
            intent="humor", focus="写脚本把自己电脑跑卡死的反差", avoid=""
        ),
        reply_kind="initiation",
    )
    assert "这句在接 #2 小乙 (14:12) 的话，玩梗吐槽。" in rem
    assert "- 切入焦点：写脚本把自己电脑跑卡死的反差" in rem

    rem_no_sender = format_director_dynamic_reminder(
        target_seq=9,
        reply_brief={"intent": "react", "focus": "只剩 1% 电还在发图"},
    )
    assert "这句在接 #9 的话，随口接一句。" in rem_no_sender
    assert "- 切入焦点：只剩 1% 电还在发图" in rem_no_sender

    assert '"focus":""' in _SCHEMA_BLOCK
    assert "15~35 字" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "年度报告" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT
    assert "长篇搬运段子" in DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT


# ---------------------------------------------------------------------------
# 3. Pre-Send Critic Gate (DROP / PASS / fail-open / skip / usage / trace)
# ---------------------------------------------------------------------------


def test_critic_gate_parser_config_usage_and_trace_labels() -> None:
    assert _parse_critic_gate_verdict(
        '{"verdict": "DROP", "reason": "复述加泛安抚"}'
    ) == (
        "DROP",
        "复述加泛安抚",
    )
    assert _parse_critic_gate_verdict(
        '```json\n{"verdict": "pass", "reason": "有反差"}\n```'
    ) == ("PASS", "有反差")
    assert _parse_critic_gate_verdict("完全不是 JSON 的废话") == (None, "")

    cfg = DirectorConfig()
    assert cfg.critic_gate_enabled is True
    assert cfg.critic_gate_timeout_sec == 10.0
    assert cfg.critic_gate_reasoning_effort == "none"
    assert "DROP" in cfg.critic_gate_prompt
    assert cfg.critic_gate_prompt == DEFAULT_CRITIC_GATE_PROMPT

    # Hot-reloadable without restart
    base = AppConfig()
    updated = base.model_copy(deep=True)
    updated.director.critic_gate_enabled = False
    updated.director.critic_gate_timeout_sec = 6.0
    updated.director.critic_gate_reasoning_effort = "low"
    updated.director.critic_gate_prompt = "自定义审稿规则"
    assert config_change_requires_restart(base, updated) is False

    # Usage classification: critic_gate -> director (keeps speaker cache pure)
    assert resolve_usage_agent("critic_gate", "llm") == "director"
    assert resolve_usage_agent("chat_reply", "llm") == "speaker"

    # Trace labels & category
    assert TRACE_REASON_LABELS["cancelled_critic"] == "品控闸拦截"
    assert classify_trace_reason("cancelled_critic") == "cancelled"


@pytest.mark.asyncio
async def test_critic_gate_initiation_drop_pass_failopen_and_skip_matrix(
    tmp_path: Path,
) -> None:
    async def _run_case(
        name: str,
        *,
        critic_behavior: Any,
        mentioned: bool = False,
        addressee: str = "open_to_group",
        group_id: str | None = "100101",
        timeout_sec: float = 10.0,
        seed_continuation: bool = False,
    ) -> tuple[_FakeAdapter, _FakeLLMClient, dict[str, Any]]:
        case_dir = tmp_path / name
        case_dir.mkdir(parents=True, exist_ok=True)
        cfg = AppConfig()
        cfg.db.path = case_dir / "bot.db"
        cfg.trace.path = case_dir / "traces.jsonl"
        cfg.trace.capture_payloads = True
        cfg.director.natural_batch_debounce_sec = 0.0
        cfg.director.critic_gate_enabled = True
        cfg.director.critic_gate_timeout_sec = timeout_sec

        def _decide(kw: dict[str, Any]) -> DirectorDecision:
            pm = kw["pending_messages"][-1]
            return DirectorDecision(
                action="reply",
                addressee=addressee,  # type: ignore[arg-type]
                target_msg_id=int(pm["id"]),
                should_quote=False,
                effort="default",
                reason="测试",
                reply_brief=ReplyBrief(intent="react", focus="测试焦点", avoid=""),
            )

        adapter = _FakeAdapter()
        llm = _FakeLLMClient(
            reply_text="加班到三点太难受了，快歇会儿吧",
            critic_behavior=critic_behavior,
        )
        dir_client = _FakeDirectorClient(_decide)
        bot = SpectraBot(
            cfg,
            adapter=adapter,
            llm_client=llm,  # type: ignore[arg-type]
            director_client=dir_client,  # type: ignore[arg-type]
        )
        async with bot:
            adapter._ms = bot.message_store
            assert bot.message_store is not None
            assert bot.trace_payload_store is not None
            if group_id is not None:
                if name == "drop":
                    # Seed prior DB history (user + assistant) to verify Critic Gate
                    # actually loads recent DB rows via before_id=up_to_id+1.
                    await bot.message_store.append_message_with_seq(
                        group_id=group_id,
                        user_id="20002",
                        sender_name="小乙",
                        role="user",
                        content="今晚又要上线版本",
                        created_at=1_766_560_700,
                    )
                    await bot.message_store.append_message(
                        group_id=group_id,
                        user_id="99999",
                        sender_name="星芽",
                        role="assistant",
                        content="辛苦啦别忘了备份",
                        created_at=1_766_560_750,
                    )
                if seed_continuation and bot._gate is not None:
                    prev_id = await bot.message_store.append_message(
                        group_id=group_id,
                        user_id="99999",
                        sender_name="星芽",
                        role="assistant",
                        content="刚才说到哪了",
                        created_at=1_766_560_790,
                    )
                    bot._gate.record_group_reply(
                        group_id,
                        reply_kind="mentioned",
                        proactive=False,
                        target_user_id="20001",
                        reply_db_id=prev_id,
                    )
                mid, seq = await bot.message_store.append_message_with_seq(
                    group_id=group_id,
                    user_id="20001",
                    sender_name="小甲",
                    role="user",
                    content="刚加班到三点",
                    created_at=1_766_560_800,
                )
                msg = _make_inbound(
                    mid,
                    group_id=group_id,
                    mentioned=mentioned,
                    content="刚加班到三点 [图片识别中]"
                    if name == "drop"
                    else "刚加班到三点",
                    group_seq=seq,
                )
                if name == "drop":
                    # Hydrate vision text in DB so Critic sees updated content.
                    await bot.message_store.update_message_content(
                        mid, content="刚加班到三点 [图片: 凌晨三点工位照片]"
                    )
                await bot._process_director_batch_body(
                    group_id, (msg,), trace_id=f"tr_{name}"
                )
                rows = await bot.message_store.get_group_messages(group_id, limit=20)
                assistant_rows = [r for r in rows if r.role == "assistant"]
            else:
                mid = await bot.message_store.append_message(
                    group_id=None,
                    user_id="20001",
                    sender_name="小甲",
                    role="user",
                    content="私聊测试",
                    created_at=1_766_560_800,
                )
                msg = _make_inbound(
                    mid, group_id=None, content="私聊测试", mentioned=False
                )
                dec = GateDecision(
                    should_reply=True,
                    effort="default",
                    reason="private",
                    session_key="private:20001",
                    group_id=None,
                    user_id="20001",
                    self_id="99999",
                    messages=(msg,),
                    batch_mentioned=False,
                    reply_to_msg_id=None,
                    shadow=False,
                    decision_latency_ms=1.0,
                    trace_id=f"tr_{name}",
                )
                await bot._handle_trigger(dec)
                assistant_rows = []

            rec = await bot.trace_payload_store.get_payload(f"tr_{name}")
            payload = rec["payload"] if rec else {}
            payload["_assistant_count"] = len(assistant_rows)
            return adapter, llm, payload

    # Case 1: initiation + DROP -> cancelled_critic, not sent, no new assistant row
    ad_drop, llm_drop, pay_drop = await _run_case(
        "drop",
        critic_behavior='{"verdict": "DROP", "reason": "复述加泛安抚"}',
    )
    assert ad_drop.sent == []
    assert pay_drop["_assistant_count"] == 1  # only the seeded prior assistant row
    assert len(llm_drop.complete_calls) == 1
    assert llm_drop.complete_calls[0]["kwargs"]["scene"] == "critic_gate"
    assert llm_drop.complete_calls[0]["kwargs"]["role_label"] == "critic_gate"
    assert llm_drop.complete_calls[0]["kwargs"]["max_tokens"] == 128
    assert (
        llm_drop.complete_calls[0]["kwargs"]["session_key"]
        == "spectra:critic:group:100101"
    )
    critic_user_prompt = llm_drop.complete_calls[0]["messages"][1]["content"]
    assert "#1] 小乙: 今晚又要上线版本" in critic_user_prompt
    assert "[我]: 辛苦啦别忘了备份" in critic_user_prompt
    assert "#3] 小甲: 刚加班到三点 [图片: 凌晨三点工位照片]" in critic_user_prompt
    assert (
        "【目标消息】\n#3 小甲: 刚加班到三点 [图片: 凌晨三点工位照片]"
        in critic_user_prompt
    )
    deliv_drop = pay_drop["delivery"]
    assert deliv_drop["skip_reason"] == "cancelled_critic"
    assert deliv_drop["critic_gate"]["triggered"] is True
    assert deliv_drop["critic_gate"]["verdict"] == "DROP"
    assert deliv_drop["critic_gate"]["reason"] == "复述加泛安抚"
    assert deliv_drop["critic_gate"]["draft_preview"].startswith("加班到三点")

    # Case 2: initiation + PASS -> sent normally, trace records PASS
    ad_pass, llm_pass, pay_pass = await _run_case(
        "pass",
        critic_behavior='{"verdict": "PASS", "reason": "自然接梗"}',
    )
    assert len(ad_pass.sent) == 1
    assert pay_pass["_assistant_count"] == 1
    assert len(llm_pass.complete_calls) == 1
    assert pay_pass["delivery"]["critic_gate"]["verdict"] == "PASS"
    assert pay_pass["delivery"]["critic_gate"]["degraded"] is False

    # Case 3: initiation + timeout -> fail-open, sent normally
    async def _slow_critic(_msgs: Any, _kw: Any) -> str:
        await asyncio.sleep(2.0)
        return '{"verdict": "DROP", "reason": "too late"}'

    ad_to, _, pay_to = await _run_case(
        "timeout",
        critic_behavior=_slow_critic,
        timeout_sec=1.0,
    )
    assert len(ad_to.sent) == 1
    assert pay_to["delivery"]["critic_gate"]["verdict"] == "PASS"
    assert pay_to["delivery"]["critic_gate"]["degraded"] is True
    assert "TimeoutError" in str(pay_to["delivery"]["critic_gate"]["error"])

    # Case 4: initiation + runtime exception -> fail-open
    ad_err, _, pay_err = await _run_case(
        "error",
        critic_behavior=RuntimeError("upstream 502"),
    )
    assert len(ad_err.sent) == 1
    assert pay_err["delivery"]["critic_gate"]["degraded"] is True

    # Case 5: mentioned -> Critic Gate skipped
    ad_ment, llm_ment, pay_ment = await _run_case(
        "mentioned",
        critic_behavior='{"verdict": "DROP", "reason": "should not run"}',
        mentioned=True,
        addressee="to_self",
    )
    assert len(ad_ment.sent) == 1
    assert llm_ment.complete_calls == []
    assert pay_ment["delivery"]["critic_gate"] is None

    # Case 6: continuation (to_self following recent reply) -> Critic Gate skipped
    ad_cont, llm_cont, pay_cont = await _run_case(
        "continuation",
        critic_behavior='{"verdict": "DROP", "reason": "should not run"}',
        mentioned=False,
        addressee="to_self",
        seed_continuation=True,
    )
    assert len(ad_cont.sent) == 1
    assert llm_cont.complete_calls == []
    assert pay_cont["delivery"]["critic_gate"] is None

    # Case 7: private chat -> Critic Gate skipped
    ad_priv, llm_priv, pay_priv = await _run_case(
        "private",
        critic_behavior='{"verdict": "DROP", "reason": "should not run"}',
        group_id=None,
    )
    assert len(ad_priv.sent) == 1
    assert llm_priv.complete_calls == []
    assert pay_priv["delivery"]["critic_gate"] is None


# ---------------------------------------------------------------------------
# 4. Prompt de-confliction, bad-case contrasts, sticker nudge & tail trimmer
# ---------------------------------------------------------------------------


def test_speaker_prompt_sync_bad_cases_and_rhetorical_relaxation() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    md_text = (
        (repo_root / "prompts" / "speaker_system.md")
        .read_text(encoding="utf-8")
        .strip()
    )
    assert md_text == DEFAULT_SPEAKER_SYSTEM_PROMPT.strip()
    loader = PromptLoader(repo_root / "prompts")
    assert (
        loader.load_speaker_system_prompt().strip()
        == DEFAULT_SPEAKER_SYSTEM_PROMPT.strip()
    )

    assert "[HH:MM #序号] [身份] 昵称: 内容" in DEFAULT_SPEAKER_SYSTEM_PROMPT
    assert (
        "我过去说过什么、做过什么，只能依据真实的 `assistant` 发言"
        in DEFAULT_SPEAKER_SYSTEM_PROMPT
    )
    assert "五、常见 AI 味反例对照" in DEFAULT_SPEAKER_SYSTEM_PROMPT
    assert "复述+泛安抚" in DEFAULT_SPEAKER_SYSTEM_PROMPT
    assert "尬造脱口秀比喻" in DEFAULT_SPEAKER_SYSTEM_PROMPT
    assert "长段子没懂梗字面概括" in DEFAULT_SPEAKER_SYSTEM_PROMPT
    assert "没人问硬扯自身设定" in DEFAULT_SPEAKER_SYSTEM_PROMPT

    # Natural banter with 你/吗 is now allowed; solicitation tails still trimmed.
    assert is_allowed_rhetorical_question("你认真的吗？") is True
    assert is_allowed_rhetorical_question("这也行吗？") is True
    assert is_allowed_rhetorical_question("要不要一起去？") is False
    assert is_allowed_rhetorical_question("你打算什么时候出发？") is False

    seg = SegmentedReplyConfig()
    out_ok, trimmed_ok, _ = trim_initiation_tail_bubbles(
        "笑死我了。你认真的吗？", intent="humor", seg_cfg=seg
    )
    assert out_ok == "笑死我了。你认真的吗？"
    assert trimmed_ok == []

    out_cut, trimmed_cut, _ = trim_initiation_tail_bubbles(
        "这看着不错。要不要我帮你查一下？", intent="humor", seg_cfg=seg
    )
    assert out_cut == "这看着不错。"
    assert trimmed_cut == ["要不要我帮你查一下？"]


# ---------------------------------------------------------------------------
# 5. Frontend Node ESM tests (director_persona_card + cancelled_critic Trace)
# ---------------------------------------------------------------------------


def test_frontend_pr109_persona_card_and_critic_trace_in_node() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    webui_js = (repo_root / "spectra" / "static" / "webui.js").as_uri()
    webui_html = (repo_root / "spectra" / "static" / "webui.html").read_text(
        encoding="utf-8"
    )
    webui_js_src = (repo_root / "spectra" / "static" / "webui.js").read_text(
        encoding="utf-8"
    )
    assert 'id="persona-field-director-card"' in webui_html
    assert "场控角色内核卡" in webui_html
    assert "cancelled_critic" in webui_js_src
    assert "发前品控闸拦截 (cancelled_critic)" in webui_js_src
    assert "deliv.critic_gate" in webui_js_src

    script = f"""
import assert from "node:assert/strict";
import {{
  USAGE_SCENE_LABELS,
  validatePersonaDraft,
  serializePersonaExport,
  parsePersonaImportJson,
}} from "{webui_js}";

assert.equal(USAGE_SCENE_LABELS.critic_gate, "发前品控闸 (Critic)");

const valid = validatePersonaDraft({{
  persona_id: "xingya",
  system_prompt: "你是星芽",
  pairs: [],
  custom_error_message: "",
  director_persona_card: "  星芽场控内核卡  ",
  isEdit: false,
}});
assert.equal(valid.ok, true);
assert.equal(valid.value.director_persona_card, "星芽场控内核卡");

const exported = serializePersonaExport(valid.value);
assert.equal(exported.director_persona_card, "星芽场控内核卡");

const imported = parsePersonaImportJson(JSON.stringify(exported));
assert.equal(imported.ok, true);
assert.equal(imported.value.director_persona_card, "星芽场控内核卡");

// Legacy JSON without director_persona_card still imports cleanly
const legacyImport = parsePersonaImportJson(JSON.stringify({{
  persona_id: "legacy",
  system_prompt: "旧人设",
  begin_dialogs: [],
}}));
assert.equal(legacyImport.ok, true);
assert.equal(legacyImport.value.director_persona_card, "");

// Non-string director_persona_card rejected
const badImport = parsePersonaImportJson(JSON.stringify({{
  persona_id: "bad",
  system_prompt: "旧人设",
  director_persona_card: 42,
}}));
assert.equal(badImport.ok, false);
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stderr}\n{proc.stdout}"
