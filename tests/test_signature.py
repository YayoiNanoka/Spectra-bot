"""Unit and integration tests for spectra.signature and SpectraBot wiring."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from spectra.bot import SpectraBot
from spectra.config import AppConfig
from spectra.db import Database
from spectra.diary import DailyDiaryRecord
from spectra.gate import GateDecision
from spectra.llm import AgentResult, LLMResponse, TokenUsage
from spectra.napcat import InboundMessage
from spectra.personas import PersonaStore
from spectra.signature import (
    SignatureManager,
    _clean_signature,
    build_set_signature_tool,
)

TZ = ZoneInfo("Asia/Shanghai")


def _ts(y: int, m: int, d: int, h: int, mn: int = 0) -> int:
    return int(datetime(y, m, d, h, mn, tzinfo=TZ).timestamp())


class _FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []
        self.tool_loop_calls: list[dict[str, Any]] = []

    async def complete(self, messages: Any, **kwargs: Any) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        text = self._responses.pop(0) if self._responses else ""
        return LLMResponse(content=text, model="fake-llm", usage=TokenUsage())

    async def run_tool_loop(
        self, messages: Any, *, tools: Any = (), **kwargs: Any
    ) -> AgentResult:
        self.tool_loop_calls.append(
            {"messages": [dict(m) for m in messages], "tools": list(tools)}
        )
        msgs = [*messages, {"role": "assistant", "content": "改好啦"}]
        return AgentResult(content="改好啦", messages=msgs, steps=1, usage=TokenUsage())

    async def close(self) -> None:
        return None


class _FakeAdapter:
    def __init__(self, *, ok: bool = True) -> None:
        self.ok = ok
        self.signatures: list[str] = []
        self.sent: list[dict[str, Any]] = []

    async def set_self_longnick(
        self, signature: str, *, self_id: str | None = None
    ) -> bool:
        self.signatures.append(signature)
        return self.ok

    async def send_reply(self, text: str, **kwargs: Any) -> None:
        self.sent.append({"text": text, **kwargs})

    async def shutdown(self) -> None:
        return None


def test_clean_signature_sanitizes_quotes_newlines_and_length() -> None:
    assert _clean_signature("  “「今天\n心情  很好」”  ", 30) == "今天 心情 很好"
    assert _clean_signature('"abcdef"', 4) == "abcd"
    assert _clean_signature("   ", 20) == ""
    assert _clean_signature("hello", 0) == ""


async def test_bot_diary_triggers_signature_sync_without_private_leak(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(
        db={"path": tmp_path / "sig_bot.db"},
        access={"owner_qq": "88888"},
        session={"prompts_dir": tmp_path / "prompts"},
        memory={"enabled": False, "consolidation_enabled": False},
        stickers={"enabled": False},
        proactive={"enabled": False},
        diary={"enabled": False, "min_user_messages": 1},
        signature={"enabled": True, "update_after_diary": True, "max_length": 20},
    )
    sub_resp = json.dumps(
        {
            "mood": "开心",
            "summary": "和主人聊了晚饭和猫猫。",
            "highlights": ["一起挑了晚饭"],
            "unspoken_thought": "希望明天也聊",
            "owner_watch_item": "",
        },
        ensure_ascii=False,
    )
    sup_resp = json.dumps(
        {
            "title": "暖洋洋的一天",
            "mood": "轻松愉快",
            "tier": "important",
            "public_diary": "今天聊了好多有趣的生活琐事，晚风很舒服。",
            "private_diary": "SUPER_SECRET_PRIVATE_CONFESSION_999",
            "owner_brief": "早安主人，昨天聊得很开心。",
        },
        ensure_ascii=False,
    )
    fake_llm = _FakeLLM([sub_resp, sup_resp, "“晚风很舒服，今天也很开心”\n"])
    fake_adapter = _FakeAdapter()
    hook_records: list[DailyDiaryRecord] = []

    async def _on_created(rec: DailyDiaryRecord) -> None:
        hook_records.append(rec)

    bot = SpectraBot(
        cfg,
        llm_client=fake_llm,  # type: ignore[arg-type]
        adapter=fake_adapter,  # type: ignore[arg-type]
        on_daily_diary_created=_on_created,
        wall_clock_fn=lambda: float(_ts(2026, 6, 11, 9, 0)),
    )
    async with bot:
        assert bot.message_store is not None
        assert bot.diary_manager is not None
        assert bot.diary_store is not None
        assert bot.signature_manager is not None
        await bot.message_store.append_message(
            group_id=None,
            user_id="88888",
            sender_name="主人",
            role="user",
            content="今晚吃什么好呢",
            created_at=_ts(2026, 6, 10, 20, 0),
        )
        daily = await bot.diary_manager.generate_for_date("2026-06-10", force=True)
        assert daily is not None
        assert len(hook_records) == 1
        assert fake_adapter.signatures == ["晚风很舒服，今天也很开心"]

        # Signature LLM call must NEVER receive private_diary content.
        sig_prompt_dump = json.dumps(fake_llm.calls[-1], ensure_ascii=False)
        assert "SUPER_SECRET_PRIVATE_CONFESSION_999" not in sig_prompt_dump
        assert "晚风很舒服" in sig_prompt_dump

        refreshed = await bot.diary_store.get_daily_diary("2026-06-10")
        assert refreshed is not None
        assert refreshed.signature_text == "晚风很舒服，今天也很开心"
        assert await bot.signature_manager.count_today_updates("diary") == 1


async def test_set_signature_tool_limits_and_bot_wiring(tmp_path: Path) -> None:
    cfg = AppConfig(
        db={"path": tmp_path / "sig_tool.db"},
        access={"owner_qq": "88888"},
        session={"prompts_dir": tmp_path / "prompts"},
        memory={"enabled": False, "consolidation_enabled": False},
        stickers={"enabled": False},
        proactive={"enabled": False},
        diary={"enabled": False},
        signature={
            "enabled": True,
            "enable_set_signature_tool": True,
            "daily_self_limit": 1,
            "daily_owner_limit": 2,
        },
    )
    now_ts = _ts(2026, 6, 11, 14, 0)
    db = Database(cfg.db.path)
    await db.connect()
    try:
        persona_store = PersonaStore(db, prompts_dir=cfg.session.prompts_dir)
        await persona_store.init()
        adapter = _FakeAdapter()
        mgr = SignatureManager(
            db,
            cfg,
            persona_store=persona_store,
            llm_client=_FakeLLM([]),  # type: ignore[arg-type]
            adapter=adapter,
            wall_clock_fn=lambda: float(now_ts),
        )
        await mgr.init()

        # Non-owner: daily_self_limit=1 and per-turn cap=1.
        self_tool = build_set_signature_tool(mgr, is_owner=False)
        r1 = json.loads(await self_tool.handler(signature="今日宜摸鱼"))
        assert r1 == {"ok": True, "signature": "今日宜摸鱼"}
        r2 = json.loads(await self_tool.handler(signature="第二次"))
        assert r2["ok"] is False

        # New turn for non-owner still hits daily_self_limit=1.
        self_tool_next = build_set_signature_tool(mgr, is_owner=False)
        r3 = json.loads(await self_tool_next.handler(signature="又想改"))
        assert r3 == {"ok": False, "error": "今日个性签名修改次数已达上限。"}

        # Owner has separate quota daily_owner_limit=2.
        for idx in range(2):
            owner_tool = build_set_signature_tool(mgr, is_owner=True)
            res = json.loads(await owner_tool.handler(signature=f"主人签名{idx}"))
            assert res == {"ok": True, "signature": f"主人签名{idx}"}
        owner_tool_3 = build_set_signature_tool(mgr, is_owner=True)
        res3 = json.loads(await owner_tool_3.handler(signature="超限"))
        assert res3 == {"ok": False, "error": "今日个性签名修改次数已达上限。"}
    finally:
        await db.close()

    # Verify SpectraBot._handle_trigger exposes set_signature tool.
    fake_llm = _FakeLLM([])
    fake_adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        llm_client=fake_llm,  # type: ignore[arg-type]
        adapter=fake_adapter,  # type: ignore[arg-type]
    )
    async with bot:
        assert bot.message_store is not None
        db_id = await bot.message_store.append_message(
            group_id=None,
            user_id="88888",
            sender_name="主人",
            role="user",
            content="帮我换个签名",
            created_at=now_ts,
        )
        decision = GateDecision(
            session_key="private:88888",
            group_id=None,
            user_id="88888",
            self_id="10000",
            should_reply=True,
            reason="private",
            effort="default",
            reply_to_msg_id=None,
            batch_mentioned=False,
            shadow=False,
            messages=(
                InboundMessage(
                    db_id=db_id,
                    group_id=None,
                    user_id="88888",
                    sender_name="主人",
                    content="帮我换个签名",
                    timestamp=float(now_ts),
                    self_id="10000",
                    message_id="m1",
                    is_mentioned_bot=False,
                    starts_with_at_other=False,
                ),
            ),
        )
        assert await bot._handle_trigger(decision) is True
        tool_names = [t.name for t in fake_llm.tool_loop_calls[0]["tools"]]
        assert "set_signature" in tool_names
