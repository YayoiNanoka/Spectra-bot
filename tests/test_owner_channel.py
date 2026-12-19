"""Tests for OwnerChannel, QQOwnerTransport, and Bot/Diary/Proactive/WebUI wiring."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from spectra.bot import SpectraBot
from spectra.config import (
    AccessConfig,
    AppConfig,
    DiaryConfig,
    NapCatConfig,
    ProactiveConfig,
    TraceConfig,
    WebUIConfig,
)
from spectra.db import Database
from spectra.diary import DiaryManager, DiaryStore
from spectra.llm import AgentResult, LLMResponse, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, NapCatAdapter, OutboundSticker
from spectra.owner_channel import (
    OwnerChannel,
    OwnerDeliveryResult,
    OwnerInboundEvent,
    OwnerOutboundMessage,
    QQOwnerTransport,
)
from spectra.personas import PersonaStore
from spectra.proactive import ProactiveChatScheduler
from spectra.sessions import SessionStore
from spectra.trace import TraceLogger
from spectra.webui import create_webui_app


class _FakeTransport:
    def __init__(
        self,
        name: str,
        *,
        available: bool = True,
        supports_inbound: bool = False,
        return_ok: bool = True,
    ) -> None:
        self.name, self.supports_inbound = name, supports_inbound
        self.available, self.return_ok = available, return_ok
        self.sent: list[OwnerOutboundMessage] = []

    def is_available(self) -> bool:
        return self.available

    async def send(self, msg: OwnerOutboundMessage) -> OwnerDeliveryResult:
        self.sent.append(msg)
        if not self.return_ok:
            return OwnerDeliveryResult(ok=False, transport=self.name, error="rejected")
        return OwnerDeliveryResult(
            ok=True,
            transport=self.name,
            platform_message_ids=(f"{self.name}-msg-{len(self.sent)}",),
        )


class _FakeLLM:
    def __init__(self, reply: str = "早安主人，昨天聊得很开心！") -> None:
        self.reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    async def complete(self, messages: list[dict[str, Any]], **kw: Any) -> LLMResponse:
        self.calls.append(list(messages))
        return LLMResponse(content=self.reply, usage=TokenUsage(10, 0, 12))

    async def run_tool_loop(
        self, messages: list[dict[str, Any]], **kw: Any
    ) -> AgentResult:
        self.calls.append(list(messages))
        return AgentResult(
            content=self.reply,
            messages=[*messages, {"role": "assistant", "content": self.reply}],
            steps=1,
            usage=TokenUsage(15, 5, 18),
        )

    async def close(self) -> None:
        return None


def _read_trace_lines(path: str | Path) -> list[str]:
    return Path(path).read_text(encoding="utf-8").splitlines()


def _base_config(
    tmp_path: Path, *, owner_qq: str = "10001", dry_run: bool = False
) -> AppConfig:
    return AppConfig(
        db={"path": str(tmp_path / "spectra.db")},
        access=AccessConfig(owner_qq=owner_qq),
        napcat=NapCatConfig(dry_run=dry_run, segmented_reply={"enable": False}),
        trace=TraceConfig(enabled=True, path=str(tmp_path / "trace.jsonl")),
    )


async def test_owner_channel_transport_routing_and_unregister() -> None:
    channel = OwnerChannel()
    t_qq = _FakeTransport("qq", available=True, supports_inbound=True)
    t_tg = _FakeTransport("telegram", available=True, supports_inbound=True)

    channel.register_transport(t_qq, primary=True)
    channel.register_transport(t_tg)

    statuses = channel.list_transports()
    assert [(s.name, s.is_primary, s.available) for s in statuses] == [
        ("qq", True, True),
        ("telegram", False, True),
    ]
    assert channel.get_primary_transport() is t_qq

    # Default selects primary
    r1 = await channel.send_direct(OwnerOutboundMessage(kind="report", text="hello"))
    assert r1.ok and r1.transport == "qq"
    assert len(t_qq.sent) == 1 and len(t_tg.sent) == 0

    # channel_hint overrides primary when available
    r2 = await channel.send_direct(
        OwnerOutboundMessage(kind="alert", text="urgent", channel_hint="telegram")
    )
    assert r2.ok and r2.transport == "telegram"
    assert len(t_tg.sent) == 1

    # Primary unavailable falls back to next available transport
    t_qq.available = False
    r3 = await channel.send_direct(OwnerOutboundMessage(kind="report", text="fallback"))
    assert r3.ok and r3.transport == "telegram"

    # Unregister primary promotes remaining transport
    assert channel.unregister_transport("qq") is True
    assert channel.unregister_transport("missing") is False
    assert channel.get_primary_transport() is t_tg

    # No available transport returns skipped=True
    t_tg.available = False
    r4 = await channel.send_direct(OwnerOutboundMessage(kind="report", text="nobody"))
    assert not r4.ok and r4.skipped is True and r4.transport == ""


async def test_owner_channel_send_direct_persistence_dry_run_and_no_double_trace(
    tmp_path: Path,
) -> None:
    cfg = _base_config(tmp_path, owner_qq="10001", dry_run=False)
    db = Database(tmp_path / "test.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        trace_logger = TraceLogger(cfg.trace)

        channel = OwnerChannel(
            config=cfg,
            message_store=msg_store,
            session_store=session_store,
            trace_logger=trace_logger,
            wall_clock_fn=lambda: 1700000100.0,
        )
        t_qq = _FakeTransport("qq", available=True, supports_inbound=True)
        channel.register_transport(t_qq, primary=True)

        sticker = OutboundSticker(
            file_uri="base64://AAAA",
            description="开心猫猫",
            sticker_id=42,
        )
        res = await channel.send_direct(
            OwnerOutboundMessage(
                kind="report",
                text="任务完成",
                stickers=[sticker],  # type: ignore[arg-type]
            )
        )
        assert res.ok is True
        assert res.message_db_id is not None
        assert res.platform_message_ids == ("qq-msg-1",)

        rows = await msg_store.get_private_messages("10001", limit=10)
        assert len(rows) == 1
        assert rows[0].content == "任务完成"
        assert rows[0].media and rows[0].media[0]["sticker_id"] == 42

        session = await session_store.get_or_create("private:10001")
        assert session.last_message_at == 1700000100

        trace_lines = _read_trace_lines(cfg.trace.path)
        assert len(trace_lines) == 1
        t0 = json.loads(trace_lines[0])
        assert t0["source"] == "owner_channel"
        assert t0["reason"] == "report"
        assert t0["reply_db_id"] == res.message_db_id
        assert t0["dry_run"] is False

        # record_trace=False does not append another trace line
        res2 = await channel.send_direct(
            OwnerOutboundMessage(
                kind="reply",
                text="不重复写trace",
                record_trace=False,
            )
        )
        assert res2.ok is True
        assert len(_read_trace_lines(cfg.trace.path)) == 1

        # Dry-run suppresses physical send but still persists messages & trace
        cfg.napcat.dry_run = True
        sent_before = len(t_qq.sent)
        res3 = await channel.send_direct(
            OwnerOutboundMessage(kind="system", text="dry run msg")
        )
        assert res3.ok is True and res3.dry_run is True
        assert len(t_qq.sent) == sent_before
        assert res3.message_db_id is not None
        trace_lines = _read_trace_lines(cfg.trace.path)
        assert len(trace_lines) == 2
        assert json.loads(trace_lines[-1])["dry_run"] is True
    finally:
        await db.close()


async def test_owner_channel_notify_agent_and_fallback_and_inbound() -> None:
    channel = OwnerChannel()
    t_qq = _FakeTransport("qq", available=True, supports_inbound=True)
    channel.register_transport(t_qq, primary=True)

    # 1. No handler -> fallback_text
    r_no_handler = await channel.notify(
        "diary_brief",
        {"title": "晴天"},
        kind="diary_brief",
        fallback_text="原始早报兜底",
    )
    assert r_no_handler.ok is True and r_no_handler.used_fallback is True
    assert t_qq.sent[-1].text == "原始早报兜底"

    # 2. Mounted agent handler succeeds -> primary path, used_fallback=False
    async def _good_handler(
        event_type: str,
        facts: dict[str, Any] | str,
        kind: Any,
        metadata: dict[str, Any],
    ) -> OwnerDeliveryResult:
        return await channel.send_direct(
            OwnerOutboundMessage(
                kind=kind,
                text=f"Agent润色:{event_type}",
                metadata=metadata,
            )
        )

    channel.set_agent_turn_handler(_good_handler)
    r_agent = await channel.notify(
        "diary_brief",
        {"title": "晴天"},
        kind="diary_brief",
        fallback_text="不会用到",
    )
    assert r_agent.ok is True and r_agent.used_fallback is False
    assert t_qq.sent[-1].text == "Agent润色:diary_brief"

    # 3. Agent handler raises -> degrades smoothly to fallback_text
    async def _bad_handler(*_args: Any) -> OwnerDeliveryResult:
        raise RuntimeError("LLM timeout")

    channel.set_agent_turn_handler(_bad_handler)
    r_degraded = await channel.notify(
        "alert",
        {"detail": "disk"},
        kind="alert",
        fallback_text="告警兜底文本",
    )
    assert r_degraded.ok is True and r_degraded.used_fallback is True
    assert t_qq.sent[-1].text == "告警兜底文本"

    # 3b. Transport failure after agent send must NOT re-send fallback_text
    channel.set_agent_turn_handler(_good_handler)
    t_qq.return_ok = False
    sent_before_fail = len(t_qq.sent)
    r_tx_fail = await channel.notify("alert", "disk", kind="alert", fallback_text="x")
    assert (
        not r_tx_fail.ok and r_tx_fail.transport == "qq" and not r_tx_fail.used_fallback
    )
    assert len(t_qq.sent) == sent_before_fail + 1
    t_qq.return_ok = True

    # 3c. No available transport short-circuits before calling agent_turn_handler
    called = False

    async def _never_called(*_a: Any) -> OwnerDeliveryResult:
        nonlocal called
        called = True
        return OwnerDeliveryResult(ok=True, transport="qq")

    channel.set_agent_turn_handler(_never_called)
    t_qq.available = False
    r_skip = await channel.notify("report", "x", kind="report", fallback_text="fb")
    assert not r_skip.ok and r_skip.skipped is True and not called
    t_qq.available = True

    # 4. dispatch_inbound forwarding
    received: list[OwnerInboundEvent] = []
    assert (
        await channel.dispatch_inbound(
            OwnerInboundEvent(
                transport="qq", sender_id="10001", content="hi", timestamp=1.0
            )
        )
        is None
    )

    async def _on_inbound(ev: OwnerInboundEvent) -> str:
        received.append(ev)
        return "handled"

    channel.set_inbound_dispatcher(_on_inbound)
    out = await channel.dispatch_inbound(
        OwnerInboundEvent(
            transport="telegram", sender_id="owner", content="ping", timestamp=2.0
        )
    )
    assert out == "handled"
    assert len(received) == 1 and received[0].content == "ping"


async def test_qq_owner_transport_with_napcat_persist_false_no_double_write(
    tmp_path: Path,
) -> None:
    cfg = _base_config(tmp_path, owner_qq="10001", dry_run=False)
    db = Database(tmp_path / "qq.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        adapter = NapCatAdapter(cfg, msg_store)
        sent_actions: list[tuple[str, dict[str, Any]]] = []

        async def _fake_call_action(action: str, **params: Any) -> dict[str, Any]:
            sent_actions.append((action, params))
            return {"message_id": 998877}

        adapter._call_action = _fake_call_action  # type: ignore[method-assign]

        channel = OwnerChannel(config=cfg, message_store=msg_store)
        transport = QQOwnerTransport(adapter=adapter, config=cfg)
        channel.register_transport(transport, primary=True)

        assert transport.is_available() is True
        res = await channel.send_direct(
            OwnerOutboundMessage(kind="reply", text="主人你好", record_trace=False)
        )
        assert res.ok is True
        assert res.platform_message_ids == ("998877",)
        assert len(sent_actions) == 1
        assert sent_actions[0][0] == "send_private_msg"

        # Exactly one row in messages (no double write!)
        rows = await msg_store.get_private_messages("10001", limit=10)
        assert len(rows) == 1
        assert rows[0].content == "主人你好"
        assert rows[0].platform_message_id == "998877"

        # Dynamically reads owner_qq from config
        cfg.access.owner_qq = ""
        assert transport.is_available() is False
    finally:
        await db.close()


async def test_diary_manager_brief_uses_owner_channel_and_respects_failure(
    tmp_path: Path,
) -> None:
    cfg = _base_config(tmp_path, owner_qq="10001")
    cfg.diary = DiaryConfig(
        enabled=True,
        push_brief_to_owner=True,
        push_brief_hour=8,
        push_brief_minute=0,
        catchup_days=0,
    )
    db = Database(tmp_path / "diary.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        persona_store = PersonaStore(db)
        await persona_store.init()
        diary_store = DiaryStore(db, cfg)
        await diary_store.init()

        await diary_store.upsert_daily_diary(
            diary_date="2026-05-01",
            title="微风的一天",
            mood="开心",
            tier="normal",
            public_diary="公开日记",
            private_diary="私密日记",
            owner_brief="昨天一切顺利！",
            session_count=1,
        )

        tz = ZoneInfo(cfg.session.timezone)
        morning_ts = int(datetime(2026, 5, 2, 9, 0, tzinfo=tz).timestamp())

        # Failing transport must NOT mark brief_pushed_at
        channel = OwnerChannel(config=cfg, message_store=msg_store)
        failing_t = _FakeTransport("qq", available=True, return_ok=False)
        channel.register_transport(failing_t, primary=True)

        mgr = DiaryManager(
            db,
            cfg,
            diary_store=diary_store,
            message_store=msg_store,
            persona_store=persona_store,
            llm_client=_FakeLLM(),  # type: ignore[arg-type]
            owner_channel=channel,
            wall_clock_fn=lambda: float(morning_ts),
        )
        await mgr.run_once(now_ts=morning_ts)
        rec_after_fail = await diary_store.get_daily_diary("2026-05-01")
        assert rec_after_fail is not None
        assert rec_after_fail.brief_pushed_at == 0

        # Succeeding transport marks brief_pushed_at
        failing_t.return_ok = True
        await mgr.run_once(now_ts=morning_ts)
        rec_after_ok = await diary_store.get_daily_diary("2026-05-01")
        assert rec_after_ok is not None
        assert rec_after_ok.brief_pushed_at == morning_ts
        assert failing_t.sent[-1].kind == "diary_brief"
    finally:
        await db.close()


async def test_proactive_scheduler_owner_uses_owner_channel_no_double_write(
    tmp_path: Path,
) -> None:
    cfg = _base_config(tmp_path, owner_qq="10001")
    cfg.sleep.enabled = False
    cfg.proactive = ProactiveConfig(
        enabled=True,
        include_owner=True,
        min_interval_minutes=1,
        max_interval_minutes=1,
        idle_before_trigger_minutes=1,
        quiet_hours_start=0,
        quiet_hours_end=0,
    )
    db = Database(tmp_path / "proactive.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        persona_store = PersonaStore(db)
        await persona_store.init()
        trace_logger = TraceLogger(cfg.trace)

        channel = OwnerChannel(
            config=cfg,
            message_store=msg_store,
            session_store=session_store,
            trace_logger=trace_logger,
            wall_clock_fn=lambda: 1700005000.0,
        )
        t_qq = _FakeTransport("qq", available=True, supports_inbound=True)
        channel.register_transport(t_qq, primary=True)

        scheduler = ProactiveChatScheduler(
            db,
            cfg,
            message_store=msg_store,
            session_store=session_store,
            persona_store=persona_store,
            llm_client=_FakeLLM("主人最近忙吗？"),  # type: ignore[arg-type]
            owner_channel=channel,
            trace_logger=trace_logger,
            wall_clock_fn=lambda: 1700005000.0,
        )
        await scheduler.init()
        await scheduler.record_user_activity("10001", now_ts=1700000000)

        triggered = await scheduler.run_once(now_ts=1700005000)
        assert triggered == ["10001"]
        assert len(t_qq.sent) == 1
        assert t_qq.sent[0].kind == "proactive_checkin"
        assert t_qq.sent[0].record_trace is False
        assert t_qq.sent[0].sync_session is False

        # Exactly one assistant message and one proactive trace (no double write)
        rows = await msg_store.get_private_messages("10001", limit=10)
        assert len(rows) == 1
        assert rows[0].content == "主人最近忙吗？"
        trace_lines = _read_trace_lines(cfg.trace.path)
        assert len(trace_lines) == 1
        assert json.loads(trace_lines[0])["source"] == "proactive"
    finally:
        await db.close()


async def test_spectra_bot_owner_reply_and_notify_turn(tmp_path: Path) -> None:
    cfg = _base_config(tmp_path, owner_qq="10001", dry_run=True)
    llm = _FakeLLM("好的主人，我收到啦！")
    bot = SpectraBot(cfg, llm_client=llm)  # type: ignore[arg-type]
    async with bot:
        assert bot.owner_channel is not None
        transports = bot.owner_channel.list_transports()
        assert len(transports) == 1
        assert transports[0].name == "qq" and transports[0].is_primary is True

        # Agent-mediated notify turn
        res = await bot.owner_channel.notify(
            "diary_brief",
            {"diary_date": "2026-05-01", "draft_brief": "原始草稿"},
            kind="diary_brief",
            fallback_text="原始草稿",
        )
        assert res.ok is True
        assert res.used_fallback is False
        assert res.dry_run is True
        assert res.message_db_id is not None

        assert bot.message_store is not None
        assert await bot.message_store.get_private_messages("10001", limit=10) == []
        rows = await bot.message_store.get_private_messages(
            "10001", limit=10, include_dry_run=True
        )
        assert len(rows) == 1
        assert rows[0].is_dry_run is True
        assert rows[0].content == "好的主人，我收到啦！"

        # Inbound owner dispatch routes cleanly into message_store
        dispatched = await bot.owner_channel.dispatch_inbound(
            OwnerInboundEvent(
                transport="telegram",
                sender_id="10001",
                content="早安",
                timestamp=1700001234.0,
            )
        )
        assert isinstance(dispatched, InboundMessage)
        assert dispatched.content == "早安"

    # Externally injected OwnerChannel preserves its primary transport across start()
    injected = OwnerChannel(config=cfg)
    custom_t = _FakeTransport("telegram", available=True)
    injected.register_transport(custom_t, primary=True)
    async with SpectraBot(cfg, llm_client=llm, owner_channel=injected) as bot2:  # type: ignore[arg-type]
        assert bot2.owner_channel.get_primary_transport() is custom_t


async def test_webui_overview_owner_transports_and_default_access_section(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = _base_config(tmp_path, owner_qq="10001")
    cfg_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    # 1. Without owner_channel -> empty list
    app_standalone = create_webui_app(WebUIConfig(), config_path=cfg_path)
    async with app_standalone.test_app() as test_app:
        client = test_app.test_client()
        resp = await client.get("/api/overview")
        assert resp.status_code == 200
        data = await resp.get_json()
        assert data["owner_transports"] == []
        assert data["bot"]["owner_qq"] == "10001"

    # 2. With owner_channel -> serialized transport statuses
    channel = OwnerChannel(config=cfg)
    channel.register_transport(
        _FakeTransport("qq", available=True, supports_inbound=True),
        primary=True,
    )
    app_with_bot = create_webui_app(
        WebUIConfig(),
        config_path=cfg_path,
        bot_running=True,
        owner_channel=channel,
    )
    async with app_with_bot.test_app() as test_app:
        client = test_app.test_client()
        resp = await client.get("/api/overview")
        assert resp.status_code == 200
        data = await resp.get_json()
        assert data["owner_transports"] == [
            {
                "name": "qq",
                "supports_inbound": True,
                "available": True,
                "is_primary": True,
            }
        ]


def test_webui_default_settings_section_is_access() -> None:
    """Frontend contract: default settings section is 'access' and JS is hygienic."""
    webui_js = Path(__file__).resolve().parent.parent / "spectra/static/webui.js"
    js_src = webui_js.read_text(encoding="utf-8")
    assert "innerHTML" not in js_src
    assert "res.json()" not in js_src

    schema_json = json.dumps(AppConfig.model_json_schema())
    module_uri = json.dumps(webui_js.as_uri())
    node_script = (
        f"import {{ getDefaultSettingsSection }} from {module_uri};\n"
        f"const schema = {schema_json};\n"
        "console.log(getDefaultSettingsSection(schema));\n"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "access"
