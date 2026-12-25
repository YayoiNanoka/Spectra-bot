"""PR #128 tests: group mute hardening, self-heal, partial accounting & WebUI."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from aiocqhttp import ActionFailed
from helpers_director import FakeDirectorClient
from openai import AsyncOpenAI
from tenacity import wait_none

from spectra.bot import SpectraBot
from spectra.config import (
    AccessConfig,
    AppConfig,
    DatabaseConfig,
    GateConfig,
    LLMConfig,
    NapCatConfig,
    SegmentedReplyConfig,
    SessionConfig,
    TraceConfig,
    WebUIConfig,
)
from spectra.db import Database
from spectra.llm import LLMClient
from spectra.messages import MessageStore
from spectra.napcat import (
    MUTE_RECHECK_INTERVAL_SEC,
    GroupMuteState,
    NapCatAdapter,
    _is_group_info_whole_banned,
    _parse_napcat_bool_or_nonzero,
)
from spectra.trace import TRACE_REASON_LABELS
from spectra.webui import create_webui_app

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _ActionRecorder:
    def __init__(self, responses: dict[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._responses = responses or {}

    async def __call__(self, action: str, **params: Any) -> Any:
        self.calls.append((action, params))
        handler = self._responses.get(action)
        if callable(handler):
            res = handler(params)
            if asyncio.iscoroutine(res):
                return await res
            return res
        if isinstance(handler, Exception):
            raise handler
        return handler


@pytest.fixture
async def store() -> MessageStore:
    db = Database(":memory:")
    await db.connect()
    msg_store = MessageStore(db)
    await msg_store.init()
    try:
        yield msg_store
    finally:
        await db.close()


def _make_adapter(
    store: MessageStore,
    *,
    config: AppConfig | None = None,
    wall_clock: _FakeClock | None = None,
    action_responses: dict[str, Any] | None = None,
    captioner: Any | None = None,
    defer_group_vision: bool = True,
) -> tuple[NapCatAdapter, _ActionRecorder, _FakeClock]:
    clock = wall_clock or _FakeClock()

    async def fake_sleep(_sec: float) -> None:
        return None

    adapter = NapCatAdapter(
        config=config or AppConfig(),
        message_store=store,
        captioner=captioner,
        defer_group_vision=defer_group_vision,
        sleep_fn=fake_sleep,
        wall_clock_fn=clock,
    )
    recorder = _ActionRecorder(action_responses)
    adapter.bot.call_action = recorder  # type: ignore[method-assign]
    return adapter, recorder, clock


def _make_llm_client(
    captured_payloads: list[dict[str, Any]],
    reply_text: str = "第一句。第二句！",
) -> tuple[LLMClient, AsyncOpenAI]:
    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-pr128",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 12,
                    "total_tokens": 62,
                },
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    openai_client = AsyncOpenAI(
        base_url="https://llm.test/v1",
        api_key="test-key",
        http_client=http_client,
        max_retries=0,
    )
    return (
        LLMClient(
            LLMConfig(
                base_url="https://llm.test/v1",
                api_key="test-key",
                model="gpt-4o",
            ),
            openai_client=openai_client,
            retry_wait=wait_none(),
        ),
        openai_client,
    )


# 1. Race guard: concurrent ban event during sync_group_mute must not be clobbered
async def test_sync_group_mute_race_guard_preserves_concurrent_ban_event(
    store: MessageStore,
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    gate = asyncio.Event()
    proceed = asyncio.Event()

    async def slow_member_info(params: dict[str, Any]) -> dict[str, Any]:
        if str(params.get("user_id")) == "99999":
            gate.set()
            await proceed.wait()
            # Stale API response claiming bot is NOT muted
            return {"role": "member", "shut_up_timestamp": 0}
        return {"card": "管理员", "nickname": "Admin"}

    adapter, _rec, _ = _make_adapter(
        store,
        wall_clock=clock,
        action_responses={
            "get_group_member_info": slow_member_info,
            "get_group_info": {"group_all_shut": 0},
        },
    )
    adapter._last_self_id = "99999"

    sync_task = asyncio.create_task(
        adapter.sync_group_mute("10001", self_id="99999", on_send_failure=False)
    )
    await gate.wait()

    # While sync_group_mute is in flight, a fresh ban event arrives!
    await adapter.handle_group_ban_event(
        {
            "sub_type": "ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 99999,
            "operator_id": 11111,
            "duration": 600,
        }
    )
    assert adapter.is_group_muted("10001") is True

    # Now let the stale API response complete
    proceed.set()
    result = await sync_task

    assert result is not None
    assert result.kind == "self"
    assert result.source == "event"
    assert result.duration_sec == 600
    assert adapter.is_group_muted("10001") is True


# 2. Whole-group mute owner/admin exemption + demotion send failure self-heal
async def test_whole_ban_admin_exemption_and_demotion_self_heal(
    store: MessageStore,
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    role_box = {"role": "admin"}

    def member_info(_params: dict[str, Any]) -> dict[str, Any]:
        return {"role": role_box["role"], "shut_up_timestamp": 0}

    adapter, _rec, _ = _make_adapter(
        store,
        wall_clock=clock,
        action_responses={
            "get_group_member_info": member_info,
            "get_group_info": {"group_all_shut": -1},
        },
    )
    adapter._last_self_id = "99999"

    # Whole ban arrives -> adapter probes bot's own role ("admin") -> exempt!
    await adapter.handle_group_ban_event(
        {
            "sub_type": "whole_ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 0,
            "operator_id": 11111,
        }
    )
    assert adapter._self_roles.get("10001") == "admin"
    assert "10001" in adapter._whole_muted_groups
    assert adapter.is_group_muted("10001") is False
    assert adapter.get_muted_groups() == {}
    assert adapter.get_muted_groups_summary() == []

    # Bot is demoted to "member" -> next send fails with NapCat mute error -> self-heals
    role_box["role"] = "member"
    state = await adapter.sync_group_mute(
        "10001", self_id="99999", on_send_failure=True
    )
    assert state is not None
    assert state.kind == "whole"
    assert state.source == "api_sync"
    assert adapter._self_roles.get("10001") == "member"
    assert adapter.is_group_muted("10001") is True
    summary = adapter.get_muted_groups_summary()
    assert len(summary) == 1
    assert summary[0]["kind"] == "whole"
    assert summary[0]["source"] == "api_sync"


# 3. NapCat group_all_shut + whole_ban + shutup_time_whole parsing compatibility
def test_napcat_whole_ban_field_compatibility() -> None:
    assert _parse_napcat_bool_or_nonzero(-1) is True
    assert _parse_napcat_bool_or_nonzero(1) is True
    assert _parse_napcat_bool_or_nonzero("-1") is True
    assert _parse_napcat_bool_or_nonzero("true") is True
    assert _parse_napcat_bool_or_nonzero(True) is True
    assert _parse_napcat_bool_or_nonzero(0) is False
    assert _parse_napcat_bool_or_nonzero("0") is False
    assert _parse_napcat_bool_or_nonzero("false") is False
    assert _parse_napcat_bool_or_nonzero("") is False
    assert _parse_napcat_bool_or_nonzero(None) is False

    assert _is_group_info_whole_banned({"group_all_shut": -1}) is True
    assert _is_group_info_whole_banned({"group_all_shut": "1"}) is True
    assert _is_group_info_whole_banned({"whole_ban": True}) is True
    assert _is_group_info_whole_banned({"shutup_time_whole": 1700000100}) is True
    assert (
        _is_group_info_whole_banned(
            {"group_all_shut": 0, "whole_ban": False, "shutup_time_whole": 0}
        )
        is False
    )


# 4. Proactive sync_group_mute clears early-lifted self-mute and creates UnmuteAnchor
async def test_proactive_sync_clears_early_lifted_mute_and_emits_anchor(
    store: MessageStore,
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    adapter, _rec, _ = _make_adapter(
        store,
        wall_clock=clock,
        action_responses={
            "get_group_member_info": {"card": "严厉管理员", "role": "member"},
            "get_group_info": {"group_all_shut": 0},
        },
    )
    await adapter.handle_group_ban_event(
        {
            "sub_type": "ban",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 99999,
            "operator_id": 11111,
            "duration": 600,
        }
    )
    assert adapter.is_group_muted("10001") is True

    # Simulate early lift on QQ without notice arriving -> proactive sync heals it
    adapter.bot.call_action._responses["get_group_member_info"] = {  # type: ignore[attr-defined]
        "role": "member",
        "shut_up_timestamp": 0,
    }
    clock.advance(60.0)
    res = await adapter.sync_group_mute("10001", self_id="99999", on_send_failure=False)
    assert res is None
    assert adapter.is_group_muted("10001") is False

    anchor = adapter.consume_unmute_anchor("10001")
    assert anchor is not None
    assert anchor.operator_name == "严厉管理员"
    assert anchor.duration_sec == 600


# 5. API failures keep old state & never write 600s fallback if on_send_failure=False
async def test_sync_group_mute_api_failure_preserves_state_and_no_fallback(
    store: MessageStore,
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    adapter, _rec, _ = _make_adapter(
        store,
        wall_clock=clock,
        action_responses={
            "get_group_member_info": RuntimeError("timeout"),
            "get_group_info": RuntimeError("timeout"),
        },
    )
    adapter._last_self_id = "99999"

    # Unmuted group + API failure + on_send_failure=False -> remains unmuted
    res_unmuted = await adapter.sync_group_mute(
        "10001", self_id="99999", on_send_failure=False
    )
    assert res_unmuted is None
    assert adapter.is_group_muted("10001") is False

    # Existing muted group + API failure -> preserved untouched
    existing = GroupMuteState(
        group_id="10002",
        kind="self",
        muted_until=clock.now + 500,
        duration_sec=500,
        muted_at=clock.now,
        source="event",
    )
    adapter._self_muted_groups["10002"] = existing
    res_existing = await adapter.sync_group_mute(
        "10002", self_id="99999", on_send_failure=False
    )
    assert res_existing is existing
    assert adapter.is_group_muted("10002") is True

    # Missing shut_up_timestamp -> treated as unknown, keeps existing self mute
    adapter.bot.call_action._responses["get_group_member_info"] = {  # type: ignore[attr-defined]
        "role": "member"
    }
    res_missing = await adapter.sync_group_mute(
        "10002", self_id="99999", on_send_failure=False
    )
    assert res_missing is existing

    # on_send_failure=True on unmuted group with API failure -> writes fallback
    res_fb = await adapter.sync_group_mute(
        "10003", self_id="99999", on_send_failure=True
    )
    assert res_fb is not None
    assert res_fb.source == "fallback"
    assert res_fb.muted_until == pytest.approx(
        clock.now + adapter._config.napcat.mute_fallback_cooldown_sec
    )


# 6. partial_sent mid-send mute accounting closure in SpectraBot
async def test_bot_partial_sent_mute_commits_full_accounting(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "default.md").write_text("测试助手。", encoding="utf-8")
    trace_path = tmp_path / "trace.jsonl"
    clock = _FakeClock(1_700_000_000.0)
    llm_payloads: list[dict[str, Any]] = []
    llm_client, openai_client = _make_llm_client(
        llm_payloads, reply_text="第一句。第二句！"
    )

    async def fast_sleep(_sec: float) -> None:
        return None

    cfg = AppConfig(
        db=DatabaseConfig(path=":memory:"),
        napcat=NapCatConfig(
            bot_name="Spectra",
            segmented_reply=SegmentedReplyConfig(enable=True),
        ),
        gate=GateConfig(group_debounce_sec=0.0, max_batch_wait_sec=0.0),
        session=SessionConfig(prompts_dir=str(prompts_dir)),
        trace=TraceConfig(enabled=True, path=str(trace_path), capture_payloads=True),
    )
    cfg.sleep.enabled = False
    cfg.director.natural_batch_debounce_sec = 0.0

    bot = SpectraBot(
        cfg,
        llm_client=llm_client,
        director_client=FakeDirectorClient(),  # type: ignore[arg-type]
        sleep_fn=fast_sleep,
        wall_clock_fn=clock,
    )
    async with bot:
        assert bot.adapter is not None
        assert bot.message_store is not None
        assert bot._session_store is not None
        assert bot._trace_payload_store is not None

        send_attempts = {"n": 0}

        def send_group_msg_handler(_params: dict[str, Any]) -> dict[str, Any]:
            send_attempts["n"] += 1
            if send_attempts["n"] == 1:
                return {"message_id": 5001}
            raise ActionFailed(
                {
                    "retcode": 1200,
                    "message": '发送群消息失败: {"result":120,"errMsg":"muted"}',
                }
            )

        recorder = _ActionRecorder(
            {
                "send_group_msg": send_group_msg_handler,
                "get_group_member_info": {
                    "role": "member",
                    "shut_up_timestamp": int(clock.now + 300),
                },
                "get_group_info": {"group_all_shut": 0},
            }
        )
        bot.adapter.bot.call_action = recorder  # type: ignore[method-assign]

        await bot.adapter.handle_event(
            {
                "message_type": "group",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 20002,
                "message_id": "m-partial-1",
                "time": int(clock.now),
                "sender": {"nickname": "Bob"},
                "message": [
                    {"type": "at", "data": {"qq": "99999"}},
                    {"type": "text", "data": {"text": " 说两句"}},
                ],
            }
        )
        for _ in range(40):
            if send_attempts["n"] >= 2 and bot.adapter.is_group_muted("10001"):
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.05)

        assert send_attempts["n"] == 2
        assert bot.adapter.is_group_muted("10001") is True

        # Partial outbound text was persisted to MessageStore
        rows = await bot.message_store.get_group_messages("10001", limit=10)
        assistant_rows = [r for r in rows if r.role == "assistant"]
        assert len(assistant_rows) == 1
        assert "第一句" in assistant_rows[0].content

        # Trace entry recorded reply_sent=True, error=None, reply_db_id populated
        entries = [
            json.loads(line)
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        replied = [e for e in entries if e.get("reply_sent") is True]
        assert len(replied) == 1
        assert replied[0]["error"] is None
        assert replied[0]["reply_db_id"] == assistant_rows[0].id

        # Trace payload records muted_mid_send=True and mute_error
        payload_row = await bot._trace_payload_store.get_payload(replied[0]["trace_id"])
        assert payload_row is not None
        delivery = payload_row["payload"]["delivery"]
        assert delivery["muted_mid_send"] is True
        assert "muted" in str(delivery["mute_error"]).lower()

    await llm_client.close()
    await openai_client.close()


# 7. cancelled_group_muted label + Node ESM contract test for getTracePillMeta
def test_cancelled_group_muted_trace_label_and_webui_pill_contract() -> None:
    assert "cancelled_group_muted" in TRACE_REASON_LABELS
    assert TRACE_REASON_LABELS["cancelled_group_muted"] == "禁言中止"

    js_path = REPO_ROOT / "spectra/static/webui.js"
    js_text = js_path.read_text(encoding="utf-8")
    assert "cancelled_group_muted" in js_text
    assert "renderActiveChatMuteBanner" in js_text

    # Extract getTracePillMeta + formatLatencyShort and execute in Node
    script = f"""
const fs = require("fs");
const src = fs.readFileSync({json.dumps(str(js_path))}, "utf8");
const mLat = src.match(
  /function formatLatencyShort\\([^)]*\\)\\s*\\{{[\\s\\S]*?\\n\\}}/
);
const mPill = src.match(
  /function getTracePillMeta\\(tr\\)\\s*\\{{[\\s\\S]*?\\n\\}}/
);
if (!mLat || !mPill) {{
  console.error("Failed to extract functions");
  process.exit(2);
}}
eval(mLat[0]);
eval(mPill[0]);

const r1 = getTracePillMeta({{
  should_reply: true,
  reply_sent: false,
  skip_reason: "cancelled_group_muted",
  reason: "director_mentioned",
  error: null,
  total_latency_ms: 420,
}});
if (
  !r1.label.includes("禁言中止") ||
  r1.label.includes("已回复") ||
  r1.label.includes("异常")
) {{
  console.error("Unexpected pill for cancelled_group_muted:", r1);
  process.exit(1);
}}
if (r1.cls !== "is-muted-cancelled") {{
  console.error("Unexpected cls:", r1);
  process.exit(1);
}}
console.log(JSON.stringify(r1));
"""
    proc = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node check failed: {proc.stderr}"


# 8. Read-only DB (read_only=True / immutable=1) zero-write compatibility
async def test_init_mute_store_read_only_db_zero_writes(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_ro.db"
    clock = _FakeClock(1_700_000_000.0)

    # Create legacy group_mutes table WITHOUT 'source' column
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute(
            "CREATE TABLE group_mutes ("
            "group_id TEXT NOT NULL, kind TEXT NOT NULL, muted_until REAL, "
            "duration_sec INTEGER NOT NULL DEFAULT 0, "
            "muted_at REAL NOT NULL DEFAULT 0, "
            "operator_id TEXT NOT NULL DEFAULT '', "
            "operator_name TEXT NOT NULL DEFAULT '', "
            "PRIMARY KEY (group_id, kind))"
        )
        # Active self mute + expired self mute
        conn.execute(
            "INSERT INTO group_mutes VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("10001", "self", clock.now + 300, 300, clock.now, "111", "群主"),
        )
        conn.execute(
            "INSERT INTO group_mutes VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("10002", "self", clock.now - 10, 300, clock.now - 310, "111", "群主"),
        )
        conn.commit()
    finally:
        conn.close()

    ro_db = Database(str(db_file), read_only=True)
    await ro_db.connect()
    try:
        msg_store = MessageStore(ro_db)
        adapter, _rec, _ = _make_adapter(msg_store, wall_clock=clock)
        # Must NOT attempt CREATE TABLE, ALTER TABLE, or DELETE!
        await adapter.init_mute_store()
        assert adapter.is_group_muted("10001") is True
        assert adapter.is_group_muted("10002") is False
        st = adapter.get_muted_groups()["10001"]
        assert st.source == "event"
        assert st.operator_name == "群主"
        # Persist / delete on read-only DB are silent no-ops
        await adapter._persist_group_mute(st)
        await adapter._delete_group_mute("10001", "self")
    finally:
        await ro_db.close()

    # Read-only DB without group_mutes table at all -> returns cleanly
    empty_file = tmp_path / "empty_ro.db"
    sqlite3.connect(str(empty_file)).close()
    ro_empty = Database(str(empty_file), read_only=True)
    await ro_empty.connect()
    try:
        adapter2, _rec2, _ = _make_adapter(MessageStore(ro_empty), wall_clock=clock)
        await adapter2.init_mute_store()
        assert adapter2.get_muted_groups() == {}
    finally:
        await ro_empty.close()


# 9. duration<=0 sync, dry_run vision gate, lifecycle/hot-config sync, watchdog recheck
async def test_duration_non_positive_sync_and_ban_info_logging(
    store: MessageStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    adapter, recorder, _ = _make_adapter(
        store,
        wall_clock=clock,
        action_responses={
            "get_group_member_info": {
                "role": "member",
                "shut_up_timestamp": int(clock.now + 120),
            },
            "get_group_info": {"group_all_shut": 0},
        },
    )
    with caplog.at_level(logging.INFO, logger="spectra.napcat"):
        res = await adapter.handle_group_ban_event(
            {
                "sub_type": "ban",
                "self_id": 99999,
                "group_id": 10001,
                "user_id": 99999,
                "operator_id": 11111,
                "duration": 0,
            }
        )
    assert res is not None
    assert res.kind == "self"
    assert res.muted_until == pytest.approx(clock.now + 120)
    assert res.source == "api_sync"
    assert any(c[0] == "get_group_member_info" for c in recorder.calls)
    assert any("Inbound group_ban" in rec.message for rec in caplog.records)


async def test_dry_run_vision_gate_aligned_with_muted_group(
    store: MessageStore,
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    captioned: list[str] = []

    class _FakeCaptioner:
        async def caption(self, src: str) -> str:
            captioned.append(src)
            return "一只猫"

    cfg = AppConfig(napcat=NapCatConfig(dry_run_groups=["10001"]))
    cfg.sleep.enabled = False
    adapter, _rec, _ = _make_adapter(
        store,
        config=cfg,
        wall_clock=clock,
        captioner=_FakeCaptioner(),
        defer_group_vision=False,
    )
    adapter._self_muted_groups["10001"] = GroupMuteState(
        group_id="10001", kind="self", muted_until=clock.now + 300
    )
    adapter._self_muted_groups["10002"] = GroupMuteState(
        group_id="10002", kind="self", muted_until=clock.now + 300
    )

    # Group 10001 is muted AND dry_run -> vision ALLOWED
    await adapter.handle_event(
        {
            "message_type": "group",
            "self_id": 99999,
            "group_id": 10001,
            "user_id": 20002,
            "message_id": "m-img-dry",
            "time": int(clock.now),
            "sender": {"nickname": "Bob"},
            "message": [{"type": "image", "data": {"url": "https://img.test/a.png"}}],
        }
    )
    # Group 10002 is muted and NOT dry_run -> vision SKIPPED
    await adapter.handle_event(
        {
            "message_type": "group",
            "self_id": 99999,
            "group_id": 10002,
            "user_id": 20002,
            "message_id": "m-img-live",
            "time": int(clock.now),
            "sender": {"nickname": "Bob"},
            "message": [{"type": "image", "data": {"url": "https://img.test/b.png"}}],
        }
    )
    assert captioned == ["https://img.test/a.png"]


async def test_watchdog_proactive_sync_and_periodic_recheck_zero_calls_when_unmuted(
    store: MessageStore,
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    cfg = AppConfig(
        napcat=NapCatConfig(dry_run_groups=["10001"]),
        access=AccessConfig(group_mode="blacklist", group_blacklist=["10003"]),
    )
    adapter, recorder, _ = _make_adapter(
        store,
        config=cfg,
        wall_clock=clock,
        action_responses={
            "get_group_list": [
                {"group_id": 10001, "group_name": "DryRun群"},
                {"group_id": 10002, "group_name": "Live群"},
                {"group_id": 10003, "group_name": "黑名单群"},
            ],
            "get_group_member_info": {"role": "member", "shut_up_timestamp": 0},
            "get_group_info": {"group_all_shut": 0},
        },
    )
    # Fake WS connected
    adapter._bot._wsr_api_clients = {"99999": object()}  # type: ignore[attr-defined]

    # Lifecycle connect sets _mute_sync_due=True (even if self_id unchanged)
    await adapter.handle_lifecycle_event({"sub_type": "connect", "self_id": 99999})
    assert adapter._mute_sync_due is True

    await adapter.run_mute_sync_tick()
    assert adapter._mute_sync_due is False
    probed_gids = {
        str(c[1]["group_id"]) for c in recorder.calls if c[0] == "get_group_member_info"
    }
    # Includes dry_run group 10001 and live group 10002, excludes blacklisted 10003
    assert probed_gids == {"10001", "10002"}

    # Advance 600s with NO muted groups -> ZERO API calls!
    calls_before = len(recorder.calls)
    clock.advance(MUTE_RECHECK_INTERVAL_SEC + 10.0)
    await adapter.run_mute_sync_tick()
    assert len(recorder.calls) == calls_before

    # Now add a muted group and advance 600s -> ONLY that muted group is rechecked
    adapter._self_muted_groups["10002"] = GroupMuteState(
        group_id="10002", kind="self", muted_until=clock.now + 3600
    )
    clock.advance(MUTE_RECHECK_INTERVAL_SEC + 1.0)
    await adapter.run_mute_sync_tick()
    recheck_gids = {
        str(c[1]["group_id"])
        for c in recorder.calls[calls_before:]
        if c[0] == "get_group_member_info"
    }
    assert recheck_gids == {"10002"}
    assert adapter.is_group_muted("10002") is False


async def test_apply_hot_config_marks_mute_sync_due(tmp_path: Path) -> None:
    cfg = AppConfig(db=DatabaseConfig(path=":memory:"))
    cfg.sleep.enabled = False
    bot = SpectraBot(cfg)
    async with bot:
        assert bot.adapter is not None
        assert bot.adapter._mute_sync_due is False

        # Dry-run change triggers mark_mute_sync_due
        new_cfg = cfg.model_copy(deep=True)
        new_cfg.napcat.dry_run = True
        await bot.apply_hot_config(new_cfg)
        assert bot.adapter._mute_sync_due is True

        # Reset and test access change
        bot.adapter._mute_sync_due = False
        new_cfg2 = new_cfg.model_copy(deep=True)
        new_cfg2.access.group_blacklist = ["55555"]
        await bot.apply_hot_config(new_cfg2)
        assert bot.adapter._mute_sync_due is True


# 10. WebUI API: /api/chats, /api/sessions/policies, recheck & force-clear
async def test_webui_group_mute_apis_and_guards(tmp_path: Path) -> None:
    clock = _FakeClock(1_700_000_000.0)
    db_path = tmp_path / "webui_mute.db"
    cfg_path = tmp_path / "config.yaml"
    cfg = AppConfig(db=DatabaseConfig(path=str(db_path)))
    cfg_path.write_text("db:\n  path: " + json.dumps(str(db_path)) + "\n", "utf-8")

    db = Database(str(db_path))
    await db.connect()
    msg_store = MessageStore(db)
    await msg_store.init()
    await msg_store.append_message(
        group_id="10001",
        user_id="20002",
        sender_name="Bob",
        role="user",
        content="hi",
        created_at=int(clock.now),
    )

    adapter, _rec, _ = _make_adapter(
        msg_store,
        config=cfg,
        wall_clock=clock,
        action_responses={
            "get_group_list": [{"group_id": 10001, "group_name": "测试群"}],
            "get_group_member_info": {"role": "member", "shut_up_timestamp": 0},
            "get_group_info": {"group_all_shut": 0},
        },
    )
    adapter._last_self_id = "99999"
    adapter._self_muted_groups["10001"] = GroupMuteState(
        group_id="10001",
        kind="self",
        muted_until=clock.now + 600,
        operator_name="群主",
        duration_sec=600,
        muted_at=clock.now,
        source="event",
    )

    app = create_webui_app(
        WebUIConfig(),
        config_path=cfg_path,
        adapter=adapter,
        message_store=msg_store,
    )
    try:
        async with app.test_app() as test_app:
            client = test_app.test_client()
            # GET /api/chats includes mute object and is_muted
            r_chats = await client.get("/api/chats")
            assert r_chats.status_code == 200
            chats_data = await r_chats.get_json()
            grp_sess = next(
                s for s in chats_data["sessions"] if s.get("group_id") == "10001"
            )
            assert grp_sess["is_muted"] is True
            assert grp_sess["mute"]["kind"] == "self"
            assert grp_sess["mute"]["source"] == "event"
            assert grp_sess["mute"]["operator_name"] == "群主"

            # GET /api/sessions/policies includes mute object
            r_pol = await client.get("/api/sessions/policies")
            assert r_pol.status_code == 200
            pol_data = await r_pol.get_json()
            pol_grp = next(
                s for s in pol_data["sessions"] if s.get("session_key") == "group:10001"
            )
            assert pol_grp["is_muted"] is True
            assert pol_grp["mute"]["kind"] == "self"
            assert pol_grp["mute"]["source"] == "event"

            # Invalid group_id -> 400
            r_bad = await client.post("/api/groups/abc/mute/recheck")
            assert r_bad.status_code == 400
            r_bad_del = await client.delete("/api/groups/abc/mute")
            assert r_bad_del.status_code == 400

            # Replay read-only run_id -> 403
            r_ro1 = await client.post("/api/groups/10001/mute/recheck?run_id=eval-1")
            assert r_ro1.status_code == 403
            r_ro2 = await client.delete("/api/groups/10001/mute?run_id=eval-1")
            assert r_ro2.status_code == 403

            # POST /api/groups/10001/mute/recheck -> heals early-lifted mute
            r_rec = await client.post("/api/groups/10001/mute/recheck")
            assert r_rec.status_code == 200
            rec_data = await r_rec.get_json()
            assert rec_data["is_muted"] is False
            assert rec_data["mute"] is None
            assert adapter.is_group_muted("10001") is False

            # Re-add both self and whole mute, then DELETE /api/groups/10001/mute
            adapter._self_muted_groups["10001"] = GroupMuteState(
                group_id="10001", kind="self", muted_until=clock.now + 300
            )
            adapter._whole_muted_groups["10001"] = GroupMuteState(
                group_id="10001", kind="whole", muted_until=None
            )
            adapter._unmute_anchors.clear()
            r_del = await client.delete("/api/groups/10001/mute")
            assert r_del.status_code == 200
            del_data = await r_del.get_json()
            assert del_data["is_muted"] is False
            assert del_data["mute"] is None
            assert adapter.is_group_muted("10001") is False
            # Force-clear must NOT generate an unmute anchor
            assert adapter.consume_unmute_anchor("10001") is None
    finally:
        await db.close()

    # No adapter -> 503
    app_no_adapter = create_webui_app(WebUIConfig(), config_path=cfg_path, adapter=None)
    async with app_no_adapter.test_app() as test_app_na:
        client_no_adapter = test_app_na.test_client()
        r503_rec = await client_no_adapter.post("/api/groups/10001/mute/recheck")
        assert r503_rec.status_code == 503
        r503_del = await client_no_adapter.delete("/api/groups/10001/mute")
        assert r503_del.status_code == 503


# P1-1 regression: missing/empty whole-ban fields in get_group_info preserve whole mute
async def test_sync_group_mute_preserves_whole_when_group_info_lacks_mute_fields(
    store: MessageStore,
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    adapter, _rec, _ = _make_adapter(
        store,
        wall_clock=clock,
        action_responses={
            "get_group_member_info": {"role": "member", "shut_up_timestamp": 0},
            "get_group_info": {},
        },
    )
    adapter._last_self_id = "99999"
    existing_whole = GroupMuteState(
        group_id="10001",
        kind="whole",
        muted_until=None,
        muted_at=clock.now,
        source="event",
    )
    adapter._whole_muted_groups["10001"] = existing_whole

    # Empty dict {} -> treated as unknown, preserves existing whole mute
    res_empty = await adapter.sync_group_mute(
        "10001", self_id="99999", on_send_failure=False
    )
    assert res_empty is existing_whole
    assert adapter.is_group_muted("10001") is True

    # Standard OneBot group_info without whole-ban fields -> preserves existing whole
    adapter.bot.call_action._responses["get_group_info"] = {  # type: ignore[attr-defined]
        "group_id": 10001,
        "group_name": "测试群",
        "member_count": 10,
    }
    res_no_fields = await adapter.sync_group_mute(
        "10001", self_id="99999", on_send_failure=False
    )
    assert res_no_fields is existing_whole
    assert adapter.is_group_muted("10001") is True

    # Explicit group_all_shut=0 -> clears whole mute
    adapter.bot.call_action._responses["get_group_info"] = {  # type: ignore[attr-defined]
        "group_id": 10001,
        "group_all_shut": 0,
    }
    res_cleared = await adapter.sync_group_mute(
        "10001", self_id="99999", on_send_failure=False
    )
    assert res_cleared is None
    assert adapter.is_group_muted("10001") is False


# P1-2 regression: mark_mute_sync_due() during bounded probe is not swallowed
async def test_run_mute_sync_tick_does_not_swallow_mid_probe_sync_due(
    store: MessageStore,
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    entered_probe = asyncio.Event()
    release_probe = asyncio.Event()

    async def slow_member_info(_params: dict[str, Any]) -> dict[str, Any]:
        entered_probe.set()
        await release_probe.wait()
        return {"role": "member", "shut_up_timestamp": 0}

    adapter, _rec, _ = _make_adapter(
        store,
        wall_clock=clock,
        action_responses={
            "get_group_list": [{"group_id": 10001, "group_name": "群A"}],
            "get_group_member_info": slow_member_info,
            "get_group_info": {"group_all_shut": 0},
        },
    )
    adapter._last_self_id = "99999"
    adapter._bot._wsr_api_clients = {"99999": object()}  # type: ignore[attr-defined]
    adapter.mark_mute_sync_due()

    tick_task = asyncio.create_task(adapter.run_mute_sync_tick())
    await entered_probe.wait()
    # Flag was already cleared before bounded probe, so a hot-reload / reconnect
    # occurring mid-probe sets it back to True and survives after tick finishes.
    assert adapter._mute_sync_due is False
    adapter.mark_mute_sync_due()
    release_probe.set()
    await tick_task

    assert adapter._mute_sync_due is True
