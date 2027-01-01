"""Tests for PR #146: Anthropic Prompt Cache TTL (5m/1h) & cache_creation_tokens."""

from __future__ import annotations

import gzip
import json
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import ValidationError

from spectra.anthropic_messages import (
    build_anthropic_request,
    parse_anthropic_usage,
)
from spectra.config import (
    HOT_RELOAD_LLM_FIELDS,
    AppConfig,
    LLMConfig,
    ModelPresetConfig,
    WebUIConfig,
    config_change_requires_restart,
    load_config,
    save_config,
)
from spectra.db import Database
from spectra.llm import LLMClient, LLMClientPool, ToolSpec, _llm_config_signature
from spectra.model_calls import ModelCallStore
from spectra.model_transport import (
    ModelCallEvent,
    ModelHttpTransport,
    parse_token_usage,
)
from spectra.model_transport import (
    TokenUsage as TransportTokenUsage,
)
from spectra.usage import UsageRecord, UsageStore
from spectra.webui import create_webui_app

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_EXAMPLE = _REPO_ROOT / "config.example.json"
_WEBUI_JS = _REPO_ROOT / "spectra" / "static" / "webui.js"
_WEBUI_HTML = _REPO_ROOT / "spectra" / "static" / "webui.html"


# ---------------------------------------------------------------------------
# 1. Config, inheritance, hot-reload & LLMClientPool signature isolation
# ---------------------------------------------------------------------------


def test_config_prompt_cache_ttl_defaults_inheritance_and_hot_reload() -> None:
    cfg = LLMConfig()
    assert cfg.prompt_cache_ttl == "5m"
    assert ModelPresetConfig().prompt_cache_ttl == ""

    # config.example.json stays in sync with default "5m"
    example_data = json.loads(_CONFIG_EXAMPLE.read_text(encoding="utf-8"))
    assert example_data["llm"]["prompt_cache_ttl"] == "5m"

    # Validation rejects invalid TTL values
    with pytest.raises(ValidationError):
        LLMConfig.model_validate({"prompt_cache_ttl": "2h"})
    with pytest.raises(ValidationError):
        ModelPresetConfig.model_validate({"prompt_cache_ttl": "30m"})

    # Inheritance & override resolution
    global_5m = LLMConfig(
        api_format="anthropic",
        prompt_cache_ttl="5m",
        presets={
            "inherit": ModelPresetConfig(model="claude-sonnet-5-6"),
            "long-ttl": ModelPresetConfig(
                model="claude-sonnet-5-6",
                prompt_cache_ttl="1h",
            ),
        },
    )
    _, r_inherit = global_5m.resolve_preset_by_id("inherit")
    _, r_long = global_5m.resolve_preset_by_id("long-ttl")
    assert r_inherit.prompt_cache_ttl == "5m"
    assert r_long.prompt_cache_ttl == "1h"

    global_1h = LLMConfig(
        api_format="anthropic",
        prompt_cache_ttl="1h",
        presets={
            "inherit": ModelPresetConfig(model="claude-sonnet-5-6"),
            "short-ttl": ModelPresetConfig(
                model="claude-sonnet-5-6",
                prompt_cache_ttl="5m",
            ),
        },
    )
    _, r_inh_1h = global_1h.resolve_preset_by_id("inherit")
    _, r_short = global_1h.resolve_preset_by_id("short-ttl")
    assert r_inh_1h.prompt_cache_ttl == "1h"
    assert r_short.prompt_cache_ttl == "5m"

    # Hot-reload without restart
    assert "prompt_cache_ttl" in HOT_RELOAD_LLM_FIELDS
    before = AppConfig()
    after_global = AppConfig.model_validate({"llm": {"prompt_cache_ttl": "1h"}})
    assert config_change_requires_restart(before, after_global) is False
    after_preset = AppConfig.model_validate(
        {
            "llm": {
                "presets": {
                    "claude": {
                        "api_format": "anthropic",
                        "model": "claude-sonnet-5-6",
                        "prompt_cache_ttl": "1h",
                    }
                }
            }
        }
    )
    assert config_change_requires_restart(before, after_preset) is False


@pytest.mark.asyncio
async def test_llm_client_pool_isolates_and_hot_reloads_prompt_cache_ttl() -> None:
    cfg_5m = LLMConfig(api_format="anthropic", prompt_cache_ttl="5m", api_key="sk-k")
    cfg_1h = LLMConfig(api_format="anthropic", prompt_cache_ttl="1h", api_key="sk-k")
    assert _llm_config_signature(cfg_5m) != _llm_config_signature(cfg_1h)

    created: list[MagicMock] = []

    def _factory(cfg: LLMConfig) -> Any:
        c = MagicMock()
        c.config = cfg
        c.close = AsyncMock()
        created.append(c)
        return c

    base_client = MagicMock()
    base_client.config = cfg_5m
    base_client.close = AsyncMock()

    initial = LLMConfig(
        api_key="sk-k",
        api_format="anthropic",
        prompt_cache_ttl="5m",
        presets={
            "claude": ModelPresetConfig(
                model="claude-sonnet-5-6",
                prompt_cache_ttl="5m",
            )
        },
        session_preset_overrides={"group:100": "claude"},
    )
    pool = LLMClientPool(initial, base_client=base_client, client_factory=_factory)
    _, client_a = pool.resolve("group:100")
    assert client_a.config.prompt_cache_ttl == "5m"
    assert len(created) == 1

    # Hot-switch preset TTL from 5m -> 1h: old client closed, new client created
    updated = initial.model_copy(
        update={
            "presets": {
                "claude": ModelPresetConfig(
                    model="claude-sonnet-5-6",
                    prompt_cache_ttl="1h",
                )
            }
        }
    )
    await pool.update_config(updated)
    client_a.close.assert_awaited_once()

    _, client_b = pool.resolve("group:100")
    assert client_b is not client_a
    assert client_b.config.prompt_cache_ttl == "1h"
    assert len(created) == 2
    await pool.close()


# ---------------------------------------------------------------------------
# 2. Anthropic wire payload (5m vs 1h) & usage parsing
# ---------------------------------------------------------------------------


def test_build_anthropic_request_prompt_cache_ttl_normal_and_tool_loop() -> None:
    normal_msgs = [
        {"role": "system", "content": "Persona prompt"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "current turn"},
    ]

    # Default / "5m" / "" -> {"type": "ephemeral"} without "ttl"
    for ttl in ("5m", "", "  5M  "):
        payload = build_anthropic_request(
            model="claude-sonnet-5-6",
            messages=normal_msgs,
            prompt_cache=True,
            prompt_cache_ttl=ttl,
        )
        assert payload["system"][-1]["cache_control"] == {"type": "ephemeral"}
        assert payload["messages"][1]["content"][-1]["cache_control"] == {
            "type": "ephemeral"
        }
        assert "cache_control" not in payload["messages"][2]["content"][-1]

    # "1h" -> {"type": "ephemeral", "ttl": "1h"} on BOTH breakpoints
    payload_1h = build_anthropic_request(
        model="claude-sonnet-5-6",
        messages=normal_msgs,
        prompt_cache=True,
        prompt_cache_ttl="1h",
    )
    assert payload_1h["system"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }
    assert payload_1h["messages"][1]["content"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }
    assert "cache_control" not in payload_1h["messages"][2]["content"][-1]

    # Tool-loop turn: breakpoint on system[-1] and last tool_result
    tool = ToolSpec(
        name="lookup",
        description="lookup info",
        parameters={"type": "object", "properties": {"q": {"type": "string"}}},
        handler=lambda q="": q,
    )
    tool_msgs = [
        {"role": "system", "content": "Persona prompt"},
        {"role": "user", "content": "check weather"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"q":"bj"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "sunny"},
    ]
    tool_payload_1h = build_anthropic_request(
        model="claude-sonnet-5-6",
        messages=tool_msgs,
        tools=[tool],
        prompt_cache=True,
        prompt_cache_ttl="1h",
    )
    assert tool_payload_1h["system"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }
    assert tool_payload_1h["messages"][-1]["content"][0]["type"] == "tool_result"
    assert tool_payload_1h["messages"][-1]["content"][0]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }

    # prompt_cache=False emits no cache_control even if ttl="1h"
    disabled = build_anthropic_request(
        model="claude-sonnet-5-6",
        messages=normal_msgs,
        prompt_cache=False,
        prompt_cache_ttl="1h",
    )
    assert "cache_control" not in disabled["system"][-1]
    assert "cache_control" not in disabled["messages"][1]["content"][-1]


def test_parse_anthropic_usage_cache_creation_and_inclusive_input() -> None:
    assert TransportTokenUsage().cache_creation_tokens == 0

    raw = {
        "usage": {
            "input_tokens": 120,
            "cache_creation_input_tokens": 3123,
            "cache_read_input_tokens": 4000,
            "output_tokens": 88,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 0,
                "ephemeral_1h_input_tokens": 3123,
            },
            "output_tokens_details": {"thinking_tokens": 15},
        }
    }
    usage = parse_anthropic_usage(raw)
    assert usage.input_tokens == 120 + 3123 + 4000
    assert usage.cached_tokens == 4000
    assert usage.cache_creation_tokens == 3123
    assert usage.output_tokens == 88
    assert usage.reasoning_tokens == 15
    assert usage.total_tokens == 120 + 3123 + 4000 + 88

    # Missing / invalid values default to 0
    bad = parse_anthropic_usage(
        {"usage": {"input_tokens": 10, "cache_creation_input_tokens": -5}}
    )
    assert bad.cache_creation_tokens == 0
    assert bad.input_tokens == 10

    # Generic parse_token_usage also extracts cache_creation_input_tokens
    generic = parse_token_usage(
        {
            "input_tokens": 500,
            "cached_tokens": 100,
            "cache_creation_input_tokens": 250,
            "output_tokens": 40,
        }
    )
    assert generic.cache_creation_tokens == 250


@pytest.mark.asyncio
async def test_llm_client_anthropic_forwards_ttl_and_emits_cache_creation_usage() -> (
    None
):
    sent_payloads: list[dict[str, Any]] = []
    recorded_usage: list[UsageRecord] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_payloads.append(body)
        if len(sent_payloads) == 1:
            # Trigger thinking-strip fallback once to verify fallback also preserves TTL
            return httpx.Response(
                400,
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "message": "thinking unsupported",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-6",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 50,
                    "cache_creation_input_tokens": 3123,
                    "cache_read_input_tokens": 1000,
                    "output_tokens": 20,
                },
            },
        )

    transport = ModelHttpTransport(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    )
    cfg = LLMConfig(
        base_url="https://micu.example/v1",
        api_format="anthropic",
        api_key="sk-test",
        model="claude-sonnet-5-6",
        default_effort="low",
        prompt_cache=True,
        prompt_cache_ttl="1h",
        max_retries=1,
    )
    client = LLMClient(
        cfg,
        http_transport=transport,
        usage_callback=lambda rec: recorded_usage.append(rec),
    )
    resp = await client.complete(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
        ],
        scene="chat_reply",
    )
    await client.close()
    await transport.aclose()

    assert len(sent_payloads) == 2
    for p in sent_payloads:
        assert p["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert p["messages"][1]["content"][-1]["cache_control"] == {
            "type": "ephemeral",
            "ttl": "1h",
        }
    assert resp.usage.total_input == 50 + 3123 + 1000
    assert resp.usage.input_cached == 1000
    assert resp.usage.cache_creation == 3123
    assert len(recorded_usage) == 1
    assert recorded_usage[0].input_tokens == 4173
    assert recorded_usage[0].cached_tokens == 1000
    assert recorded_usage[0].cache_creation_tokens == 3123


# ---------------------------------------------------------------------------
# 3. SQLite migrations & read-only legacy DB graceful degradation
# ---------------------------------------------------------------------------


def _create_legacy_model_calls_db(db_path: Path) -> None:
    """Create a pre-PR146 model_calls SQLite DB without cache_creation_tokens."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE model_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT, session_key TEXT,
            scene TEXT NOT NULL, role_label TEXT NOT NULL, protocol TEXT NOT NULL,
            provider_host TEXT NOT NULL DEFAULT '',
            endpoint_path TEXT NOT NULL DEFAULT '',
            model TEXT NOT NULL DEFAULT '', status TEXT NOT NULL, http_status INTEGER,
            started_at REAL NOT NULL, latency_ms REAL NOT NULL DEFAULT 0.0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            cached_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            reasoning_tokens INTEGER NOT NULL DEFAULT 0,
            error_code TEXT NOT NULL DEFAULT '', payload_gz BLOB NOT NULL
        );
        """
    )
    payload_gz = gzip.compress(
        json.dumps({"request": {"model": "old"}, "response": None}).encode("utf-8")
    )
    conn.execute(
        """
        INSERT INTO model_calls (
            id, trace_id, session_key, scene, role_label, protocol,
            provider_host, endpoint_path, model, status, http_status,
            started_at, latency_ms, input_tokens, cached_tokens,
            output_tokens, reasoning_tokens, error_code, payload_gz
        ) VALUES (1, 'tr_old', 'group:1', 'chat_reply', 'chat_reply',
            'anthropic_messages', 'api.example', '/v1/messages',
            'claude-old', 'ok', 200, 1700000000.0, 120.5, 500, 200, 40, 0, '', ?)
        """,
        (sqlite3.Binary(payload_gz),),
    )
    conn.commit()
    conn.close()


def test_model_call_store_readonly_legacy_db_and_writable_migration(
    tmp_path: Path,
) -> None:
    legacy_db = tmp_path / "legacy_ro.db"
    _create_legacy_model_calls_db(legacy_db)

    # 1. Read-only + immutable open on legacy DB must NOT fail and default to 0
    ro_store = ModelCallStore(legacy_db, read_only=True, immutable=True)
    listed = ro_store.list_calls(limit=10)
    assert len(listed) == 1
    assert listed[0]["id"] == 1
    assert listed[0]["cache_creation_tokens"] == 0

    detail = ro_store.get_call_detail(1)
    assert detail is not None
    assert detail["cache_creation_tokens"] == 0

    by_trace = ro_store.get_calls_by_trace_id("tr_old")
    assert len(by_trace) == 1
    assert by_trace[0]["cache_creation_tokens"] == 0

    badges = ro_store.get_badges_by_trace_ids(["tr_old"])
    assert badges["tr_old"][0]["cache_creation_tokens"] == 0
    ro_store.close()

    # Verify schema was NOT mutated in read-only mode
    conn = sqlite3.connect(str(legacy_db))
    cols = {r[1] for r in conn.execute("PRAGMA table_info(model_calls)").fetchall()}
    conn.close()
    assert "cache_creation_tokens" not in cols

    # 2. Writable open idempotently migrates legacy DB and persists new values
    rw_store = ModelCallStore(legacy_db)
    ev = ModelCallEvent(
        scene="chat_reply",
        role_label="chat_reply",
        protocol="anthropic_messages",
        provider_host="micu.example",
        endpoint_path="/v1/messages",
        model="claude-sonnet-5-6",
        status="ok",
        http_status=200,
        started_at=time.time(),
        latency_ms=345.0,
        usage=TransportTokenUsage(
            input_tokens=4123,
            cached_tokens=800,
            output_tokens=100,
            reasoning_tokens=0,
            total_tokens=4223,
            cache_creation_tokens=3123,
        ),
        request_payload={"model": "claude-sonnet-5-6"},
        response_payload={"id": "msg_2"},
        reasoning_content="",
        output_text="hi",
        error_code="",
        error_body="",
        trace_id="tr_new",
        session_key="group:1",
    )
    new_id = rw_store.record(ev)
    assert new_id is not None
    assert rw_store.flush() is True

    new_detail = rw_store.get_call_detail(new_id)
    assert new_detail is not None
    assert new_detail["cache_creation_tokens"] == 3123
    old_detail = rw_store.get_call_detail(1)
    assert old_detail is not None
    assert old_detail["cache_creation_tokens"] == 0
    rw_store.close()


@pytest.mark.asyncio
async def test_usage_store_migration_and_legacy_v3_readonly_compat(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "usage_legacy.db"
    now_ts = 1770000000.0
    hour_bucket = (int(now_ts) // 3600) * 3600

    # Create a v3 model_usage_hourly table WITHOUT cache_creation_tokens
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE _migrations (module TEXT PRIMARY KEY, version INTEGER NOT NULL);
        INSERT INTO _migrations (module, version) VALUES ('model_usage_hourly', 3);
        CREATE TABLE model_usage_hourly (
            hour_bucket INTEGER NOT NULL,
            kind TEXT NOT NULL,
            scene TEXT NOT NULL,
            model TEXT NOT NULL,
            persona_id TEXT NOT NULL DEFAULT '',
            session_key TEXT NOT NULL DEFAULT '',
            request_count INTEGER NOT NULL DEFAULT 0,
            error_count INTEGER NOT NULL DEFAULT 0,
            local_cache_hits INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            cached_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            reasoning_tokens INTEGER NOT NULL DEFAULT 0,
            total_latency_ms REAL NOT NULL DEFAULT 0.0,
            updated_at REAL NOT NULL,
            PRIMARY KEY (hour_bucket, kind, scene, model, persona_id, session_key)
        );
        """
    )
    conn.execute(
        """
        INSERT INTO model_usage_hourly (
            hour_bucket, kind, scene, model, persona_id, session_key,
            request_count, error_count, local_cache_hits,
            input_tokens, cached_tokens, output_tokens, reasoning_tokens,
            total_latency_ms, updated_at
        ) VALUES (?, 'llm', 'chat_reply', 'claude-old', '', 'group:1',
                  2, 0, 0, 1000, 400, 100, 0, 500.0, ?)
        """,
        (hour_bucket, now_ts),
    )
    conn.commit()
    conn.close()

    # 1. Querying legacy DB in true read-only immutable mode without init()
    db_ro = Database(db_path, read_only=True, immutable=True)
    await db_ro.connect()
    try:
        store_ro = UsageStore(db_ro)
        summary_legacy = await store_ro.query_summary(window="all", now=now_ts)
        assert summary_legacy["totals"]["input_tokens"] == 1000
        assert summary_legacy["totals"]["cached_tokens"] == 400
        assert summary_legacy["totals"]["cache_creation_tokens"] == 0
    finally:
        await db_ro.close()

    # 2. Running init() migrates v3 -> v4 idempotently and stores cache_creation_tokens
    db_rw = Database(db_path)
    await db_rw.connect()
    store_rw = UsageStore(db_rw)
    await store_rw.init()
    await store_rw.init()  # idempotent
    await store_rw.record(
        UsageRecord(
            kind="llm",
            scene="chat_reply",
            model="claude-sonnet-5-6",
            ok=True,
            input_tokens=4123,
            cached_tokens=800,
            cache_creation_tokens=3123,
            output_tokens=150,
            latency_ms=400.0,
            timestamp=now_ts,
            session_key="group:1",
        )
    )
    summary = await store_rw.query_summary(window="all", now=now_ts)
    assert summary["totals"]["cache_creation_tokens"] == 3123
    assert summary["totals"]["input_tokens"] == 5123
    by_model = {r["model"]: r for r in summary["by_model"]}
    assert by_model["claude-sonnet-5-6"]["cache_creation_tokens"] == 3123
    assert by_model["claude-old"]["cache_creation_tokens"] == 0
    assert any(p["cache_creation_tokens"] == 3123 for p in summary["series"])
    await db_rw.close()


# ---------------------------------------------------------------------------
# 4. WebUI preset CRUD, /api/usage, /api/model-calls & pure-DOM frontend checks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_webui_presets_crud_usage_and_model_calls_cache_ttl(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "bot.db"
    cfg = AppConfig(
        webui=WebUIConfig(enabled=True),
        llm=LLMConfig(
            base_url="https://micu.example/v1",
            api_format="anthropic",
            prompt_cache=True,
            prompt_cache_ttl="5m",
            api_key="sk-global",
            model="claude-sonnet-5-6",
        ),
    )
    cfg.db.path = db_path
    save_config(cfg, cfg_path)

    db = Database(db_path)
    await db.connect()
    usage_store = UsageStore(db)
    await usage_store.init()
    await usage_store.record(
        UsageRecord(
            kind="llm",
            scene="chat_reply",
            model="claude-sonnet-5-6",
            ok=True,
            input_tokens=4000,
            cached_tokens=500,
            cache_creation_tokens=3100,
            output_tokens=120,
            latency_ms=300.0,
        )
    )
    mc_store = ModelCallStore(db_path)
    call_id = mc_store.record(
        ModelCallEvent(
            scene="chat_reply",
            role_label="chat_reply",
            protocol="anthropic_messages",
            provider_host="micu.example",
            endpoint_path="/v1/messages",
            model="claude-sonnet-5-6",
            status="ok",
            http_status=200,
            started_at=time.time(),
            latency_ms=300.0,
            usage=TransportTokenUsage(
                input_tokens=4000,
                cached_tokens=500,
                output_tokens=120,
                reasoning_tokens=0,
                total_tokens=4120,
                cache_creation_tokens=3100,
            ),
            request_payload={"model": "claude-sonnet-5-6"},
            response_payload={"id": "msg_webui"},
            reasoning_content="",
            output_text="hello",
            error_code="",
            error_body="",
            trace_id="tr_webui",
            session_key="group:100",
        )
    )
    assert call_id is not None
    assert mc_store.flush() is True

    app = create_webui_app(
        webui_config=cfg.webui,
        config_path=cfg_path,
        usage_store=usage_store,
        model_call_store=mc_store,
    )
    try:
        async with app.test_app() as test_app:
            client = test_app.test_client()

            # 1. Preset CRUD with prompt_cache_ttl
            r_create = await client.post(
                "/api/model-presets",
                json={
                    "id": "claude-1h",
                    "name": "Claude 1H",
                    "api_format": "anthropic",
                    "prompt_cache_ttl": "1h",
                    "model": "claude-sonnet-5-6",
                },
            )
            assert r_create.status_code == 201
            created_data = await r_create.get_json()
            assert created_data["preset"]["prompt_cache_ttl"] == "1h"
            assert created_data["preset"]["effective_prompt_cache_ttl"] == "1h"
            assert created_data["preset"]["inherits_prompt_cache_ttl"] is False
            assert created_data["restart_required"] is False

            # Update preset to inherit global TTL ("")
            r_upd = await client.put(
                "/api/model-presets/claude-1h",
                json={
                    "name": "Claude Inherit",
                    "api_format": "anthropic",
                    "prompt_cache_ttl": "",
                    "model": "claude-sonnet-5-6",
                },
            )
            assert r_upd.status_code == 200
            upd_data = await r_upd.get_json()
            assert upd_data["preset"]["prompt_cache_ttl"] == ""
            assert upd_data["preset"]["effective_prompt_cache_ttl"] == "5m"
            assert upd_data["preset"]["inherits_prompt_cache_ttl"] is True

            # Invalid TTL rejected with 422
            r_bad = await client.put(
                "/api/model-presets/claude-1h",
                json={"prompt_cache_ttl": "24h"},
            )
            assert r_bad.status_code == 422

            # List presets exposes builtin prompt_cache_ttl
            r_list = await client.get("/api/model-presets")
            assert r_list.status_code == 200
            list_data = await r_list.get_json()
            assert list_data["builtin_default"]["prompt_cache_ttl"] == "5m"

            # Saved config persists cleanly
            reloaded = load_config(cfg_path)
            assert reloaded.llm.presets["claude-1h"].prompt_cache_ttl == ""

            # 2. /api/usage exposes cache_creation_tokens
            r_usage = await client.get("/api/usage?window=all")
            assert r_usage.status_code == 200
            usage_data = await r_usage.get_json()
            assert usage_data["totals"]["cache_creation_tokens"] == 3100

            # 3. /api/model-calls and /api/model-calls/<id> expose cache_creation_tokens
            r_mc = await client.get("/api/model-calls?limit=10")
            assert r_mc.status_code == 200
            mc_data = await r_mc.get_json()
            assert mc_data["calls"][0]["cache_creation_tokens"] == 3100

            r_mc_det = await client.get(f"/api/model-calls/{call_id}")
            assert r_mc_det.status_code == 200
            mc_det_data = await r_mc_det.get_json()
            assert mc_det_data["cache_creation_tokens"] == 3100
    finally:
        mc_store.close()
        await db.close()


def test_webui_html_and_js_prompt_cache_ttl_and_no_innerhtml() -> None:
    html = _WEBUI_HTML.read_text(encoding="utf-8")
    js = _WEBUI_JS.read_text(encoding="utf-8")

    assert 'id="mp-field-prompt-cache-ttl"' in html
    assert 'value="5m"' in html
    assert 'value="1h"' in html
    assert "innerHTML" not in js

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    webui_uri = json.dumps(_WEBUI_JS.as_uri())
    script = f"""
import {{ formatEnumLabel, formatModelPresetMetaRows }} from {webui_uri};
console.assert(formatEnumLabel("5m") === "5 分钟 (5m)", "5m label");
console.assert(formatEnumLabel("1h") === "1 小时 (1h)", "1h label");
const rows = formatModelPresetMetaRows({{
  model: "claude-sonnet-5-6",
  api_format: "anthropic",
  effective_api_format: "anthropic",
  inherits_api_format: false,
  prompt_cache_ttl: "1h",
  effective_prompt_cache_ttl: "1h",
  inherits_prompt_cache_ttl: false,
}});
const ttlRow = rows.find((r) => r[0] === "缓存 TTL");
if (!ttlRow || ttlRow[1] !== "1 小时 (1h)") {{
  throw new Error("Unexpected ttlRow: " + JSON.stringify(rows));
}}
const inheritRows = formatModelPresetMetaRows({{
  model: "claude-sonnet-5-6",
  api_format: "anthropic",
  effective_api_format: "anthropic",
  inherits_api_format: false,
  prompt_cache_ttl: "",
  effective_prompt_cache_ttl: "5m",
  inherits_prompt_cache_ttl: true,
}});
const inhRow = inheritRows.find((r) => r[0] === "缓存 TTL");
if (!inhRow || inhRow[1] !== "继承全局（5 分钟 (5m)）") {{
  throw new Error("Unexpected inhRow: " + JSON.stringify(inheritRows));
}}
console.log("OK");
"""
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "OK" in proc.stdout
