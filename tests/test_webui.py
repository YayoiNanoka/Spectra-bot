"""Unit and integration tests for the schema-driven Config WebUI."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from spectra.__main__ import (
    _load_webui_config_for_standalone,
    _run_bot,
    _run_webui_only,
    main,
)
from spectra.config import (
    AppConfig,
    StickerConfig,
    WebUIConfig,
    load_config,
    save_config,
)
from spectra.db import Database
from spectra.diary import DiaryStore
from spectra.embedding import EmbeddingResult, pack_normalized_vector
from spectra.log_system import RingBufferLogHandler
from spectra.memory import MemoryStore
from spectra.personas import PersonaStore
from spectra.stickers import StickerStore
from spectra.webui import WebUIServer, create_webui_app


async def test_static_assets_and_path_traversal_blocked(tmp_path: Path) -> None:
    app = create_webui_app(WebUIConfig(), config_path=tmp_path / "config.json")
    client = app.test_client()

    index_resp = await client.get("/")
    assert index_resp.status_code == 200
    assert "text/html" in index_resp.content_type
    assert index_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert index_resp.headers["X-Frame-Options"] == "DENY"
    html = await index_resp.get_data(as_text=True)
    assert '<html lang="zh-CN"' in html
    assert "Spectra-bot 配置台" in html
    assert 'id="prompt-modal"' in html
    assert 'id="app-rail"' in html
    assert 'id="mode-overview"' in html
    assert 'id="overview-view"' in html
    assert 'id="mode-personas"' in html
    assert 'id="personas-view"' in html
    assert 'id="persona-modal"' in html
    assert 'id="mode-stickers"' in html
    assert 'id="stickers-view"' in html
    assert 'id="sticker-modal"' in html
    assert 'id="mode-memories"' in html
    assert 'id="memories-view"' in html
    assert 'id="mode-settings"' in html
    assert 'id="settings-view"' in html
    assert 'id="nav-dirty-dot"' in html
    assert 'data-jump-settings="session"' in html
    assert 'data-jump-settings="stickers"' in html
    assert 'data-jump-settings="diary"' in html
    assert 'data-jump-settings="logging"' in html
    assert "人格预设管理" in html
    assert "表情包图库管理" in html
    assert "会话专属人格绑定" in html
    assert "/static/webui.js" in html
    assert "/static/webui.css" in html

    css_resp = await client.get("/static/webui.css")
    assert css_resp.status_code == 200
    assert "text/css" in css_resp.content_type

    js_resp = await client.get("/static/webui.js")
    assert js_resp.status_code == 200
    assert "javascript" in js_resp.content_type

    # Path traversal and unknown assets must be rejected cleanly with 404.
    for bad_path in (
        "/static/../config.py",
        "/static/..%2Fconfig.py",
        "/static/__init__.py",
        "/static/nonexistent.js",
    ):
        resp = await client.get(bad_path)
        assert resp.status_code == 404


async def test_meta_is_public_and_never_leaks_secrets(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    save_config(
        AppConfig(
            llm={"api_key": "sk-super-secret-llm"},
            webui={"auth_token": "tok-super-secret"},
        ),
        cfg_path,
    )
    app = create_webui_app(
        WebUIConfig(auth_token="tok-super-secret"),
        config_path=cfg_path,
        bot_running=True,
    )
    client = app.test_client()

    resp = await client.get("/api/meta")
    assert resp.status_code == 200
    assert resp.headers["Cache-Control"] == "no-store"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"

    body_text = await resp.get_data(as_text=True)
    assert "sk-super-secret-llm" not in body_text
    assert "tok-super-secret" not in body_text

    data = await resp.get_json()
    assert data == {
        "auth_required": True,
        "authenticated": False,
    }

    authed_resp = await client.get(
        "/api/meta",
        headers={"Authorization": "Bearer tok-super-secret"},
    )
    assert authed_resp.status_code == 200
    authed_text = await authed_resp.get_data(as_text=True)
    assert "sk-super-secret-llm" not in authed_text
    assert "tok-super-secret" not in authed_text
    authed_data = await authed_resp.get_json()
    assert authed_data == {
        "version": authed_data["version"],
        "config_path": str(cfg_path),
        "auth_required": True,
        "authenticated": True,
        "bot_running": True,
        "config_corrupted": False,
    }
    assert isinstance(authed_data["version"], str) and authed_data["version"]


async def test_auth_token_enforced_across_all_config_endpoints(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    token = "my-secret-webui-token"
    app = create_webui_app(WebUIConfig(auth_token=token), config_path=cfg_path)
    client = app.test_client()

    endpoints: list[tuple[str, str, dict[str, Any] | None]] = [
        ("GET", "/api/config/schema", None),
        ("GET", "/api/config/defaults", None),
        ("GET", "/api/config", None),
        ("POST", "/api/config/validate", AppConfig().model_dump(mode="json")),
        ("PUT", "/api/config", AppConfig().model_dump(mode="json")),
    ]

    for method, path, payload in endpoints:
        # Missing token -> 401
        resp = await client.open(path, method=method, json=payload)
        assert resp.status_code == 401
        assert resp.headers["WWW-Authenticate"] == "Bearer"
        assert resp.headers["Cache-Control"] == "no-store"

        # Wrong token -> 401
        resp_bad = await client.open(
            path,
            method=method,
            json=payload,
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert resp_bad.status_code == 401

        # Valid Authorization: Bearer -> 200
        resp_bearer = await client.open(
            path,
            method=method,
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp_bearer.status_code == 200

        # Valid X-Spectra-Token -> 200
        resp_header = await client.open(
            path,
            method=method,
            json=payload,
            headers={"X-Spectra-Token": token},
        )
        assert resp_header.status_code == 200


async def test_schema_defaults_and_missing_config_behavior(tmp_path: Path) -> None:
    cfg_path = tmp_path / "missing.json"
    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    client = app.test_client()

    schema_resp = await client.get("/api/config/schema")
    assert schema_resp.status_code == 200
    assert schema_resp.headers["Cache-Control"] == "private, no-cache"
    assert schema_resp.headers.get("ETag")
    schema = await schema_resp.get_json()
    assert schema == AppConfig.model_json_schema()
    assert "webui" in schema["properties"]
    assert schema["$defs"]["VisionConfig"]["properties"]["prompt"]["x_widget"] == (
        "textarea"
    )
    assert (
        schema["$defs"]["VisionConfig"]["properties"]["montage_prompt_note"][
            "x_collapsed"
        ]
        is True
    )
    assert schema["$defs"]["JevConfig"]["properties"]["prompts"]["x_collapsed"] is True
    assert (
        schema["$defs"]["MemoryConfig"]["properties"]["prompts"]["x_collapsed"] is True
    )
    assert "datetime_system_prompt" in schema["$defs"]["SessionConfig"]["properties"]

    defaults_resp = await client.get("/api/config/defaults")
    assert defaults_resp.status_code == 200
    assert defaults_resp.headers["Cache-Control"] == "private, no-cache"
    assert defaults_resp.headers.get("ETag")
    assert await defaults_resp.get_json() == AppConfig().model_dump(mode="json")

    cfg_resp = await client.get("/api/config")
    assert cfg_resp.status_code == 200
    assert cfg_resp.headers["Cache-Control"] == "no-store"
    body = await cfg_resp.get_json()
    assert body == {
        "exists": False,
        "valid": True,
        "config": AppConfig().model_dump(mode="json"),
        "errors": [],
    }
    assert not cfg_path.exists()


async def test_validate_and_put_config_round_trip_and_errors(tmp_path: Path) -> None:
    cfg_path = tmp_path / "nested" / "config.json"
    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    client = app.test_client()

    # Validate valid config without writing disk.
    updated = AppConfig(
        napcat={"bot_name": "SpectraStudio", "port": 6299},
        vision={
            "prompt": "自定义识图指令",
            "montage_prompt_note": "自定义动图拼图说明",
        },
        jev={
            "prompts": {
                "reply_instructions": "自定义插话指令",
                "rerank_instructions": "候选 {index}（保留 {raw}）",
            }
        },
        session={"datetime_system_prompt": False},
        memory={
            "prompts": {
                "group_consolidation_prompt": "自定义群聊记忆系统提示词",
                "private_consolidation_prompt": "自定义私聊记忆系统提示词",
            }
        },
        llm={"model": "gpt-5", "api_key": "sk-test-123"},
        webui={"port": 6205},
    ).model_dump(mode="json")

    val_resp = await client.post("/api/config/validate", json=updated)
    assert val_resp.status_code == 200
    assert val_resp.headers["Cache-Control"] == "no-store"
    val_body = await val_resp.get_json()
    assert val_body["valid"] is True
    assert val_body["normalized"]["napcat"]["bot_name"] == "SpectraStudio"
    assert not cfg_path.exists()

    # Validate invalid payload -> structured 422 with loc/msg/type and no secret echo.
    bad_payload = AppConfig().model_dump(mode="json")
    bad_payload["napcat"]["port"] = 70000
    bad_payload["session"]["window_keep_messages"] = 60
    bad_payload["session"]["window_max_messages"] = 60
    bad_payload["llm"]["api_key"] = "sk-do-not-echo-me"
    bad_payload["unknown_extra"] = 1

    bad_val_resp = await client.post("/api/config/validate", json=bad_payload)
    assert bad_val_resp.status_code == 422
    bad_text = await bad_val_resp.get_data(as_text=True)
    assert "sk-do-not-echo-me" not in bad_text
    bad_val_body = await bad_val_resp.get_json()
    assert bad_val_body["valid"] is False
    locs = [tuple(err["loc"]) for err in bad_val_body["errors"]]
    assert ("napcat", "port") in locs
    assert ("session",) in locs
    assert ("unknown_extra",) in locs
    for err in bad_val_body["errors"]:
        assert set(err.keys()) == {"loc", "msg", "type"}

    # PUT invalid payload -> 422 and does not create or overwrite disk file.
    bad_put_resp = await client.put("/api/config", json=bad_payload)
    assert bad_put_resp.status_code == 422
    assert bad_put_resp.headers["Cache-Control"] == "no-store"
    bad_put_body = await bad_put_resp.get_json()
    assert bad_put_body["saved"] is False
    assert not cfg_path.exists()

    # PUT valid payload -> atomic save + restart_required: true.
    put_resp = await client.put("/api/config", json=updated)
    assert put_resp.status_code == 200
    assert put_resp.headers["Cache-Control"] == "no-store"
    put_body = await put_resp.get_json()
    assert put_body["saved"] is True
    assert put_body["restart_required"] is True
    assert put_body["config"]["napcat"]["bot_name"] == "SpectraStudio"
    assert cfg_path.is_file()
    assert load_config(cfg_path).napcat.bot_name == "SpectraStudio"
    assert load_config(cfg_path).llm.model == "gpt-5"
    assert load_config(cfg_path).vision.montage_prompt_note == "自定义动图拼图说明"
    assert load_config(cfg_path).jev.prompts.reply_instructions == "自定义插话指令"
    assert load_config(cfg_path).session.datetime_system_prompt is False
    assert (
        load_config(cfg_path).memory.prompts.group_consolidation_prompt
        == "自定义群聊记忆系统提示词"
    )

    # Subsequent GET /api/config reflects persisted file with secrets masked.
    get_resp = await client.get("/api/config")
    assert get_resp.status_code == 200
    get_body = await get_resp.get_json()
    assert get_body["exists"] is True
    assert get_body["valid"] is True
    assert get_body["config"]["napcat"]["port"] == 6299
    assert get_body["config"]["llm"]["api_key"] != "sk-test-123"
    assert get_body["config"]["llm"]["api_key"] == "••••••••"


async def test_corrupted_config_recovery_responses(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    client = app.test_client()

    # 1. Invalid JSON syntax on disk
    cfg_path.write_text('{"llm": {"model": "gpt-4o",}', encoding="utf-8")
    resp = await client.get("/api/config")
    assert resp.status_code == 422
    body = await resp.get_json()
    assert body["exists"] is True
    assert body["valid"] is False
    assert body["error_type"] == "json_decode_error"
    assert body["raw_text"] == '{"llm": {"model": "gpt-4o",}'
    assert body["errors"][0]["type"] == "json_invalid"

    # 2. Valid JSON, invalid schema on disk
    cfg_path.write_text(
        json.dumps({"napcat": {"port": 99999}, "llm": {"api_key": "sk-secret"}}),
        encoding="utf-8",
    )
    resp2 = await client.get("/api/config")
    assert resp2.status_code == 422
    body2 = await resp2.get_json()
    assert body2["exists"] is True
    assert body2["valid"] is False
    assert body2["error_type"] == "validation_error"
    assert body2["raw_config"]["napcat"]["port"] == 99999
    assert any(err["loc"] == ["napcat", "port"] for err in body2["errors"])

    # 3. Invalid UTF-8 bytes on disk
    cfg_path.write_bytes(b"\xff\xfe\x00\x01")
    resp3 = await client.get("/api/config")
    assert resp3.status_code == 422
    body3 = await resp3.get_json()
    assert body3["error_type"] == "unicode_decode_error"


async def test_request_body_validation_media_type_and_size_limit(
    tmp_path: Path,
) -> None:
    app = create_webui_app(
        WebUIConfig(),
        config_path=tmp_path / "config.json",
        max_body_bytes=256,
    )
    client = app.test_client()

    # Non-JSON Content-Type -> 415
    resp_text = await client.post(
        "/api/config/validate",
        data="hello",
        headers={"Content-Type": "text/plain"},
    )
    assert resp_text.status_code == 415

    # Malformed JSON -> 400
    resp_bad_json = await client.post(
        "/api/config/validate",
        data="{invalid",
        headers={"Content-Type": "application/json"},
    )
    assert resp_bad_json.status_code == 400

    # Non-object JSON -> 422
    resp_array = await client.post("/api/config/validate", json=[1, 2, 3])
    assert resp_array.status_code == 422

    # Oversized body -> 413
    oversized = json.dumps({"llm": {"model": "x" * 512}})
    resp_large = await client.put(
        "/api/config",
        data=oversized,
        headers={"Content-Type": "application/json"},
    )
    assert resp_large.status_code == 413


async def test_cross_origin_mutating_requests_rejected(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    client = app.test_client()
    payload = AppConfig().model_dump(mode="json")

    # Cross-origin POST / PUT and null Origin must be rejected with 403.
    for bad_origin in ("https://evil.example", "http://127.0.0.1:9999", "null"):
        resp_post = await client.post(
            "/api/config/validate",
            json=payload,
            headers={"Origin": bad_origin},
        )
        assert resp_post.status_code == 403

        resp_put = await client.put(
            "/api/config",
            json=payload,
            headers={"Origin": bad_origin},
        )
        assert resp_put.status_code == 403
        assert not cfg_path.exists()

    # Matching same-origin header succeeds.
    resp_ok = await client.put(
        "/api/config",
        json=payload,
        headers={"Origin": "http://localhost", "Host": "localhost"},
    )
    assert resp_ok.status_code == 200
    assert cfg_path.is_file()


async def test_webui_server_ephemeral_port_lifecycle_and_http_requests(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "live_config.json"
    server = WebUIServer(
        WebUIConfig(host="127.0.0.1", auth_token="live-token"),
        config_path=cfg_path,
        bot_running=False,
        port=0,
    )
    assert server.bound_port is None
    assert server.url is None

    async with server:
        assert server.is_running is True
        assert server.bound_host == "127.0.0.1"
        assert server.bound_port is not None and server.bound_port > 0
        assert server.url == f"http://127.0.0.1:{server.bound_port}"

        async with httpx.AsyncClient(base_url=server.url) as client:
            html_resp = await client.get("/")
            assert html_resp.status_code == 200
            assert "Spectra-bot 配置台" in html_resp.text

            meta_resp = await client.get("/api/meta")
            assert meta_resp.status_code == 200
            assert meta_resp.json() == {
                "auth_required": True,
                "authenticated": False,
            }

            unauth_resp = await client.get("/api/config")
            assert unauth_resp.status_code == 401

            headers = {"Authorization": "Bearer live-token"}
            auth_meta_resp = await client.get("/api/meta", headers=headers)
            assert auth_meta_resp.status_code == 200
            assert auth_meta_resp.json()["auth_required"] is True
            assert auth_meta_resp.json()["authenticated"] is True
            assert auth_meta_resp.json()["bot_running"] is False
            cfg_resp = await client.get("/api/config", headers=headers)
            assert cfg_resp.status_code == 200
            payload = cfg_resp.json()["config"]
            payload["napcat"]["bot_name"] = "LiveSavedBot"

            put_resp = await client.put("/api/config", json=payload, headers=headers)
            assert put_resp.status_code == 200
            assert put_resp.json()["saved"] is True
            assert load_config(cfg_path).napcat.bot_name == "LiveSavedBot"

    assert server.is_running is False
    # Idempotent close
    await server.close()
    # Closed server refuses restart
    with pytest.raises(RuntimeError, match="already been closed"):
        await server.start()


async def test_webui_non_loopback_empty_token_logs_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = WebUIServer(
        WebUIConfig(host="0.0.0.0", auth_token=""),
        config_path=tmp_path / "config.json",
        port=0,
    )
    with caplog.at_level(logging.WARNING, logger="spectra.webui"):
        async with server:
            assert server.bound_port is not None and server.bound_port > 0

    assert any(
        "non-loopback" in record.getMessage() and "auth_token" in record.getMessage()
        for record in caplog.records
    )


def test_standalone_webui_config_recovery_preserves_valid_webui_section(
    tmp_path: Path,
) -> None:
    # Missing file -> defaults
    assert _load_webui_config_for_standalone(tmp_path / "missing.json") == WebUIConfig()

    # Broken other section, valid webui section -> preserves auth_token/port
    partial_path = tmp_path / "partial.json"
    partial_path.write_text(
        json.dumps(
            {
                "napcat": {"port": 999999},
                "webui": {"host": "127.0.0.1", "port": 6211, "auth_token": "keep-me"},
            }
        ),
        encoding="utf-8",
    )
    recovered = _load_webui_config_for_standalone(partial_path)
    assert recovered.port == 6211
    assert recovered.auth_token == "keep-me"

    # Unparseable JSON -> falls back to loopback defaults
    broken_path = tmp_path / "broken.json"
    broken_path.write_text("{broken json", encoding="utf-8")
    assert _load_webui_config_for_standalone(broken_path) == WebUIConfig()


async def test_cli_webui_only_mode_runs_and_shuts_down(tmp_path: Path) -> None:
    cfg_path = tmp_path / "standalone.json"
    ready = asyncio.Event()
    holder: dict[str, WebUIServer] = {}

    def on_ready(server: WebUIServer) -> None:
        holder["server"] = server
        ready.set()

    task = asyncio.create_task(
        _run_webui_only(cfg_path, host="127.0.0.1", port=0, ready_callback=on_ready)
    )
    try:
        async with asyncio.timeout(5.0):
            await ready.wait()
        server = holder["server"]
        assert server.url is not None
        async with httpx.AsyncClient(base_url=server.url) as client:
            resp = await client.get("/api/meta")
            assert resp.status_code == 200
            assert resp.json()["bot_running"] is False
            assert resp.json()["config_path"] == str(cfg_path)
        server.request_shutdown()
        async with asyncio.timeout(5.0):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def test_main_dispatches_webui_only_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = tmp_path / "config.json"
    called_with: list[tuple[Path, Any]] = []

    async def fake_run_webui_only(path: Path, *, log_buffer: Any = None) -> None:
        called_with.append((path, log_buffer))

    monkeypatch.setattr("spectra.__main__._run_webui_only", fake_run_webui_only)
    rc = main(["--webui-only", "--config", str(cfg_path)])
    assert rc == 0
    assert len(called_with) == 1
    assert called_with[0][0] == cfg_path
    assert isinstance(called_with[0][1], RingBufferLogHandler)


async def test_run_bot_starts_and_closes_webui_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = tmp_path / "config.json"
    save_config(AppConfig(webui={"enabled": True, "host": "127.0.0.1"}), cfg_path)

    events: list[str] = []

    sentinel_persona_store = object()
    sentinel_sticker_store = object()
    sentinel_diary_store = object()
    sentinel_diary_manager = object()
    sentinel_memory_store = object()
    sentinel_message_store = object()
    sentinel_session_store = object()
    sentinel_trace_payload_store = object()
    sentinel_usage_store = object()
    sentinel_adapter = object()
    sentinel_napcat_webui = object()
    sentinel_owner_channel = object()

    class FakeBot:
        def __init__(self, config: AppConfig) -> None:
            self.config = config
            self._stop = asyncio.Event()
            self.persona_store: Any = None
            self.sticker_store: Any = None
            self.diary_store: Any = None
            self.diary_manager: Any = None
            self.memory_store: Any = None
            self.message_store: Any = None
            self.session_store: Any = None
            self.trace_payload_store: Any = None
            self.usage_store: Any = None
            self.started_at: float | None = None
            self.adapter: Any = None
            self.napcat_webui: Any = None

        async def start(self) -> None:
            events.append("bot_start")
            self.persona_store = sentinel_persona_store
            self.sticker_store = sentinel_sticker_store
            self.diary_store = sentinel_diary_store
            self.diary_manager = sentinel_diary_manager
            self.memory_store = sentinel_memory_store
            self.message_store = sentinel_message_store
            self.session_store = sentinel_session_store
            self.trace_payload_store = sentinel_trace_payload_store
            self.usage_store = sentinel_usage_store
            self.started_at = 1000.0
            self.adapter = sentinel_adapter
            self.napcat_webui = sentinel_napcat_webui
            self.owner_channel = sentinel_owner_channel

        def get_uptime_seconds(self) -> float | None:
            return 12.5

        async def apply_hot_config(self, new_config: AppConfig) -> None:
            self.config = new_config

        def request_shutdown(self) -> None:
            events.append("bot_shutdown")
            self._stop.set()

        async def run(self) -> None:
            events.append("bot_run")
            await asyncio.sleep(0)

        async def close(self) -> None:
            events.append("bot_close")

    class FakeWebUIServer:
        def __init__(
            self,
            config: WebUIConfig,
            *,
            config_path: Path,
            bot_running: bool,
            persona_store: Any = None,
            sticker_store: Any = None,
            diary_store: Any = None,
            diary_manager: Any = None,
            memory_store: Any = None,
            message_store: Any = None,
            session_store: Any = None,
            trace_payload_store: Any = None,
            model_call_store: Any = None,
            usage_store: Any = None,
            character_kb: Any = None,
            kb_store: Any = None,
            wd_tagger: Any = None,
            character_detective: Any = None,
            uptime_provider: Any = None,
            adapter: Any = None,
            napcat_webui: Any = None,
            owner_channel: Any = None,
            log_buffer: Any = None,
            on_config_saved: Any = None,
            llm_client_getter: Any = None,
            captioner_getter: Any = None,
        ) -> None:
            assert bot_running is True
            assert config_path == cfg_path
            assert persona_store is sentinel_persona_store
            assert sticker_store is sentinel_sticker_store
            assert diary_store is sentinel_diary_store
            assert diary_manager is sentinel_diary_manager
            assert memory_store is sentinel_memory_store
            assert message_store is sentinel_message_store
            assert session_store is sentinel_session_store
            assert trace_payload_store is sentinel_trace_payload_store
            assert usage_store is sentinel_usage_store
            assert callable(uptime_provider)
            assert uptime_provider() == (1000.0, 12.5)
            assert adapter is sentinel_adapter
            assert napcat_webui is sentinel_napcat_webui
            assert owner_channel is sentinel_owner_channel
            assert callable(on_config_saved)
            assert callable(llm_client_getter)
            assert callable(captioner_getter)
            self._stop = asyncio.Event()

        async def start(self) -> None:
            events.append("webui_start")

        def request_shutdown(self) -> None:
            events.append("webui_shutdown")
            self._stop.set()

        async def wait(self) -> None:
            await self._stop.wait()

        async def close(self) -> None:
            events.append("webui_close")

    monkeypatch.setattr("spectra.__main__.SpectraBot", FakeBot)
    monkeypatch.setattr("spectra.__main__.WebUIServer", FakeWebUIServer)

    await _run_bot(cfg_path)
    assert events == [
        "bot_start",
        "webui_start",
        "bot_run",
        "webui_shutdown",
        "webui_close",
        "bot_close",
    ]

    # When webui.enabled is False, WebUIServer must NOT be constructed.
    events.clear()
    save_config(AppConfig(webui={"enabled": False}), cfg_path)

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("WebUIServer should not be created when disabled")

    monkeypatch.setattr("spectra.__main__.WebUIServer", fail_if_called)
    await _run_bot(cfg_path)
    assert events == ["bot_run", "bot_close"]


async def test_non_rfc8259_nan_and_infinity_rejected_everywhere(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    client = app.test_client()

    # 1. Request payloads containing bare Infinity / NaN / -Infinity -> 400
    for bad_body in (
        '{"vision": {"timeout_sec": Infinity}}',
        '{"vision": {"timeout_sec": NaN}}',
        '{"llm": {"timeout_sec": -Infinity}}',
    ):
        resp_val = await client.post(
            "/api/config/validate",
            data=bad_body,
            headers={"Content-Type": "application/json"},
        )
        assert resp_val.status_code == 400

        resp_put = await client.put(
            "/api/config",
            data=bad_body,
            headers={"Content-Type": "application/json"},
        )
        assert resp_put.status_code == 400
        assert not cfg_path.exists()

    # 2. Disk config with bare Infinity / NaN -> 422 recovery (not 200 invalid JSON)
    cfg_path.write_text('{"vision": {"timeout_sec": Infinity}}', encoding="utf-8")
    get_resp = await client.get("/api/config")
    assert get_resp.status_code == 422
    body = await get_resp.get_json()
    assert body["valid"] is False
    assert body["error_type"] == "json_decode_error"
    assert body["raw_text"] == '{"vision": {"timeout_sec": Infinity}}'


async def test_auth_token_whitespace_normalized_and_warning_enforced(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg_path = tmp_path / "config.json"

    # Whitespace-padded token must not lock out trimmed bearer requests.
    app_padded = create_webui_app(
        WebUIConfig(auth_token="  padded-token  "),
        config_path=cfg_path,
    )
    client_padded = app_padded.test_client()
    assert (await client_padded.get("/api/config")).status_code == 401
    ok_resp = await client_padded.get(
        "/api/config",
        headers={"Authorization": "Bearer padded-token"},
    )
    assert ok_resp.status_code == 200

    # Whitespace-only token counts as empty: auth_required=False and non-loopback warns.
    app_blank = create_webui_app(
        WebUIConfig(auth_token="   "),
        config_path=cfg_path,
    )
    meta = await (await app_blank.test_client().get("/api/meta")).get_json()
    assert meta["auth_required"] is False

    server = WebUIServer(
        WebUIConfig(host="0.0.0.0", auth_token="   "),
        config_path=cfg_path,
        port=0,
    )
    with caplog.at_level(logging.WARNING, logger="spectra.webui"):
        async with server:
            assert server.bound_port is not None and server.bound_port > 0
    assert any("non-loopback" in rec.getMessage() for rec in caplog.records)


async def test_webui_server_concurrent_start_is_idempotent(tmp_path: Path) -> None:
    server = WebUIServer(
        WebUIConfig(host="127.0.0.1"),
        config_path=tmp_path / "config.json",
        port=0,
    )
    try:
        await asyncio.gather(server.start(), server.start())
        assert server.is_running is True
        assert server.bound_port is not None and server.bound_port > 0
    finally:
        await server.close()


@pytest.mark.skipif(shutil.which("node") is None, reason="node runtime not available")
def test_frontend_schema_nullable_widget_and_error_helpers_in_node() -> None:
    webui_js = (
        Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    )
    schema_json = json.dumps(AppConfig.model_json_schema())
    defaults_json = json.dumps(AppConfig().model_dump(mode="json"))

    script = f"""
import assert from "node:assert/strict";
import {{
  formatEnumLabel,
  localizeValidationError,
  unwrapSchema,
  valuesEqual,
  isTextareaField,
  getTextareaRows,
  isRenderedFieldPath,
  hasErrorsUnderPath,
  countCustomizedFields,
  countCustomizedEntries,
  SETTINGS_CATEGORY_GROUPS,
  groupSchemaSections,
  partitionSectionFields,
  fieldMatchesSearch,
  defaultValueForNonScalarNullable,
  parseNumberInput,
  parseListItemValue,
  serializeStringInput,
  serializeNullableEnumSelect,
  serializeNullableBoolSelect,
  validateKeyValueEntries,
  getEffectiveValue,
  collectRootAndUnknownErrors,
  collectUnmatchedSectionErrors,
  collectLeafFieldErrors,
  groupDialogsIntoPairs,
  flattenDialogPairs,
  validatePersonaDraft,
  serializePersonaExport,
  parsePersonaImportJson,
  formatBindingTimestamp,
}} from {json.dumps(webui_js.as_uri())};

const rootSchema = {schema_json};
const defaults = {defaults_json};

// 1. Nullable schema unwrapping & non-scalar fallback must never return null
const nullableObjSchema = {{
  anyOf: [
    {{ type: "object", properties: {{ a: {{ type: "integer", default: 3 }} }} }},
    {{ type: "null" }},
  ],
  default: null,
}};
const unwrappedObj = unwrapSchema(nullableObjSchema, rootSchema);
assert.equal(unwrappedObj.nullable, true);
assert.deepEqual(
  defaultValueForNonScalarNullable(unwrappedObj.schema, rootSchema),
  {{ a: 3 }},
);

const nullableArrSchema = {{
  anyOf: [{{ type: "array", items: {{ type: "string" }} }}, {{ type: "null" }}],
  default: null,
}};
const unwrappedArr = unwrapSchema(nullableArrSchema, rootSchema);
assert.deepEqual(
  defaultValueForNonScalarNullable(unwrappedArr.schema, rootSchema),
  [],
);

// 2. Scalar nullable serialization
assert.deepEqual(
  parseNumberInput("", "integer", {{ nullable: true }}),
  {{ ok: true, value: null }},
);
assert.equal(parseNumberInput("", "integer", {{ nullable: false }}).ok, false);
assert.equal(
  parseNumberInput("", "integer", {{ nullable: true, badInput: true }}).ok,
  false,
);
assert.equal(parseNumberInput("12.7", "integer", {{ nullable: false }}).ok, false);
assert.deepEqual(
  parseNumberInput("42", "integer", {{ nullable: true }}),
  {{ ok: true, value: 42 }},
);
assert.deepEqual(
  parseNumberInput("1.5", "number", {{ nullable: true }}),
  {{ ok: true, value: 1.5 }},
);
assert.equal(parseListItemValue("abc", "integer").ok, false);
assert.equal(parseListItemValue("1.5", "integer").ok, false);
assert.deepEqual(parseListItemValue("7", "integer"), {{ ok: true, value: 7 }});

assert.equal(serializeStringInput("", true), null);
assert.equal(serializeStringInput("", false), "");
assert.equal(serializeStringInput("hi", true), "hi");

assert.equal(serializeNullableEnumSelect(0, ["low", "high"]), null);
assert.equal(serializeNullableEnumSelect(1, ["low", "high"]), "low");
assert.equal(serializeNullableEnumSelect(2, ["low", "high"]), "high");

assert.equal(serializeNullableBoolSelect(""), null);
assert.equal(serializeNullableBoolSelect("true"), true);
assert.equal(serializeNullableBoolSelect("false"), false);

// 3. Key-Value validation catches blank keys with values & duplicates
assert.equal(validateKeyValueEntries([{{ key: "", value: "secret" }}]).ok, false);
const dupEntries = [
  {{ key: "X-A", value: "1" }},
  {{ key: "X-A", value: "2" }},
];
assert.equal(validateKeyValueEntries(dupEntries).ok, false);
assert.deepEqual(
  validateKeyValueEntries([
    {{ key: "", value: "" }},
    {{ key: "X-A", value: "1" }},
  ]),
  {{ ok: true, value: {{ "X-A": "1" }} }},
);

// 4. Partial draftConfig falls back to defaults while preserving explicit null
const partialDraft = {{
  napcat: {{ port: 99999 }},
  custom: {{ nullable_field: null }},
}};
assert.equal(
  getEffectiveValue(partialDraft, defaults, ["vision", "enabled"], {{}}),
  true,
);
assert.equal(
  getEffectiveValue(partialDraft, defaults, ["gate", "proactive_mode"], {{}}),
  "on",
);
assert.equal(
  getEffectiveValue(
    partialDraft,
    defaults,
    ["custom", "nullable_field"],
    {{ default: "x" }},
  ),
  null,
);

// 5. All Pydantic loc error shapes stay visible
const errorsByPath = new Map([
  ["unknown_extra", ["Extra inputs are not permitted"]],
  ["llm.typo_field", ["Extra inputs are not permitted"]],
  ["access.admin_users.0", ["Input should be a valid string"]],
  ["llm.custom_headers.X-Bad", ["Invalid header value"]],
]);
const rootMsgs = collectRootAndUnknownErrors(errorsByPath, rootSchema);
assert.equal(rootMsgs.length, 1);
assert.match(rootMsgs[0], /unknown_extra/);

const llmSection = unwrapSchema(rootSchema.properties.llm, rootSchema).schema;
const unmatchedLlm = collectUnmatchedSectionErrors(
  "llm",
  llmSection,
  rootSchema,
  errorsByPath,
);
assert.equal(unmatchedLlm.length, 1);
assert.match(unmatchedLlm[0], /llm\\.typo_field/);

const arrayLeaf = collectLeafFieldErrors(
  "access.admin_users",
  errorsByPath,
  new Map(),
  true,
);
assert.equal(arrayLeaf.length, 1);
assert.match(arrayLeaf[0], /\\[0\\]/);

const mapLeaf = collectLeafFieldErrors(
  "llm.custom_headers",
  errorsByPath,
  new Map(),
  true,
);
assert.equal(mapLeaf.length, 1);
assert.match(mapLeaf[0], /\\[X-Bad\\]/);

// 6. Chinese enum label formatting & validation error localization
assert.equal(formatEnumLabel("blacklist"), "黑名单 (blacklist)");
assert.equal(formatEnumLabel("shadow"), "影子模式 (shadow)");
assert.equal(formatEnumLabel("baidu_ai_search"), "百度 AI 搜索 (baidu_ai_search)");
assert.equal(formatEnumLabel("auto"), "自动识别 (auto)");
assert.equal(formatEnumLabel("always"), "始终发送 (always)");
assert.equal(formatEnumLabel("never"), "永不发送 (never)");
assert.equal(formatEnumLabel("custom_unknown"), "custom_unknown");
assert.ok(rootSchema.properties.embedding, "embedding section must exist in schema");

assert.equal(
  localizeValidationError({{
    type: "extra_forbidden",
    msg: "Extra inputs are not permitted",
  }}),
  "不允许包含未定义的配置项",
);
assert.equal(
  localizeValidationError({{
    type: "less_than_equal",
    msg: "Input should be less than or equal to 65535",
  }}),
  "数值必须小于等于 65535",
);
assert.match(
  localizeValidationError({{
    type: "value_error",
    msg: "Value error, Invalid IANA timezone: 'Bad/TZ'",
  }}),
  /时区/,
);
assert.match(
  localizeValidationError({{
    type: "value_error",
    msg: "Value error, window_keep_messages must be strictly less than " +
      "window_max_messages",
  }}),
  /保留消息数/,
);
assert.match(
  localizeValidationError({{
    type: "value_error",
    msg: "Value error, group_idle_timeout_minutes must be strictly less than " +
      "group_hard_timeout_hours * 60",
  }}),
  /群聊冷场空闲阈值/,
);
assert.match(
  localizeValidationError({{
    type: "value_error",
    msg: "Value error, private_idle_timeout_minutes must be strictly less than " +
      "private_hard_timeout_hours * 60",
  }}),
  /私聊冷场空闲阈值/,
);
assert.equal(
  localizeValidationError({{
    type: "value_error",
    msg: "Value error, 自定义中文校验错误",
  }}),
  "自定义中文校验错误",
);
assert.equal(
  localizeValidationError({{
    type: "path_type",
    msg: "Input is not a valid path for <class 'pathlib.Path'>",
  }}),
  "请输入有效的文件路径",
);
assert.equal(
  localizeValidationError({{
    type: "literal_error",
    msg: "Input should be 'blacklist' or 'whitelist'",
  }}),
  "取值无效，可选值：'blacklist' 或 'whitelist'",
);
assert.equal(
  localizeValidationError({{
    type: "literal_error",
    msg: "Input should be 'auto', 'system_one' or 'openai_decision'",
  }}),
  "取值无效，可选值：'auto'、'system_one' 或 'openai_decision'",
);
assert.equal(
  localizeValidationError({{ type: "io_error", msg: "配置路径不是常规文件。" }}),
  "配置路径不是常规文件。",
);

// 7. Prompt editors, reset-to-default comparison, and collapsible helpers
assert.equal(valuesEqual("abc", "abc"), true);
assert.equal(valuesEqual("abc", "def"), false);
assert.equal(valuesEqual(["a", "b"], ["a", "b"]), true);
assert.equal(valuesEqual(undefined, "a"), false);

const visionSection = unwrapSchema(rootSchema.properties.vision, rootSchema).schema;
const visionPromptSchema = unwrapSchema(
  visionSection.properties.prompt,
  rootSchema,
).schema;
const montageSchema = unwrapSchema(
  visionSection.properties.montage_prompt_note,
  rootSchema,
).schema;
assert.equal(isTextareaField(visionPromptSchema, "prompt", ""), true);
assert.equal(getTextareaRows(visionPromptSchema), 3);
assert.equal(isTextareaField(montageSchema, "montage_prompt_note", ""), true);
assert.equal(montageSchema.x_collapsed, true);

for (const [k, expectedRows] of [
  ["classify_prompt", 5],
  ["sticker_prompt", 4],
  ["meme_prompt", 4],
  ["nsfw_prompt", 4],
  ["other_prompt", 4],
]) {{
  const s = unwrapSchema(visionSection.properties[k], rootSchema).schema;
  assert.equal(isTextareaField(s, k, ""), true);
  assert.equal(getTextareaRows(s), expectedRows);
  assert.notEqual(s.x_collapsed, true);
}}
assert.equal(formatEnumLabel("sanitized"), "中性脱敏描述 (sanitized)");
assert.equal(formatEnumLabel("placeholder"), "极简占位标签 (placeholder)");
assert.equal(formatEnumLabel("raw"), "保留原始描述 (raw)");

const {{ regularEntries, collapsedLeafEntries }} = partitionSectionFields(
  visionSection.properties,
  rootSchema,
);
assert.deepEqual(
  collapsedLeafEntries.map(([k]) => k),
  ["montage_prompt_note"],
);
for (const k of [
  "classify_prompt",
  "sticker_prompt",
  "meme_prompt",
  "nsfw_prompt",
  "other_prompt",
]) {{
  assert.equal(regularEntries.some(([entryKey]) => entryKey === k), true);
}}
assert.equal(
  regularEntries.some(([k]) => k === "montage_prompt_note"),
  false,
);

const jevSection = unwrapSchema(rootSchema.properties.jev, rootSchema).schema;
const jevPromptsSchema = unwrapSchema(jevSection.properties.prompts, rootSchema).schema;
assert.equal(jevPromptsSchema.x_collapsed, true);
assert.equal(
  isRenderedFieldPath(["prompts", "rerank_instructions"], jevSection, rootSchema),
  true,
);
assert.equal(
  isRenderedFieldPath(["prompts", "nonexistent"], jevSection, rootSchema),
  false,
);
assert.equal(
  fieldMatchesSearch(
    "prompts",
    jevPromptsSchema,
    jevSection.title,
    "rerank",
    rootSchema,
  ),
  true,
);
assert.equal(
  fieldMatchesSearch(
    "prompts",
    jevPromptsSchema,
    jevSection.title,
    "记忆精排",
    rootSchema,
  ),
  true,
);

const memorySection = unwrapSchema(rootSchema.properties.memory, rootSchema).schema;
const memoryPromptsSchema = unwrapSchema(
  memorySection.properties.prompts,
  rootSchema,
).schema;
assert.equal(memoryPromptsSchema.x_collapsed, true);
assert.equal(
  getTextareaRows(
    unwrapSchema(memoryPromptsSchema.properties.group_consolidation_prompt, rootSchema)
      .schema,
  ),
  10,
);
assert.equal(
  isRenderedFieldPath(
    ["prompts", "private_consolidation_prompt"],
    memorySection,
    rootSchema,
  ),
  true,
);

const modifiedDraft = JSON.parse(JSON.stringify(defaults));
modifiedDraft.vision.montage_prompt_note = "已自定义动图说明";
modifiedDraft.jev.prompts.reply_instructions = "已自定义插话";
modifiedDraft.jev.prompts.rerank_instructions = "已自定义精排 {{index}}";

assert.equal(
  countCustomizedEntries(
    collapsedLeafEntries,
    modifiedDraft,
    defaults,
    rootSchema,
    ["vision"],
  ),
  1,
);
assert.equal(
  countCustomizedFields(
    jevPromptsSchema,
    modifiedDraft,
    defaults,
    rootSchema,
    ["jev", "prompts"],
  ),
  2,
);
assert.equal(
  countCustomizedFields(
    memoryPromptsSchema,
    modifiedDraft,
    defaults,
    rootSchema,
    ["memory", "prompts"],
  ),
  0,
);

const nestedErrs = new Map([["jev.prompts.reply_instructions", ["无效"]]]);
assert.equal(hasErrorsUnderPath("jev.prompts", nestedErrs, new Map()), true);
assert.equal(hasErrorsUnderPath("memory.prompts", nestedErrs, new Map()), false);

// 8. Persona modal helpers and JSON import/export round-trip compatibility
const pairs = groupDialogsIntoPairs(["你好", "你好呀！", "再见", "拜拜~"]);
assert.deepEqual(pairs, [
  {{ user: "你好", assistant: "你好呀！" }},
  {{ user: "再见", assistant: "拜拜~" }},
]);
assert.deepEqual(
  flattenDialogPairs([...pairs, {{ user: "   ", assistant: "" }}]),
  {{ ok: true, value: ["你好", "你好呀！", "再见", "拜拜~"] }},
);
assert.equal(
  flattenDialogPairs([{{ user: "只有用户", assistant: "   " }}]).ok,
  false,
);
assert.equal(
  validatePersonaDraft({{
    persona_id: "bad/id",
    system_prompt: "prompt",
    pairs: [],
    custom_error_message: "",
    isEdit: false,
  }}).ok,
  false,
);
const exported = serializePersonaExport({{
  persona_id: "catgirl",
  system_prompt: "你是猫娘",
  begin_dialogs: ["你好", "喵~"],
  custom_error_message: "出错啦喵",
  created_at: 100,
  updated_at: 200,
}});
assert.deepEqual(Object.keys(exported).sort(), [
  "begin_dialogs",
  "custom_error_message",
  "director_persona_card",
  "persona_id",
  "system_prompt",
]);
const imported = parsePersonaImportJson(JSON.stringify(exported));
assert.deepEqual(imported, {{ ok: true, value: exported }});
assert.equal(
  parsePersonaImportJson(
    JSON.stringify({{
      persona_id: "odd",
      system_prompt: "sys",
      begin_dialogs: ["only-user"],
    }}),
  ).ok,
  false,
);
assert.equal(
  parsePersonaImportJson(
    JSON.stringify({{
      persona_id: "../escape",
      system_prompt: "sys",
    }}),
  ).ok,
  false,
);
assert.equal(formatBindingTimestamp(0), "--");
assert.match(
  formatBindingTimestamp(1700000000),
  /^\\d{{4}}-\\d{{2}}-\\d{{2}} \\d{{2}}:\\d{{2}}$/,
);

// Settings 5-category grouping maps all 19 AppConfig keys without gaps or dups
assert.equal(SETTINGS_CATEGORY_GROUPS.length, 5);
const groupedSections = groupSchemaSections(rootSchema);
assert.equal(groupedSections.length, 5);
assert.deepEqual(
  groupedSections.map((g) => g.label),
  ["连接与权限", "模型与服务", "对话与记忆", "陪伴与主动行为", "存储与可观测性"],
);
const flattenedKeys = groupedSections.flatMap((g) => g.keys);
const expectedKeys = Object.keys(rootSchema.properties);
assert.equal(flattenedKeys.length, expectedKeys.length);
assert.equal(new Set(flattenedKeys).size, expectedKeys.length);
assert.deepEqual([...flattenedKeys].sort(), [...expectedKeys].sort());

// Unknown future schema keys must gracefully fall into 其他设置
const extendedSchema = {{
  ...rootSchema,
  properties: {{
    ...rootSchema.properties,
    future_plugin: {{ type: "object", title: "未来插件", properties: {{}} }},
  }},
}};
const extendedGroups = groupSchemaSections(extendedSchema);
assert.equal(extendedGroups.length, 6);
assert.equal(extendedGroups[5].label, "其他设置");
assert.deepEqual(extendedGroups[5].keys, ["future_plugin"]);
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stderr}\n{proc.stdout}"


async def test_persona_api_crud_bindings_auth_and_csrf(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "default.md").write_text("初始默认人设", encoding="utf-8")
    token = "persona-secret-token"
    headers = {"Authorization": f"Bearer {token}"}

    async with Database(":memory:") as db:
        store = PersonaStore(db, prompts_dir=prompts_dir)
        await store.init()

        app = create_webui_app(
            WebUIConfig(auth_token=token),
            config_path=cfg_path,
            persona_store=store,
        )
        client = app.test_client()

        # 1. Auth enforced on GET and mutating endpoints.
        assert (await client.get("/api/personas")).status_code == 401
        assert (
            await client.post(
                "/api/personas",
                json={"persona_id": "p1", "system_prompt": "hi"},
            )
        ).status_code == 401

        # 2. Cross-origin CSRF rejected on POST/PUT/DELETE.
        csrf_headers = {**headers, "Origin": "https://evil.example"}
        assert (
            await client.post(
                "/api/personas",
                json={"persona_id": "p1", "system_prompt": "hi"},
                headers=csrf_headers,
            )
        ).status_code == 403
        assert (
            await client.put(
                "/api/personas/default",
                json={"system_prompt": "hijack"},
                headers=csrf_headers,
            )
        ).status_code == 403
        assert (
            await client.delete("/api/personas/p1", headers=csrf_headers)
        ).status_code == 403
        assert (
            await client.put(
                "/api/persona-bindings",
                json={"scope": "group", "target_id": "100", "persona_id": "default"},
                headers=csrf_headers,
            )
        ).status_code == 403
        assert (
            await client.delete(
                "/api/persona-bindings/group/100",
                headers=csrf_headers,
            )
        ).status_code == 403

        # 3. GET /api/personas returns seeded default persona.
        list_resp = await client.get("/api/personas", headers=headers)
        assert list_resp.status_code == 200
        assert list_resp.headers["Cache-Control"] == "no-store"
        list_data = await list_resp.get_json()
        assert list_data["default_persona_id"] == "default"
        assert [p["persona_id"] for p in list_data["personas"]] == ["default"]
        assert list_data["personas"][0]["system_prompt"] == "初始默认人设"
        assert list_data["bindings"] == []

        # 4. POST /api/personas: 201 created, 409 duplicate, 422 invalid.
        create_resp = await client.post(
            "/api/personas",
            json={
                "persona_id": "coder",
                "system_prompt": "你是程序员助手。",
                "begin_dialogs": ["hi", "hello!"],
                "custom_error_message": "编译失败了",
            },
            headers=headers,
        )
        assert create_resp.status_code == 201
        created = (await create_resp.get_json())["persona"]
        assert created["persona_id"] == "coder"
        assert created["begin_dialogs"] == ["hi", "hello!"]
        assert created["custom_error_message"] == "编译失败了"

        dup_resp = await client.post(
            "/api/personas",
            json={"persona_id": "coder", "system_prompt": "duplicate"},
            headers=headers,
        )
        assert dup_resp.status_code == 409

        bad_dialogs_resp = await client.post(
            "/api/personas",
            json={
                "persona_id": "bad_odd",
                "system_prompt": "sys",
                "begin_dialogs": ["only-one"],
            },
            headers=headers,
        )
        assert bad_dialogs_resp.status_code == 422

        bad_id_resp = await client.post(
            "/api/personas",
            json={"persona_id": "bad/slash", "system_prompt": "sys"},
            headers=headers,
        )
        assert bad_id_resp.status_code == 422

        # 5. PUT /api/personas/<id>: 200 updated, 404 missing, 422 invalid.
        upd_resp = await client.put(
            "/api/personas/coder",
            json={
                "system_prompt": "你是高级程序员助手。",
                "begin_dialogs": ["问1", "答1", "问2", "答2"],
                "custom_error_message": "",
            },
            headers={"X-Spectra-Token": token},
        )
        assert upd_resp.status_code == 200
        assert (await upd_resp.get_json())["persona"]["system_prompt"] == (
            "你是高级程序员助手。"
        )
        assert (
            await client.put(
                "/api/personas/missing",
                json={"system_prompt": "x"},
                headers=headers,
            )
        ).status_code == 404
        assert (
            await client.put(
                "/api/personas/coder",
                json={"system_prompt": "   "},
                headers=headers,
            )
        ).status_code == 422

        # 6. PUT & DELETE /api/persona-bindings.
        bind_resp = await client.put(
            "/api/persona-bindings",
            json={"scope": "group", "target_id": "50001", "persona_id": "coder"},
            headers=headers,
        )
        assert bind_resp.status_code == 200
        assert (await bind_resp.get_json())["binding"]["session_key"] == "group:50001"

        assert (
            await client.put(
                "/api/persona-bindings",
                json={"scope": "group", "target_id": "50002", "persona_id": "missing"},
                headers=headers,
            )
        ).status_code == 404
        assert (
            await client.put(
                "/api/persona-bindings",
                json={"scope": "bad", "target_id": "50002", "persona_id": "coder"},
                headers=headers,
            )
        ).status_code == 422
        assert (
            await client.put(
                "/api/persona-bindings",
                json={"scope": "group", "target_id": "500 02", "persona_id": "coder"},
                headers=headers,
            )
        ).status_code == 422

        # Update config.json default_persona_id -> GET /api/personas reflects it.
        cfg_payload = AppConfig(session={"default_persona_id": "coder"}).model_dump(
            mode="json"
        )
        assert (
            await client.put("/api/config", json=cfg_payload, headers=headers)
        ).status_code == 200
        list_after_cfg = await (
            await client.get("/api/personas", headers=headers)
        ).get_json()
        assert list_after_cfg["default_persona_id"] == "coder"
        assert len(list_after_cfg["bindings"]) == 1

        # 7. DELETE /api/personas/default -> 400; deleting "coder" -> 200 + cascade!
        assert (
            await client.delete("/api/personas/default", headers=headers)
        ).status_code == 400
        assert (
            await client.delete("/api/personas/nonexistent", headers=headers)
        ).status_code == 404

        del_resp = await client.delete("/api/personas/coder", headers=headers)
        assert del_resp.status_code == 200
        assert (await del_resp.get_json())["deleted"] is True
        assert await store.list_bindings() == []

        # Deleting missing binding returns 404.
        assert (
            await client.delete(
                "/api/persona-bindings/group/50001",
                headers=headers,
            )
        ).status_code == 404

        # Bind default then explicitly unbind via DELETE.
        assert (
            await client.put(
                "/api/persona-bindings",
                json={
                    "scope": "private",
                    "target_id": "20002",
                    "persona_id": "default",
                },
                headers=headers,
            )
        ).status_code == 200
        unbind_resp = await client.delete(
            "/api/persona-bindings/private/20002",
            headers=headers,
        )
        assert unbind_resp.status_code == 200
        assert (await unbind_resp.get_json())["deleted"] is True


async def test_standalone_webui_persona_store_db_lifecycle_no_resource_warning(
    tmp_path: Path,
) -> None:
    prompts_dir = tmp_path / "custom_prompts"
    prompts_dir.mkdir()
    (prompts_dir / "default.md").write_text("独立 WebUI 种子人设", encoding="utf-8")

    cfg_path = tmp_path / "standalone.json"
    save_config(
        AppConfig(
            db={"path": Path("data/standalone.db")},
            session={"prompts_dir": Path("custom_prompts")},
        ),
        cfg_path,
    )

    server = WebUIServer(
        WebUIConfig(host="127.0.0.1"),
        config_path=cfg_path,
        bot_running=False,
        port=0,
    )
    async with server:
        assert server.url is not None
        async with httpx.AsyncClient(base_url=server.url) as client:
            resp = await client.get("/api/personas")
            assert resp.status_code == 200
            body = resp.json()
            assert body["personas"][0]["persona_id"] == "default"
            assert body["personas"][0]["system_prompt"] == "独立 WebUI 种子人设"

            create = await client.post(
                "/api/personas",
                json={
                    "persona_id": "helper",
                    "system_prompt": "简洁助手",
                    "begin_dialogs": ["你好", "在呢！"],
                    "custom_error_message": "出错啦",
                },
            )
            assert create.status_code == 201

            bind = await client.put(
                "/api/persona-bindings",
                json={"scope": "group", "target_id": "88888", "persona_id": "helper"},
            )
            assert bind.status_code == 200

    # Relative db.path was resolved against config_path.parent and closed cleanly.
    expected_db = tmp_path / "data" / "standalone.db"
    assert expected_db.is_file()

    # Re-opening verifies persistence across restarts.
    async with Database(expected_db) as db:
        store = PersonaStore(db, prompts_dir=prompts_dir)
        await store.init()
        eff = await store.resolve_effective_persona(group_id="88888", user_id="10001")
        assert eff.persona_id == "helper"
        assert eff.system_prompt == "简洁助手"
        assert eff.begin_dialogs == ("你好", "在呢！")
        assert eff.custom_error_message == "出错啦"


def _make_png_bytes(seed: int, size: tuple[int, int] = (32, 32)) -> bytes:
    img = Image.new("RGB", size, color=(20, 20, 20))
    px = img.load()
    assert px is not None
    w, h = size
    for y in range(h):
        for x in range(w):
            v = (x * (seed * 7 + 3) + y * (seed * 13 + 5) + (x ^ y) * seed) % 256
            px[x, y] = (v, (v + seed * 47) % 256, (255 - v) % 256)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeStickerEmbeddingClient:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def embed_one(
        self,
        text: str,
        *,
        scene: str = "",
        text_type: str | None = None,
        dimensions: int | None = None,
    ) -> EmbeddingResult:
        self.calls.append(text)
        val = float(len(self.calls))
        blob, dim = pack_normalized_vector([val, 1.0])
        return EmbeddingResult(
            blob=blob,
            dimension=dim,
            model_tag="fake-emb:2",
        )


async def test_sticker_api_crud_image_import_sync_auth_and_csrf(tmp_path: Path) -> None:
    token = "sticker-secret-token"
    headers = {"Authorization": f"Bearer {token}"}
    csrf_headers = {**headers, "Origin": "https://evil.example"}

    storage_dir = tmp_path / "stickers_img"
    cfg_path = tmp_path / "config.json"
    save_config(AppConfig(), cfg_path)

    fake_emb = _FakeStickerEmbeddingClient()

    async with Database(tmp_path / "stickers.db") as db:
        store = StickerStore(
            db,
            StickerConfig(storage_dir=storage_dir),
            embedding_client=fake_emb,  # type: ignore[arg-type]
        )
        await store.init()

        rec1, st1 = await store.add_sticker_bytes(
            _make_png_bytes(1),
            category="angry",
            description="生气拍桌",
            emotion_tags=("生气", "暴躁"),
            usage_scenarios=("吐槽",),
            ocr_text="气死我了",
            use_vlm=False,
        )
        assert st1 == "added" and rec1 is not None
        rec2, st2 = await store.add_sticker_bytes(
            _make_png_bytes(2),
            category="happy",
            description="开心比耶",
            emotion_tags=("开心",),
            use_vlm=False,
        )
        assert st2 == "added" and rec2 is not None
        await store.update_sticker(rec2.id, enabled=False)

        app = create_webui_app(
            WebUIConfig(auth_token=token),
            config_path=cfg_path,
            sticker_store=store,
        )
        client = app.test_client()

        # 1. Auth enforced on all sticker endpoints.
        assert (await client.get("/api/stickers")).status_code == 401
        assert (await client.get(f"/api/stickers/{rec1.id}/image")).status_code == 401
        assert (
            await client.put(f"/api/stickers/{rec1.id}", json={"description": "x"})
        ).status_code == 401
        assert (await client.delete(f"/api/stickers/{rec1.id}")).status_code == 401
        assert (
            await client.post("/api/stickers/import-pack", json={"pack_dir": "."})
        ).status_code == 401
        assert (await client.post("/api/stickers/sync-qq")).status_code == 401

        # 2. Cross-origin CSRF rejected on mutating sticker endpoints.
        assert (
            await client.put(
                f"/api/stickers/{rec1.id}",
                json={"description": "hijack"},
                headers=csrf_headers,
            )
        ).status_code == 403
        assert (
            await client.delete(f"/api/stickers/{rec1.id}", headers=csrf_headers)
        ).status_code == 403
        assert (
            await client.post(
                "/api/stickers/import-pack",
                json={"pack_dir": str(tmp_path)},
                headers=csrf_headers,
            )
        ).status_code == 403
        assert (
            await client.post("/api/stickers/sync-qq", headers=csrf_headers)
        ).status_code == 403

        # 3. GET /api/stickers listing & filters.
        list_resp = await client.get("/api/stickers", headers=headers)
        assert list_resp.status_code == 200
        assert list_resp.headers["Cache-Control"] == "no-store"
        data = await list_resp.get_json()
        assert len(data["stickers"]) == 2
        assert data["categories"] == ["angry", "happy"]
        assert data["import_job"]["running"] is False

        only_enabled = await (
            await client.get("/api/stickers?include_disabled=false", headers=headers)
        ).get_json()
        assert [s["id"] for s in only_enabled["stickers"]] == [rec1.id]

        by_cat = await (
            await client.get(
                "/api/stickers",
                query_string={"category": "angry", "q": "拍桌"},
                headers=headers,
            )
        ).get_json()
        assert [s["id"] for s in by_cat["stickers"]] == [rec1.id]
        assert by_cat["categories"] == ["angry", "happy"]

        # 4. GET /api/stickers/<id>/image returns raw PNG with private cache & CSP.
        img_resp = await client.get(f"/api/stickers/{rec1.id}/image", headers=headers)
        assert img_resp.status_code == 200
        assert img_resp.content_type == "image/png"
        assert img_resp.headers["Cache-Control"] == "private, max-age=86400"
        assert (
            img_resp.headers["Content-Security-Policy"] == "default-src 'none'; sandbox"
        )
        assert img_resp.headers["X-Content-Type-Options"] == "nosniff"
        assert len(await img_resp.get_data()) > 0
        assert (
            await client.get("/api/stickers/999999/image", headers=headers)
        ).status_code == 404

        # 5. PUT /api/stickers/<id> updates metadata & recomputes embedding.
        calls_before = len(fake_emb.calls)
        old_emb = (await store.get_sticker(rec1.id)).embedding  # type: ignore[union-attr]
        upd_resp = await client.put(
            f"/api/stickers/{rec1.id}",
            json={
                "description": "超级生气狂拍桌子",
                "emotion_tags": ["暴怒", "无语"],
                "usage_scenarios": ["强烈吐槽"],
                "ocr_text": "真的气死了",
                "category": "rage",
                "enabled": True,
            },
            headers=headers,
        )
        assert upd_resp.status_code == 200
        updated = (await upd_resp.get_json())["sticker"]
        assert updated["description"] == "超级生气狂拍桌子"
        assert updated["emotion_tags"] == ["暴怒", "无语"]
        assert updated["usage_scenarios"] == ["强烈吐槽"]
        assert updated["ocr_text"] == "真的气死了"
        assert updated["category"] == "rage"
        assert updated["has_embedding"] is True
        assert len(fake_emb.calls) == calls_before + 1
        assert "超级生气狂拍桌子" in fake_emb.calls[-1]
        new_emb = (await store.get_sticker(rec1.id)).embedding  # type: ignore[union-attr]
        assert new_emb != old_emb

        # 422 on invalid field types, 404 on missing ID.
        assert (
            await client.put(
                f"/api/stickers/{rec1.id}",
                json={"emotion_tags": "not-a-list"},
                headers=headers,
            )
        ).status_code == 422
        assert (
            await client.put(
                "/api/stickers/999999",
                json={"description": "missing"},
                headers=headers,
            )
        ).status_code == 404

        # 6. POST /api/stickers/sync-qq returns 400 when adapter is None.
        sync_resp = await client.post("/api/stickers/sync-qq", headers=headers)
        assert sync_resp.status_code == 400
        assert "未连接 NapCat" in (await sync_resp.get_json())["detail"]

        # 7. POST /api/stickers/import-pack validation & background import completion.
        assert (
            await client.post(
                "/api/stickers/import-pack",
                json={"pack_dir": "   "},
                headers=headers,
            )
        ).status_code == 400
        assert (
            await client.post(
                "/api/stickers/import-pack",
                json={"pack_dir": str(tmp_path / "no-such-pack")},
                headers=headers,
            )
        ).status_code == 404

        pack_dir = tmp_path / "demo-pack"
        (pack_dir / "memes" / "funny").mkdir(parents=True)
        (pack_dir / "memes" / "funny" / "01_laugh.png").write_bytes(_make_png_bytes(3))
        (pack_dir / "memes" / "funny" / "02_wink.png").write_bytes(_make_png_bytes(4))

        imp_resp = await client.post(
            "/api/stickers/import-pack",
            json={"pack_dir": str(pack_dir), "trusted": True},
            headers=headers,
        )
        assert imp_resp.status_code == 202

        job: dict[str, Any] = {}
        for _ in range(50):
            poll = await (await client.get("/api/stickers", headers=headers)).get_json()
            job = poll["import_job"]
            if not job["running"]:
                break
            await asyncio.sleep(0.02)

        assert job["running"] is False
        assert job["error"] == ""
        assert job["result"] == {
            "total": 2,
            "added": 2,
            "skipped": 0,
            "rejected": 0,
            "failed": 0,
        }

        # 8. DELETE /api/stickers/<id>.
        del_resp = await client.delete(f"/api/stickers/{rec2.id}", headers=headers)
        assert del_resp.status_code == 200
        del_body = await del_resp.get_json()
        assert del_body["deleted"] is True
        assert del_body["id"] == rec2.id
        assert del_body["categories"] == ["funny", "rage"]
        assert (
            await client.delete(f"/api/stickers/{rec2.id}", headers=headers)
        ).status_code == 404


async def test_standalone_webui_sticker_store_lifecycle(tmp_path: Path) -> None:
    cfg_path = tmp_path / "standalone_stickers.json"
    save_config(
        AppConfig(
            db={"path": Path("data/standalone_stickers.db")},
            stickers={"storage_dir": Path("data/stickers")},
            vision={"enabled": False},
        ),
        cfg_path,
    )

    server = WebUIServer(
        WebUIConfig(host="127.0.0.1"),
        config_path=cfg_path,
        bot_running=False,
        port=0,
    )
    async with server:
        assert server.url is not None
        async with httpx.AsyncClient(base_url=server.url) as client:
            resp = await client.get("/api/stickers")
            assert resp.status_code == 200
            body = resp.json()
            assert body["stickers"] == []
            assert body["categories"] == []
            assert body["import_job"]["running"] is False

    assert (tmp_path / "data" / "standalone_stickers.db").is_file()


async def test_webui_diary_endpoints_auth_and_csrf(tmp_path: Path) -> None:
    from spectra.diary import DailyDiaryRecord, DiaryStore

    cfg_path = tmp_path / "config.json"
    app_cfg = AppConfig(db={"path": tmp_path / "diaries.db"})
    save_config(app_cfg, cfg_path)
    db = Database(app_cfg.db.path)
    await db.connect()
    try:
        store = DiaryStore(db, app_cfg)
        await store.init()
        await store.upsert_session_diary(
            diary_date="2026-06-10",
            session_key="group:100",
            group_id="100",
            user_id="20001",
            user_msg_count=6,
            bot_msg_count=3,
            worth_score=0.82,
            weight=0.95,
            mood="欢快",
            summary="群里讨论了晚饭和猫猫。",
            highlights=("晚饭推荐",),
            unspoken_thought="好想摸猫",
            owner_watch_item="",
        )
        await store.upsert_daily_diary(
            diary_date="2026-06-10",
            title="微风与猫",
            mood="轻松",
            tier="important",
            public_diary="今天群里很热闹。",
            private_diary="私下偷偷记了一笔。",
            owner_brief="早安主人！",
            session_count=1,
            now_ts=1781136000,
        )
        await store.set_signature_text("2026-06-10", "微风和猫都很温柔")

        class _FakeDiaryManager:
            def __init__(self) -> None:
                self._config = app_cfg
                self.calls: list[tuple[str, bool]] = []

            async def generate_for_date(
                self, diary_date: str, *, force: bool = False
            ) -> DailyDiaryRecord | None:
                self.calls.append((diary_date, force))
                return await store.upsert_daily_diary(
                    diary_date=diary_date,
                    title="重算日记",
                    mood="平静",
                    tier="normal",
                    public_diary="重新生成的内容。",
                    private_diary="私密内容。",
                    owner_brief="早安。",
                    session_count=1,
                    now_ts=1781222400,
                )

        fake_mgr = _FakeDiaryManager()
        headers = {"Authorization": "Bearer secret-diary-token"}

        # 1. Standalone app (diary_manager=None) rejects generate with 400.
        standalone_app = create_webui_app(
            WebUIConfig(auth_token="secret-diary-token"),
            config_path=cfg_path,
            diary_store=store,
        )
        sc = standalone_app.test_client()
        assert (await sc.get("/api/diaries")).status_code == 401
        list_resp = await sc.get("/api/diaries?limit=10", headers=headers)
        assert list_resp.status_code == 200
        list_data = await list_resp.get_json()
        assert list_data["can_generate"] is False
        assert len(list_data["diaries"]) == 1
        assert list_data["diaries"][0]["signature_text"] == "微风和猫都很温柔"

        assert (
            await sc.get("/api/diaries/bad-date", headers=headers)
        ).status_code == 400
        assert (
            await sc.get("/api/diaries/2026-01-01", headers=headers)
        ).status_code == 404

        detail_resp = await sc.get("/api/diaries/2026-06-10", headers=headers)
        assert detail_resp.status_code == 200
        detail = await detail_resp.get_json()
        assert detail["diary"]["public_diary"] == "今天群里很热闹。"
        assert detail["diary"]["private_diary"] == "私下偷偷记了一笔。"
        assert len(detail["sessions"]) == 1
        assert detail["sessions"][0]["is_private"] is False

        no_mgr_resp = await sc.post(
            "/api/diaries/generate", json={"diary_date": "2026-06-10"}, headers=headers
        )
        assert no_mgr_resp.status_code == 400

        # 2. Connected app enforces CSRF and calls diary_manager.generate_for_date.
        live_app = create_webui_app(
            WebUIConfig(auth_token="secret-diary-token"),
            config_path=cfg_path,
            diary_store=store,
            diary_manager=fake_mgr,  # type: ignore[arg-type]
        )
        lc = live_app.test_client()
        csrf_resp = await lc.post(
            "/api/diaries/generate",
            json={"diary_date": "2026-06-11"},
            headers={**headers, "Origin": "https://evil.example"},
        )
        assert csrf_resp.status_code == 403

        gen_resp = await lc.post(
            "/api/diaries/generate",
            json={"diary_date": "2026-06-11", "force": True},
            headers=headers,
        )
        assert gen_resp.status_code == 200
        gen_data = await gen_resp.get_json()
        assert gen_data["generated"] is True
        assert gen_data["diary"]["title"] == "重算日记"
        assert fake_mgr.calls == [("2026-06-11", True)]
    finally:
        await db.close()


async def test_standalone_webui_diary_store_lifecycle(tmp_path: Path) -> None:
    cfg_path = tmp_path / "standalone_diaries.json"
    save_config(
        AppConfig(db={"path": Path("data/standalone_diaries.db")}),
        cfg_path,
    )
    server = WebUIServer(
        WebUIConfig(host="127.0.0.1"),
        config_path=cfg_path,
        bot_running=False,
        port=0,
    )
    async with server:
        assert server.url is not None
        async with httpx.AsyncClient(base_url=server.url) as client:
            resp = await client.get("/api/diaries")
            assert resp.status_code == 200
            assert resp.json() == {"diaries": [], "can_generate": False}

    assert (tmp_path / "data" / "standalone_diaries.db").is_file()


async def test_logs_and_traces_webui_endpoints_auth_csrf_and_fallback(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    log_path = tmp_path / "data" / "logs" / "spectra.log"
    trace_path = tmp_path / "data" / "traces.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "2026-06-01 12:00:00 INFO [spectra.disk] 磁盘历史日志\n"
        "2026-06-01 12:00:01 ERROR [spectra.disk] 磁盘报错 sk-secret12345678\n",
        encoding="utf-8",
    )
    trace_path.write_text(
        json.dumps(
            {
                "timestamp": "2026-06-01T12:00:00.000+00:00",
                "session_key": "group:999",
                "reason": "jev_reply",
                "should_reply": True,
                "shadow": False,
                "reply_sent": True,
                "jev_reply_probability": 0.91,
                "effort": "high",
                "llm_model": "gpt-4o",
                "tool_calls": ["recall_memory"],
                "total_latency_ms": 120.5,
                "error": None,
            }
        )
        + "\n"
        + json.dumps(
            {
                "timestamp": "2026-06-01T12:00:05.000+00:00",
                "session_key": "private:42",
                "reason": "llm_error",
                "should_reply": True,
                "shadow": False,
                "reply_sent": False,
                "total_latency_ms": 80.0,
                "error": "upstream timeout",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    save_config(
        AppConfig(
            logging={"file_path": Path("data/logs/spectra.log")},
            trace={"enabled": True, "path": Path("data/traces.jsonl")},
            webui={"auth_token": "logs-secret-token"},
        ),
        cfg_path,
    )

    buf = RingBufferLogHandler(capacity=50)
    buf.emit(
        logging.LogRecord(
            name="spectra.mem",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="内存日志首条",
            args=(),
            exc_info=None,
        )
    )
    buf.emit(
        logging.LogRecord(
            name="spectra.mem",
            level=logging.WARNING,
            pathname=__file__,
            lineno=2,
            msg="内存告警 Bearer secret_val",
            args=(),
            exc_info=None,
        )
    )

    app = create_webui_app(
        WebUIConfig(auth_token="logs-secret-token"),
        config_path=cfg_path,
        log_buffer=buf,
    )
    client = app.test_client()
    headers = {"Authorization": "Bearer logs-secret-token"}

    # HTML includes new logs tab & view
    html = await (await client.get("/")).get_data(as_text=True)
    assert 'id="mode-logs"' in html
    assert 'id="logs-view"' in html

    # Auth enforced
    assert (await client.get("/api/logs")).status_code == 401
    assert (await client.post("/api/logs/clear")).status_code == 401
    assert (await client.get("/api/traces")).status_code == 401

    # Memory query + incremental after_seq
    resp = await client.get("/api/logs?after_seq=1&level=WARNING", headers=headers)
    assert resp.status_code == 200
    data = await resp.get_json()
    assert data["source"] == "memory"
    assert data["head_seq"] == 2
    assert len(data["items"]) == 1
    assert "secret_val" not in data["items"][0]["message"]
    assert "Bearer ***" in data["items"][0]["message"]

    # CSRF enforced on POST /api/logs/clear
    csrf_resp = await client.post(
        "/api/logs/clear",
        headers={**headers, "Origin": "https://evil.example"},
    )
    assert csrf_resp.status_code == 403

    clear_resp = await client.post("/api/logs/clear", headers=headers)
    assert clear_resp.status_code == 200
    assert (await clear_resp.get_json()) == {"cleared": True}

    # Auto falls back to file when memory buffer is empty
    fb_resp = await client.get("/api/logs?source=auto&level=ERROR", headers=headers)
    assert fb_resp.status_code == 200
    fb_data = await fb_resp.get_json()
    assert fb_data["source"] == "file"
    assert len(fb_data["items"]) == 1
    assert "sk-secret12345678" not in fb_data["items"][0]["message"]
    assert "sk-***" in fb_data["items"][0]["message"]

    # Traces endpoint + filtering
    tr_resp = await client.get("/api/traces?only_errors=true", headers=headers)
    assert tr_resp.status_code == 200
    tr_data = await tr_resp.get_json()
    assert tr_data["enabled"] is True
    assert tr_data["stats"]["total"] == 2
    assert tr_data["stats"]["replied_count"] == 1
    assert tr_data["stats"]["error_count"] == 1
    assert len(tr_data["entries"]) == 1
    assert tr_data["entries"][0]["error"] == "upstream timeout"


async def test_overview_and_memories_webui_endpoints(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "data" / "spectra.db"
    trace_path = tmp_path / "data" / "traces.jsonl"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(
        json.dumps(
            {
                "timestamp": "2026-06-10T10:00:00+00:00",
                "session_key": "group:1001",
                "reason": "jev_reply",
                "should_reply": True,
                "shadow": False,
                "reply_sent": True,
                "total_latency_ms": 95.0,
                "error": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = AppConfig(
        db={"path": db_path},
        access={"group_mode": "whitelist", "owner_qq": "888888"},
        napcat={"bot_name": "星璃"},
        gate={"proactive_mode": "on"},
        jev={"enabled": True},
        llm={"model": "gpt-4o-mini"},
        vision={"enabled": True, "model": "gpt-4o"},
        memory={"enabled": True},
        stickers={"enabled": True},
        diary={"enabled": True},
        signature={"enabled": True},
        trace={"enabled": True, "path": trace_path},
        webui={"auth_token": "ov-secret-token"},
    )
    save_config(cfg, cfg_path)

    db = Database(db_path)
    await db.connect()
    try:
        p_store = PersonaStore(db, prompts_dir=tmp_path / "prompts")
        await p_store.init()
        await p_store.create_persona(persona_id="cat", system_prompt="喵喵设定")
        await p_store.set_binding("group", "1001", "cat")

        s_store = StickerStore(
            db,
            StickerConfig(storage_dir=tmp_path / "stickers"),
        )
        await s_store.init()

        d_store = DiaryStore(db, cfg)
        await d_store.init()
        long_pub = "今天和群友聊得很开心。" * 30
        await d_store.upsert_daily_diary(
            diary_date="2026-06-10",
            title="夏日午后",
            mood="开心",
            tier="important",
            public_diary=long_pub,
            private_diary="偷偷记下小秘密",
            owner_brief="昨日无异常",
            session_count=2,
        )
        await d_store.set_signature_text("2026-06-10", "风吹过夏日的午后")

        m_store = MemoryStore(db, cfg.memory)
        await m_store.init()
        await m_store.patch_group_profile(
            "1001",
            interaction_style="轻松吐槽",
            frequent_topics="Python、游戏",
            taboos_and_boundaries="禁止剧透",
            member_notes="群主爱喝咖啡",
            now=1700000100,
        )
        await m_store.patch_user_profile(
            "2002",
            aliases=["小明", "Ming"],
            interaction_style="直爽",
            topic_preferences="Rust",
            relationship="老朋友",
            recent_focus="写编译器",
            private_notes="私聊提到下周出差",
            now=1700000200,
        )
        await m_store.upsert_jargon(
            "1001",
            "摸鱼",
            "上班期间划水聊天",
            confidence=0.88,
            now=1700000300,
        )
        old_id = await m_store.add_memory(
            kind="preference",
            content="小明以前喜欢喝拿铁",
            visibility="public",
            owner_user_id="2002",
            source_group_id="1001",
            confidence=0.8,
            now=1700000400,
        )
        blob, dim = pack_normalized_vector([1.0, 0.0, 0.0])
        emb = EmbeddingResult(
            blob=blob,
            dimension=dim,
            model_tag="text-embedding-3-small:3",
        )
        new_id = await m_store.supersede_memory(
            old_id,
            kind="preference",
            content="小明现在更喜欢喝美式咖啡",
            visibility="public",
            owner_user_id="2002",
            source_group_id="1001",
            confidence=0.92,
            embedding=emb,
            now=1700000500,
        )
        await m_store.add_memory(
            kind="promise",
            content="下周五一起开黑",
            visibility="group_only",
            source_group_id="1001",
            event_time="2026-06-19",
            now=1700000600,
        )

        app = create_webui_app(
            WebUIConfig(auth_token="ov-secret-token"),
            config_path=cfg_path,
            bot_running=True,
            persona_store=p_store,
            sticker_store=s_store,
            diary_store=d_store,
            memory_store=m_store,
        )
        client = app.test_client()
        headers = {"Authorization": "Bearer ov-secret-token"}

        # HTML shell updated for overview dashboard & memories viewer
        html = await (await client.get("/")).get_data(as_text=True)
        assert 'id="btn-overview-refresh"' in html
        assert 'id="overview-kpi-grid"' in html
        assert 'id="overview-latest-diary"' in html
        assert 'id="overview-features"' in html
        assert 'id="memory-count-badge"' in html
        assert 'id="memories-tab-items"' in html
        assert 'id="memories-list"' in html
        assert "placeholder-panel" not in html

        # Auth enforced
        assert (await client.get("/api/overview")).status_code == 401
        assert (await client.get("/api/memories")).status_code == 401

        # GET /api/overview
        ov_resp = await client.get("/api/overview", headers=headers)
        assert ov_resp.status_code == 200
        ov = await ov_resp.get_json()
        assert ov["bot_running"] is True
        assert ov["bot"]["name"] == "星璃"
        assert ov["bot"]["owner_qq"] == "888888"
        assert ov["bot"]["access_mode"] == "whitelist"
        assert ov["personas"]["total"] >= 2
        assert ov["personas"]["bindings_count"] == 1
        assert ov["stickers"] == {"total": 0, "enabled": 0, "categories": 0}
        assert ov["diaries"]["total"] == 1
        assert ov["diaries"]["latest"]["diary_date"] == "2026-06-10"
        assert ov["diaries"]["latest"]["title"] == "夏日午后"
        assert ov["diaries"]["latest"]["signature_text"] == "风吹过夏日的午后"
        assert len(ov["diaries"]["latest"]["public_diary_excerpt"]) == 180
        assert ov["memories"] == {
            "active_items": 2,
            "superseded_items": 1,
            "groups_count": 1,
            "users_count": 1,
            "jargon_count": 1,
        }
        assert ov["traces"]["enabled"] is True
        assert ov["traces"]["total"] == 1
        assert ov["traces"]["replied_count"] == 1
        assert ov["features"]["llm_model"] == "gpt-4o-mini"
        assert ov["features"]["vision_enabled"] is True
        assert ov["features"]["jev_mode"] == "on"
        assert ov["features"]["memory_enabled"] is True

        # GET /api/memories default (active) + embedding safety
        mem_resp = await client.get("/api/memories", headers=headers)
        assert mem_resp.status_code == 200
        mem = await mem_resp.get_json()
        assert mem["enabled"] is True
        assert mem["counts"]["active_items"] == 2
        assert mem["counts"]["superseded_items"] == 1
        assert mem["filter_options"] == {"group_ids": ["1001"], "user_ids": ["2002"]}
        assert len(mem["items"]) == 2
        by_id = {it["id"]: it for it in mem["items"]}
        assert by_id[new_id]["has_embedding"] is True
        assert "embedding" not in by_id[new_id]
        other_item = next(it for it in mem["items"] if it["id"] != new_id)
        assert other_item["has_embedding"] is False
        assert "embedding" not in other_item
        assert mem["groups"][0]["group_id"] == "1001"
        assert mem["jargon"][0]["term"] == "摸鱼"
        assert mem["users"][0]["aliases"] == ["小明", "Ming"]

        # Filtering: status=superseded, status=all, kind, group_id, user_id, q
        sup_resp = await client.get("/api/memories?status=superseded", headers=headers)
        sup_data = await sup_resp.get_json()
        assert len(sup_data["items"]) == 1
        assert sup_data["items"][0]["id"] == old_id
        assert sup_data["items"][0]["superseded_by"] == new_id

        all_resp = await client.get("/api/memories?status=all", headers=headers)
        assert len((await all_resp.get_json())["items"]) == 3

        flt_resp = await client.get(
            "/api/memories",
            query_string={
                "kind": "preference",
                "group_id": "1001",
                "user_id": "2002",
                "q": "美式",
            },
            headers=headers,
        )
        flt = await flt_resp.get_json()
        assert len(flt["items"]) == 1
        assert flt["items"][0]["id"] == new_id
    finally:
        await db.close()


async def test_standalone_webui_overview_and_memories_lifecycle(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "standalone_overview.json"
    save_config(
        AppConfig(db={"path": Path("data/standalone_overview.db")}),
        cfg_path,
    )
    server = WebUIServer(
        WebUIConfig(host="127.0.0.1"),
        config_path=cfg_path,
        bot_running=False,
        port=0,
    )
    async with server:
        assert server.url is not None
        async with httpx.AsyncClient(base_url=server.url) as client:
            ov = await client.get("/api/overview")
            assert ov.status_code == 200
            ov_json = ov.json()
            assert ov_json["bot_running"] is False
            assert ov_json["diaries"]["latest"] is None
            assert ov_json["memories"]["active_items"] == 0

            mem = await client.get("/api/memories")
            assert mem.status_code == 200
            mem_json = mem.json()
            assert mem_json["items"] == []
            assert mem_json["groups"] == []
            assert mem_json["jargon"] == []
            assert mem_json["users"] == []

    assert (tmp_path / "data" / "standalone_overview.db").is_file()


async def test_webui_memories_profile_summary_and_two_tier_assets(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "mem_v2.db")
    await db.connect()
    try:
        mem_store = MemoryStore(db, AppConfig().memory)
        await mem_store.init()
        await mem_store.upsert_group_profile_summary(
            "1001",
            "【氛围】轻松技术群\n【话题】AI与咖啡",
            last_source_msg_id=10,
            now=1000,
        )
        await mem_store.upsert_user_brief_profile(
            "2002", "热爱咖啡的后端工程师", add_aliases=["小明"], now=1000
        )
        await mem_store.upsert_user_detailed_profile(
            "2002", "私聊里曾聊到正在准备换工作", now=1000
        )

        cfg_path = tmp_path / "mem_v2.json"
        save_config(AppConfig(db={"path": tmp_path / "mem_v2.db"}), cfg_path)
        app = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            memory_store=mem_store,
        )
        client = app.test_client()
        resp = await client.get("/api/memories")
        assert resp.status_code == 200
        payload = await resp.get_json()
        assert payload["groups"][0]["summary"] == "【氛围】轻松技术群\n【话题】AI与咖啡"
        assert payload["users"][0]["brief_profile"] == "热爱咖啡的后端工程师"
        assert payload["users"][0]["detailed_profile"] == "私聊里曾聊到正在准备换工作"

        js_text = await (await client.get("/static/webui.js")).get_data(as_text=True)
        css_text = await (await client.get("/static/webui.css")).get_data(as_text=True)
        assert "memory-summary-block" in js_text
        assert "群聊精简版（公开 ≤${briefLimit}字）" in js_text
        assert "私聊详细版（私密 ≤${detailedLimit}字）" in js_text
        assert ".memory-summary-block" in css_text
    finally:
        await db.close()


async def test_webui_chats_trace_inspector_static_shell(tmp_path: Path) -> None:
    cfg_path = tmp_path / "chats_shell.json"
    save_config(AppConfig(db={"path": tmp_path / "chats_shell.db"}), cfg_path)
    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    client = app.test_client()

    html_resp = await client.get("/")
    assert html_resp.status_code == 200
    html_text = await html_resp.get_data(as_text=True)
    for elem_id in (
        'id="mode-chats"',
        'id="chats-view"',
        'id="chat-type-all"',
        'id="chat-type-group"',
        'id="chat-type-private"',
        'id="chat-session-list"',
        'id="chat-messages-stream"',
        'id="chat-trace-drawer"',
        'id="btn-chat-copy-llm-msgs"',
        'id="chat-mobile-session-select"',
        'id="chat-resizer-left"',
        'id="chat-resizer-right"',
        'id="chat-media-lightbox"',
    ):
        assert elem_id in html_text

    js_text = await (await client.get("/static/webui.js")).get_data(as_text=True)
    css_text = await (await client.get("/static/webui.css")).get_data(as_text=True)
    assert "/api/chats" in js_text
    assert "/api/traces/" in js_text
    assert "/api/avatar/" in js_text
    assert "/api/media/" in js_text
    assert "innerHTML" not in js_text
    assert "res.json()" not in js_text
    assert "② 上下文装配（Context Assembly）" in js_text
    assert "历史精简遥测：未采集完整载荷" in js_text
    assert ".chat-trace-drawer" in css_text
    assert ".chat-episode-band" in css_text
    assert ".chat-resizer" in css_text
    assert ".chat-media-list" in css_text


async def test_webui_usage_overview_and_drawer_scroll_contracts(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "usage_shell.json"
    save_config(AppConfig(db={"path": tmp_path / "usage_shell.db"}), cfg_path)
    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    client = app.test_client()

    html_text = await (await client.get("/")).get_data(as_text=True)
    for snippet in (
        'data-page="usage"',
        'id="page-usage"',
        'id="usage-window-tabs"',
        'data-usage-window="today"',
        'data-usage-window="7d"',
        'data-usage-window="30d"',
        'data-usage-window="all"',
        'id="usage-persona-select"',
        'id="usage-agent-tabs"',
        'data-usage-agent="all"',
        'data-usage-agent="speaker"',
        'data-usage-agent="director"',
        'data-usage-agent="vision"',
        'data-usage-agent="memory"',
        'data-usage-agent="profile"',
        'data-usage-agent="diary"',
        'data-usage-agent="jev"',
        'data-usage-agent="embedding_kb"',
        'id="usage-agent-dist-bar"',
        'id="usage-kpi-grid"',
        'id="usage-chart-mode-tabs"',
        'id="usage-trend-chart"',
        'id="usage-persona-table"',
        'id="usage-agent-table"',
        'id="usage-model-table"',
        'id="overview-muted-groups"',
        'id="overview-kpi-grid"',
    ):
        assert snippet in html_text

    js_text = await (await client.get("/static/webui.js")).get_data(as_text=True)
    css_text = await (await client.get("/static/webui.css")).get_data(as_text=True)
    assert "/api/usage" in js_text
    assert "stripRedundantMediaText" in js_text
    assert "formatUptimeDuration" in js_text
    assert "formatMuteRemaining" in js_text
    assert "今日模型用量" in js_text
    assert "群禁言：正常（无禁言群）" in js_text
    assert "innerHTML" not in js_text
    assert "res.json()" not in js_text

    # Trace drawer scroll chain CSS checks
    assert "overscroll-behavior: contain" in css_text
    assert ".chat-drawer-body > *" in css_text
    assert "max-height: 100%" in css_text
    assert ".usage-chart-bars" in css_text
    assert ".overview-muted-list" in css_text


@pytest.mark.skipif(shutil.which("node") is None, reason="node runtime not available")
def test_frontend_usage_formatters_and_media_dedup_in_node() -> None:
    webui_js = (
        Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    )
    script = f"""
import assert from "node:assert/strict";
import {{
  stripRedundantMediaText,
  formatUptimeDuration,
  formatMuteRemaining,
  formatCompactNumber,
  formatCacheHitRate,
  formatUsageSceneLabel,
}} from {json.dumps(webui_js.as_uri())};

// 1. Pure image / sticker message -> text completely stripped
assert.equal(
  stripRedundantMediaText(
    "[图片: 一只橘猫趴在键盘上]",
    [{{ kind: "image", sha256: "abc", caption: "一只橘猫趴在键盘上" }}]
  ),
  ""
);
assert.equal(
  stripRedundantMediaText(
    "[表情包：柴犬露齿笑。]",
    [{{ kind: "sticker", sticker_id: 7, caption: "柴犬露齿笑" }}]
  ),
  ""
);
assert.equal(
  stripRedundantMediaText(
    "[动画表情: 开心挥手]",
    [{{ kind: "sticker", sticker_id: 9, caption: "开心挥手" }}]
  ),
  ""
);

// 2. Mixed text + image -> user text preserved, redundant tag stripped
assert.equal(
  stripRedundantMediaText(
    "快看这张图 [图片: 一只橘猫趴在键盘上]",
    [{{ kind: "image", sha256: "abc", caption: "一只橘猫趴在键盘上" }}]
  ),
  "快看这张图"
);
assert.equal(
  stripRedundantMediaText(
    "[回复 小明: 哈哈] [表情包: 无语叹气]",
    [{{ kind: "sticker", sticker_id: 2, caption: "无语叹气" }}]
  ),
  "[回复 小明: 哈哈]"
);

// 3. Nested brackets [ERROR], slashes/parens, and multi-image messages
assert.equal(
  stripRedundantMediaText(
    "[图片: 终端报错 [ERROR] 连接失败]",
    [{{ kind: "image", sha256: "e1", caption: "终端报错 [ERROR] 连接失败" }}]
  ),
  ""
);
assert.equal(
  stripRedundantMediaText(
    "[图片: 终端截图（图中文字：[ERROR] timeout）]",
    [{{ kind: "image", sha256: "e2", caption: "终端截图" }}]
  ),
  ""
);
assert.equal(
  stripRedundantMediaText(
    "看这两张 [图片: 日志 (a/b) [WARN]]\\n还有 [梗图: 柴犬 [系统提示] 表情]",
    [
      {{ kind: "image", sha256: "m1", caption: "日志 (a/b) [WARN]" }},
      {{ kind: "meme", sha256: "m2", caption: "柴犬 [系统提示] 表情" }},
    ]
  ),
  "看这两张\\n还有"
);

// 4. Legacy message without media -> untouched
assert.equal(
  stripRedundantMediaText("[图片: 历史老消息描述]", []),
  "[图片: 历史老消息描述]"
);
assert.equal(
  stripRedundantMediaText("[表情包: 历史老表情]", null),
  "[表情包: 历史老表情]"
);

// 4. Uptime & mute countdown & usage formatters
assert.equal(formatUptimeDuration(null), "仅配置模式");
assert.equal(formatUptimeDuration(98100), "已运行 1 天 3 小时 15 分");
assert.equal(formatUptimeDuration(2530), "已运行 42 分 10 秒");
assert.equal(formatMuteRemaining(null), "直至解禁");
assert.equal(formatMuteRemaining(750), "剩余 12 分 30 秒");
assert.equal(formatCompactNumber(12400), "12.4K");
assert.equal(formatCompactNumber(1200000), "1.2M");
assert.equal(formatCacheHitRate(null), "—");
assert.equal(formatCacheHitRate(0.625), "62.5%");
assert.equal(formatUsageSceneLabel("chat_reply"), "主聊天回复");
assert.equal(formatUsageSceneLabel("jev_gate"), "Jev 群聊门控");
assert.equal(formatUsageSceneLabel("custom_scene"), "custom_scene");
"""
    res = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Node test failed:\n{res.stderr}\n{res.stdout}"


def test_webui_layout_zindex_tokens_and_interaction_regressions() -> None:
    """PR #96 regression suite for layout, CSS tokens, z-index ladder, and JS guards."""
    static_dir = Path(__file__).resolve().parent.parent / "spectra" / "static"
    html_text = (static_dir / "webui.html").read_text(encoding="utf-8")
    css_text = (static_dir / "webui.css").read_text(encoding="utf-8")
    js_text = (static_dir / "webui.js").read_text(encoding="utf-8")

    # 1. Strict DOM-only safety: no innerHTML / outerHTML / insertAdjacentHTML
    assert "innerHTML" not in js_text
    assert "outerHTML" not in js_text
    assert "insertAdjacentHTML" not in js_text

    # 2. --bg-panel defined in both dark and light themes
    assert css_text.count("--bg-panel:") >= 2

    # 3. Chat stream pane prevents horizontal bleed & actions bar shrinks/wraps cleanly
    stream_pane = re.search(r"\.chat-stream-pane\s*\{([^}]+)\}", css_text)
    assert stream_pane is not None
    assert "overflow: hidden" in stream_pane.group(1)

    stream_actions = re.search(r"\.chat-stream-actions\s*\{([^}]+)\}", css_text)
    assert stream_actions is not None
    actions_body = stream_actions.group(1)
    assert "flex: 1 1 auto" in actions_body
    assert "min-width: 0" in actions_body
    assert "max-width: 100%" in actions_body
    assert "justify-content: flex-end" in actions_body
    assert "flex-wrap: wrap" in actions_body

    btn_rule = re.search(r"\.btn\s*\{([^}]+)\}", css_text)
    assert btn_rule is not None and "white-space: nowrap" in btn_rule.group(1)
    toggle_rule = re.search(r"\.toggle-btn\s*\{([^}]+)\}", css_text)
    assert toggle_rule is not None and "white-space: nowrap" in toggle_rule.group(1)

    # 4. Unified z-index ladder: popover < lightbox < modal < mc-modal < auth < toast
    def _extract_z(selector_pattern: str) -> int:
        m = re.search(selector_pattern + r"\s*\{[^}]*z-index:\s*(\d+)", css_text)
        assert m is not None, f"z-index not found for {selector_pattern}"
        return int(m.group(1))

    z_popover = _extract_z(r"\.chat-member-popover")
    z_lightbox = _extract_z(r"\.chat-lightbox")
    z_modal = _extract_z(r"\.modal-backdrop")
    z_mc_modal = _extract_z(r"\.mc-modal-backdrop")
    z_auth = _extract_z(r"#auth-modal")
    z_toast = _extract_z(r"\.toast-container")
    assert z_popover < z_lightbox < z_modal < z_mc_modal < z_auth < z_toast

    # 5. Model calls table horizontal scroll & drawer/header wrapping
    mc_table_panel = re.search(r"\.mc-table-panel\s*\{([^}]+)\}", css_text)
    assert mc_table_panel is not None
    assert "overflow-x: auto" in mc_table_panel.group(1)
    assert "max-width: 100%" in mc_table_panel.group(1)

    drawer_row = re.search(r"\.chat-drawer-title-row\s*\{([^}]+)\}", css_text)
    assert drawer_row is not None and "flex-wrap: wrap" in drawer_row.group(1)
    drawer_title = re.search(r"\.chat-drawer-title\s*\{([^}]+)\}", css_text)
    assert drawer_title is not None
    assert "text-overflow: ellipsis" in drawer_title.group(1)

    persona_actions = re.search(r"\.persona-header-actions\s*\{([^}]+)\}", css_text)
    assert persona_actions is not None
    assert "flex-wrap: wrap" in persona_actions.group(1)
    assert "max-width: 100%" in persona_actions.group(1)

    sticker_header = re.search(r"\.sticker-header\s*\{([^}]+)\}", css_text)
    assert sticker_header is not None
    assert "display: flex" in sticker_header.group(1)
    assert "justify-content: space-between" in sticker_header.group(1)

    logs_console = re.search(r"\.logs-console\s*\{([^}]+)\}", css_text)
    assert logs_console is not None and "overflow-x: auto" in logs_console.group(1)

    # 6. Dead selector .chat-sessions-list cleaned up
    assert ".chat-sessions-list" not in css_text

    # 7. KB page classes, toast variants, 401 handling, and mode-switch reset
    assert 'id="kb-entities-list" class="memories-list"' in html_text
    assert 'id="kb-vetoes-list" class="memories-list"' in html_text
    assert 'id="kb-search-input" class="text-input logs-filter-input"' in html_text
    assert re.search(r'showToast\([^)]*,\s*"error"', js_text) is None
    assert 'page === "kb"' in js_text or 'state.activePage === "kb"' in js_text
    assert (
        'page === "eval-replay"' in js_text
        or 'state.activePage === "eval-replay"' in js_text
    )
    assert 'switchChatSubview("stream")' in js_text
    assert "stopLogsPolling();" in js_text and "stopNapcatPolling();" in js_text

    # 8. Node syntax check on webui.js
    if shutil.which("node") is not None:
        check = subprocess.run(
            ["node", "--check", str(static_dir / "webui.js")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"node --check failed:\n{check.stderr}"
