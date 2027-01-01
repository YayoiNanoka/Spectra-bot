"""Tests for PR #116: Multi-preset LLM pool, Speaker per-session routing & WebUI."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from spectra.bot import SpectraBot
from spectra.config import (
    HOT_RELOAD_FIELDS_BY_SECTION,
    HOT_RELOAD_LLM_FIELDS,
    AppConfig,
    LLMConfig,
    ModelPresetConfig,
    WebUIConfig,
    config_change_requires_restart,
    load_config,
    normalize_preset_id,
    normalize_preset_session_key,
    save_config,
)
from spectra.db import Database
from spectra.llm import AgentResult, LLMClient, LLMClientPool, LLMResponse, TokenUsage
from spectra.messages import MessageStore
from spectra.personas import PersonaStore
from spectra.proactive import ProactiveChatScheduler
from spectra.sessions import SessionStore
from spectra.webui import SECRET_MASK, create_webui_app

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WEBUI_JS = _REPO_ROOT / "spectra" / "static" / "webui.js"
_WEBUI_HTML = _REPO_ROOT / "spectra" / "static" / "webui.html"


# ---------------------------------------------------------------------------
# 1. Config models, inheritance, priority, and hot reload
# ---------------------------------------------------------------------------


def test_normalize_preset_id_and_session_key() -> None:
    assert normalize_preset_id("  fast-flash_01  ") == "fast-flash_01"
    for bad in ("", "   ", "default", "DEFAULT", "bad id", "a/b", "x" * 49):
        with pytest.raises(ValueError):
            normalize_preset_id(bad)

    assert normalize_preset_session_key("  GROUP:10001 ") == "group:10001"
    assert normalize_preset_session_key("private:20002") == "private:20002"
    for bad_sk in ("", "10001", "room:10001", "group:", "private:   "):
        with pytest.raises(ValueError):
            normalize_preset_session_key(bad_sk)


def test_llm_config_resolve_effective_preset_inheritance_and_priority() -> None:
    llm_cfg = LLMConfig(
        base_url="https://global.example/v1",
        api_key="sk-global-secret",
        model="global-model",
        fallback_model="global-fallback",
        default_effort="medium",
        high_effort="high",
        timeout_sec=45.0,
        presets={
            "fast": ModelPresetConfig(
                name="极速闲聊",
                model="fast-model",
                # base_url, api_key, high_effort, timeout_sec empty -> inherit global
                # default_effort empty -> stays "" (not dragged by global medium)
                temperature=0.8,
                max_tokens=512,
            ),
            "deep": ModelPresetConfig(
                name="深度推理",
                base_url="https://deep.example/v1",
                api_key="sk-deep-secret",
                model="deep-model",
                fallback_model="deep-fallback",
                default_effort="low",
                high_effort="xhigh",
                timeout_sec=90.0,
            ),
        },
        default_preset_id="fast",
        session_preset_overrides={
            "group:10001": "deep",
            "private:20002": "missing-preset",
        },
    )

    # 1. Session override wins over default_preset_id
    pid, resolved = llm_cfg.resolve_effective_preset("GROUP:10001")
    assert pid == "deep"
    assert resolved.base_url == "https://deep.example/v1"
    assert resolved.api_key == "sk-deep-secret"
    assert resolved.model == "deep-model"
    assert resolved.fallback_model == "deep-fallback"
    assert resolved.default_effort == "low"
    assert resolved.high_effort == "xhigh"
    assert resolved.timeout_sec == 90.0

    # 2. Unbound session falls back to default_preset_id ("fast") with inheritance rules
    pid2, resolved2 = llm_cfg.resolve_effective_preset("group:99999")
    assert pid2 == "fast"
    assert resolved2.base_url == "https://global.example/v1"
    assert resolved2.api_key == "sk-global-secret"
    assert resolved2.model == "fast-model"
    assert resolved2.fallback_model == ""
    assert resolved2.default_effort == ""
    assert resolved2.high_effort == ""
    assert resolved2.timeout_sec == 45.0
    assert resolved2.default_temperature == 0.8
    assert resolved2.default_max_tokens == 512

    # 3. Dangling session override falls back to default_preset_id
    pid3, _ = llm_cfg.resolve_effective_preset("private:20002")
    assert pid3 == "fast"

    # 4. Dangling default_preset_id falls back to built-in "default"
    llm_cfg2 = llm_cfg.model_copy(update={"default_preset_id": "nonexistent"})
    pid4, resolved4 = llm_cfg2.resolve_effective_preset("group:99999")
    assert pid4 == "default"
    assert resolved4.model == "global-model"
    assert resolved4.default_effort == "medium"


def test_hot_reload_llm_fields_no_restart() -> None:
    assert HOT_RELOAD_FIELDS_BY_SECTION["llm"] == HOT_RELOAD_LLM_FIELDS
    assert HOT_RELOAD_LLM_FIELDS == frozenset(
        {
            "api_format",
            "prompt_cache",
            "prompt_cache_ttl",
            "presets",
            "default_preset_id",
            "session_preset_overrides",
        }
    )

    before = AppConfig()
    after = AppConfig.model_validate(
        {
            "llm": {
                "presets": {"fast": {"name": "Fast", "model": "gpt-4o-mini"}},
                "default_preset_id": "fast",
                "session_preset_overrides": {"group:10001": "fast"},
            }
        }
    )
    assert config_change_requires_restart(before, after) is False

    # Changing top-level llm.model still requires restart
    after_model = AppConfig.model_validate({"llm": {"model": "other-model"}})
    assert config_change_requires_restart(before, after_model) is True

    # Invalid preset key rejected
    with pytest.raises(ValidationError):
        LLMConfig.model_validate({"presets": {"default": {"model": "x"}}})


# ---------------------------------------------------------------------------
# 2. LLMClient temperature/max_tokens defaults & LLMClientPool lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_client_forwards_default_temperature_and_max_tokens() -> None:
    captured_kwargs: list[dict[str, Any]] = []

    async def _fake_create(**kwargs: Any) -> Any:
        captured_kwargs.append(dict(kwargs))
        return SimpleNamespace(
            model=kwargs["model"],
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="OK", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=5,
                completion_tokens=2,
                total_tokens=7,
            ),
        )

    fake_openai = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)),
        base_url="https://example.test/v1",
    )
    cfg = LLMConfig(
        api_key="sk-test",
        model="preset-m",
        default_temperature=0.65,
        default_max_tokens=256,
    )
    client = LLMClient(cfg, openai_client=fake_openai)  # type: ignore[arg-type]

    # Uses config defaults when omitted
    resp = await client.complete([{"role": "user", "content": "hi"}])
    assert resp.content == "OK"
    assert captured_kwargs[-1]["temperature"] == 0.65
    assert captured_kwargs[-1]["max_tokens"] == 256

    # Explicit args override config defaults
    await client.complete(
        [{"role": "user", "content": "hi"}],
        temperature=0.2,
        max_tokens=32,
    )
    assert captured_kwargs[-1]["temperature"] == 0.2
    assert captured_kwargs[-1]["max_tokens"] == 32
    await client.close()


@pytest.mark.asyncio
async def test_llm_client_pool_routing_caching_and_hot_reload_close() -> None:
    created: list[MagicMock] = []

    def _factory(cfg: LLMConfig) -> Any:
        c = MagicMock()
        c.config = cfg
        c.close = AsyncMock()
        created.append(c)
        return c

    base_client = MagicMock()
    base_client.config = LLMConfig(model="base-model", api_key="sk-base")
    base_client.close = AsyncMock()

    cfg = LLMConfig(
        api_key="sk-base",
        model="base-model",
        presets={
            "p1": ModelPresetConfig(name="P1", model="model-p1"),
            "p2": ModelPresetConfig(name="P2", model="model-p2"),
        },
        session_preset_overrides={
            "group:10001": "p1",
            "group:10002": "p1",
            "private:20001": "p2",
        },
    )
    pool = LLMClientPool(cfg, base_client=base_client, client_factory=_factory)

    # Unbound session -> built-in default (returns base_client directly)
    pid0, c0 = pool.resolve("group:99999")
    assert pid0 == "default"
    assert c0 is base_client

    # Two groups pointing to same preset share one cached client
    pid1, c1 = pool.resolve("group:10001")
    pid2, c2 = pool.resolve("group:10002")
    assert pid1 == "p1" and pid2 == "p1"
    assert c1 is c2
    assert c1.config.model == "model-p1"

    pid3, c3 = pool.resolve("private:20001")
    assert pid3 == "p2"
    assert c3 is not c1
    assert c3.config.model == "model-p2"
    assert len(created) == 2

    # Hot-reload: remove p2, keep p1 unchanged -> p2 closed, p1 reused
    new_cfg = cfg.model_copy(
        update={
            "presets": {"p1": ModelPresetConfig(name="P1", model="model-p1")},
            "session_preset_overrides": {"group:10001": "p1"},
        }
    )
    await pool.update_config(new_cfg)
    c3.close.assert_awaited_once()
    c1.close.assert_not_awaited()

    _, c1_after = pool.resolve("group:10001")
    assert c1_after is c1

    # Close pool -> closes remaining cached clients, NEVER closes base_client
    await pool.close()
    c1.close.assert_awaited_once()
    base_client.close.assert_not_awaited()


# ---------------------------------------------------------------------------
# 3. SpectraBot & ProactiveChatScheduler Speaker routing + isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bot_and_proactive_speaker_routing_and_director_isolation(
    tmp_path: Path,
) -> None:
    cfg = AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "bot.db")},
            "llm": {
                "api_key": "sk-global",
                "model": "global-speaker",
                "presets": {
                    "grp_fast": {"name": "群快模型", "model": "fast-group-model"},
                    "priv_deep": {"name": "私聊深模型", "model": "deep-private-model"},
                },
                "session_preset_overrides": {
                    "group:10001": "grp_fast",
                    "private:20001": "priv_deep",
                },
            },
        }
    )
    base_llm = MagicMock()
    base_llm.config = cfg.llm
    base_llm.close = AsyncMock()
    base_llm.run_tool_loop = AsyncMock(
        return_value=AgentResult(
            content="from-base",
            steps=1,
            usage=TokenUsage(),
            messages=[],
            model="global-speaker",
        )
    )
    director_mock = MagicMock()
    director_mock.close = AsyncMock()

    bot = SpectraBot(
        cfg,
        llm_client=base_llm,
        director_client=director_mock,
        disable_background_schedulers=True,
    )
    # Inject deterministic factory on pool
    routed_clients: dict[str, MagicMock] = {}

    def _factory(resolved_cfg: LLMConfig) -> Any:
        m = MagicMock()
        m.config = resolved_cfg
        m.close = AsyncMock()
        m.run_tool_loop = AsyncMock(
            return_value=AgentResult(
                content=f"from-{resolved_cfg.model}",
                steps=1,
                usage=TokenUsage(),
                messages=[],
                model=resolved_cfg.model,
            )
        )
        routed_clients[resolved_cfg.model] = m
        return m

    bot._llm_pool = LLMClientPool(
        bot._config.llm,
        base_client=base_llm,
        client_factory=_factory,
    )

    try:
        pid_g1, cli_g1 = bot._resolve_speaker_llm("group:10001")
        assert pid_g1 == "grp_fast"
        assert cli_g1.config.model == "fast-group-model"

        pid_g2, cli_g2 = bot._resolve_speaker_llm("group:10002")
        assert pid_g2 == "default"
        assert cli_g2 is base_llm

        pid_p1, cli_p1 = bot._resolve_speaker_llm("private:20001")
        assert pid_p1 == "priv_deep"
        assert cli_p1.config.model == "deep-private-model"

        # Director stays untouched
        assert bot._director_client is director_mock

        # Hot reload via bot.reload_config updates presets and closes stale clients
        updated = AppConfig.model_validate(
            {
                **cfg.model_dump(mode="json"),
                "llm": {
                    **cfg.llm.model_dump(mode="json"),
                    "default_preset_id": "grp_fast",
                    "presets": {
                        "grp_fast": {"name": "群快模型", "model": "fast-group-model"}
                    },
                    "session_preset_overrides": {},
                },
            }
        )
        await bot.apply_hot_config(updated)
        routed_clients["deep-private-model"].close.assert_awaited_once()
        pid_g2_after, cli_g2_after = bot._resolve_speaker_llm("group:10002")
        assert pid_g2_after == "grp_fast"
        assert cli_g2_after.config.model == "fast-group-model"
    finally:
        await bot._llm_pool.close()

    # ProactiveChatScheduler uses llm_client_resolver when supplied
    db = Database(tmp_path / "proactive.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, cfg.session)
        await sess_store.init()
        persona_store = PersonaStore(db, prompts_dir=tmp_path / "prompts")
        await persona_store.init()

        resolver_calls: list[str] = []
        proactive_override_client = MagicMock()
        proactive_override_client.run_tool_loop = AsyncMock(
            return_value=AgentResult(
                content="hi there",
                steps=1,
                usage=TokenUsage(),
                messages=[],
                model="deep-private-model",
            )
        )

        def _resolver(sk: str) -> tuple[str, Any]:
            resolver_calls.append(sk)
            return ("priv_deep", proactive_override_client)

        sched = ProactiveChatScheduler(
            db,
            cfg,
            message_store=msg_store,
            session_store=sess_store,
            persona_store=persona_store,
            llm_client=base_llm,
            llm_client_resolver=_resolver,
        )
        await sched.init()
        assert sched._llm_client_resolver is _resolver
        assert _resolver("private:20001")[1] is proactive_override_client
        assert resolver_calls == ["private:20001"]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. WebUI Backend API CRUD, secret preservation, cleanup & /test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_webui_model_presets_crud_secret_mask_cleanup_and_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = tmp_path / "config.json"
    init_cfg = AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "webui.db")},
            "llm": {
                "base_url": "https://global.example/v1",
                "api_key": "sk-super-secret-global",
                "model": "gpt-4o",
            },
        }
    )
    save_config(init_cfg, cfg_path)

    reloaded_cfgs: list[AppConfig] = []

    async def _on_saved(new_cfg: AppConfig) -> None:
        reloaded_cfgs.append(new_cfg)

    app = create_webui_app(
        WebUIConfig(),
        config_path=cfg_path,
        on_config_saved=_on_saved,
    )
    async with app.test_app() as test_app:
        client = test_app.test_client()
        headers = {"Origin": "http://localhost"}

        # 1. GET initial list - must never leak plaintext global api_key
        r0 = await client.get("/api/model-presets")
        assert r0.status_code == 200
        d0 = await r0.get_json()
        assert d0["builtin_default"]["id"] == "default"
        assert d0["builtin_default"]["has_api_key"] is True
        assert "api_key" not in d0["builtin_default"]
        assert "sk-super-secret-global" not in json.dumps(d0)
        assert d0["presets"] == []
        assert d0["default_preset_id"] == ""

        # 2. POST create preset (reject reserved "default")
        r_bad = await client.post(
            "/api/model-presets",
            headers=headers,
            json={"id": "default", "model": "x"},
        )
        assert r_bad.status_code == 422

        r_create = await client.post(
            "/api/model-presets",
            headers=headers,
            json={
                "id": "fast-chat",
                "name": "极速闲聊",
                "model": "gpt-4o-mini",
                "api_key": "sk-preset-secret-123",
                "temperature": 0.7,
                "max_tokens": 512,
            },
        )
        assert r_create.status_code == 201
        d_create = await r_create.get_json()
        assert d_create["hot_reloaded"] is True
        assert d_create["preset"]["id"] == "fast-chat"
        assert d_create["preset"]["api_key"] == SECRET_MASK
        assert d_create["preset"]["has_api_key"] is True
        assert d_create["preset"]["inherits_base_url"] is True
        assert "sk-preset-secret-123" not in json.dumps(d_create)
        assert len(reloaded_cfgs) == 1

        # Duplicate returns 409
        r_dup = await client.post(
            "/api/model-presets",
            headers=headers,
            json={"id": "fast-chat", "model": "gpt-4o-mini"},
        )
        assert r_dup.status_code == 409

        # 3. PUT with SECRET_MASK preserves original secret on disk
        r_upd = await client.put(
            "/api/model-presets/fast-chat",
            headers=headers,
            json={
                "name": "极速闲聊 v2",
                "model": "gpt-4o-mini-2",
                "api_key": SECRET_MASK,
            },
        )
        assert r_upd.status_code == 200
        d_upd = await r_upd.get_json()
        assert d_upd["preset"]["name"] == "极速闲聊 v2"
        assert d_upd["preset"]["api_key"] == SECRET_MASK
        on_disk = load_config(cfg_path)
        assert on_disk.llm.presets["fast-chat"].api_key == "sk-preset-secret-123"

        # 4. Set global default & per-session binding
        r_def = await client.post(
            "/api/model-presets/default",
            headers=headers,
            json={"preset_id": "fast-chat"},
        )
        assert r_def.status_code == 200
        assert (await r_def.get_json())["default_preset_id"] == "fast-chat"

        r_bind = await client.post(
            "/api/model-presets/binding",
            headers=headers,
            json={"session_key": "group:10001", "preset_id": "fast-chat"},
        )
        assert r_bind.status_code == 200
        assert (await r_bind.get_json())["session_preset_overrides"] == {
            "group:10001": "fast-chat"
        }

        # 5. Test connection endpoint (/test) for both "default" and custom preset
        close_calls = 0

        async def _fake_complete(
            self: LLMClient, messages: Any, **kwargs: Any
        ) -> LLMResponse:
            assert kwargs.get("max_tokens") == 8
            return LLMResponse(content="OK", model=self.config.model)

        async def _fake_close(self: LLMClient) -> None:
            nonlocal close_calls
            close_calls += 1

        monkeypatch.setattr(LLMClient, "complete", _fake_complete)
        monkeypatch.setattr(LLMClient, "close", _fake_close)

        r_test_def = await client.post(
            "/api/model-presets/default/test", headers=headers
        )
        assert r_test_def.status_code == 200
        d_test_def = await r_test_def.get_json()
        assert d_test_def["ok"] is True
        assert d_test_def["model"] == "gpt-4o"
        assert d_test_def["reply_preview"] == "OK"

        r_test_p = await client.post(
            "/api/model-presets/fast-chat/test", headers=headers
        )
        assert r_test_p.status_code == 200
        d_test_p = await r_test_p.get_json()
        assert d_test_p["ok"] is True
        assert d_test_p["model"] == "gpt-4o-mini-2"
        assert close_calls == 2

        # Test error path redacts api_key
        async def _fail_complete(
            self: LLMClient, messages: Any, **kwargs: Any
        ) -> LLMResponse:
            raise RuntimeError(f"auth failed for {self.config.api_key}")

        monkeypatch.setattr(LLMClient, "complete", _fail_complete)
        r_test_err = await client.post(
            "/api/model-presets/fast-chat/test", headers=headers
        )
        assert r_test_err.status_code == 200
        d_test_err = await r_test_err.get_json()
        assert d_test_err["ok"] is False
        assert "sk-preset-secret-123" not in d_test_err["error"]

        # 6. DELETE preset cleans up default_preset_id and session_preset_overrides
        r_del_def = await client.delete("/api/model-presets/default", headers=headers)
        assert r_del_def.status_code == 400

        r_del = await client.delete("/api/model-presets/fast-chat", headers=headers)
        assert r_del.status_code == 200
        d_del = await r_del.get_json()
        assert d_del["deleted"] is True
        assert d_del["default_preset_id"] == ""
        assert d_del["session_preset_overrides"] == {}
        assert d_del["cleared_bindings"] == ["group:10001"]

        final_cfg = load_config(cfg_path)
        assert final_cfg.llm.presets == {}
        assert final_cfg.llm.default_preset_id == ""
        assert final_cfg.llm.session_preset_overrides == {}


@pytest.mark.asyncio
async def test_webui_model_presets_writes_reject_corrupted_config_without_overwriting(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    corrupted_raw = '{"llm": {"api_key": "sk-keep-me", broken_json'
    cfg_path.write_text(corrupted_raw, encoding="utf-8")

    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    async with app.test_app() as test_app:
        client = test_app.test_client()
        headers = {"Origin": "http://localhost"}

        r1 = await client.post(
            "/api/model-presets",
            headers=headers,
            json={"id": "p1", "model": "gpt-4o-mini"},
        )
        assert r1.status_code == 422

        r2 = await client.put(
            "/api/model-presets/p1",
            headers=headers,
            json={"name": "P1", "model": "gpt-4o-mini"},
        )
        assert r2.status_code == 422

        r3 = await client.delete("/api/model-presets/p1", headers=headers)
        assert r3.status_code == 422

        r4 = await client.post(
            "/api/model-presets/default",
            headers=headers,
            json={"preset_id": ""},
        )
        assert r4.status_code == 422

        r5 = await client.post(
            "/api/model-presets/binding",
            headers=headers,
            json={"session_key": "group:10001", "preset_id": ""},
        )
        assert r5.status_code == 422

    # Corrupted file on disk must remain 100% untouched
    assert cfg_path.read_text(encoding="utf-8") == corrupted_raw


# ---------------------------------------------------------------------------
# 5. Frontend static contract & Node ESM unit tests
# ---------------------------------------------------------------------------


def test_webui_model_presets_static_contract() -> None:
    html_text = _WEBUI_HTML.read_text(encoding="utf-8")
    js_text = _WEBUI_JS.read_text(encoding="utf-8")

    assert 'id="mode-model-presets"' in html_text
    assert 'data-page="model-presets"' in html_text
    assert 'id="model-presets-view"' in html_text
    assert 'id="model-preset-modal"' in html_text
    assert 'id="chat-model-preset-select"' in html_text
    assert "innerHTML" not in js_text


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_webui_model_presets_node_esm() -> None:
    script = r"""
const { pathToFileURL } = require("url");

(async () => {
  const mod = await import(pathToFileURL(process.argv[1]).href);

  // 1. VALID_WEBUI_PAGES includes model-presets right after personas
  const pIdx = mod.VALID_WEBUI_PAGES.indexOf("personas");
  const mpIdx = mod.VALID_WEBUI_PAGES.indexOf("model-presets");
  if (pIdx < 0 || mpIdx !== pIdx + 1) {
    throw new Error(
      `Expected model-presets right after personas, got ${pIdx} / ${mpIdx}`
    );
  }
  if (mod.parsePageFromHash("#model-presets") !== "model-presets") {
    throw new Error("parsePageFromHash(#model-presets) failed");
  }

  // 2. buildModelPresetSelectOptions
  const presets = [
    {
      id: "fast",
      name: "极速",
      model: "gpt-4o-mini",
      effective_model: "gpt-4o-mini",
      inherits_model: false,
      inherits_base_url: true,
      effective_base_url: "https://api.example/v1",
      inherits_api_key: true,
      effective_has_api_key: true,
      default_effort: "",
      effective_high_effort: "high",
      temperature: 0.7,
      max_tokens: 512,
      timeout_sec: null,
    },
  ];
  const opts = mod.buildModelPresetSelectOptions(presets, "fast");
  if (opts.length !== 2 || opts[0].value !== "" || !opts[0].label.includes("极速")) {
    throw new Error("Unexpected select options: " + JSON.stringify(opts));
  }
  if (opts[1].value !== "fast" || !opts[1].label.includes("gpt-4o-mini")) {
    throw new Error("Unexpected preset option: " + JSON.stringify(opts[1]));
  }

  // 3. formatModelPresetMetaRows
  const rows = mod.formatModelPresetMetaRows(presets[0], { isBuiltin: false });
  const map = Object.fromEntries(rows);
  if (map["主对话模型"] !== "gpt-4o-mini") {
    throw new Error("Unexpected model meta: " + JSON.stringify(map));
  }
  if (!String(map["接口地址"]).includes("继承全局")) {
    throw new Error("Expected inherited base_url label: " + JSON.stringify(map));
  }
  if (!String(map["API 密钥"]).includes("继承全局密钥")) {
    throw new Error("Expected inherited key label: " + JSON.stringify(map));
  }
  if (!String(map["采样/限制"]).includes("T=0.7")) {
    throw new Error("Expected temperature in meta: " + JSON.stringify(map));
  }

  const builtinRows = mod.formatModelPresetMetaRows(
    {
      id: "default",
      model: "gpt-4o",
      base_url: "https://api.example/v1",
      has_api_key: true,
      default_effort: "medium",
      high_effort: "high",
      timeout_sec: 60,
    },
    { isBuiltin: true }
  );
  const bMap = Object.fromEntries(builtinRows);
  if (bMap["主对话模型"] !== "gpt-4o" || !String(bMap["API 密钥"]).includes("已配置")) {
    throw new Error("Unexpected builtin meta: " + JSON.stringify(bMap));
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        ["node", "-e", script, str(_WEBUI_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node ESM test failed:\n{proc.stderr}\n{proc.stdout}"
