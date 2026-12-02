"""Regression tests for PR #45 WebUI security, hot-reload, and frontend hardening."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from spectra.bot import SpectraBot
from spectra.config import (
    AppConfig,
    NapCatConfig,
    StickerConfig,
    WebUIConfig,
    config_change_requires_restart,
    load_config,
    save_config,
)
from spectra.db import Database
from spectra.log_system import redact_secrets
from spectra.stickers import StickerStore
from spectra.webui import (
    SECRET_MASK,
    create_webui_app,
    mask_config_secrets,
    restore_masked_secrets,
)


def _make_tiny_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (120, 180, 240)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_config_secret_masking_and_sentinel_restore(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    initial = AppConfig(
        llm={
            "api_key": "sk-llm-real-key",
            "custom_headers": {
                "Authorization": "Bearer hdr-secret",
                "X-Api-Key": "x-key-secret",
                "X-Safe-Header": "plain-value",
            },
        },
        napcat={
            "access_token": "nc-access-secret",
            "webui_token": "nc-webui-secret",
            "dry_run": False,
        },
        web_search={
            "tavily_keys": ["tvly-key-1", "tvly-key-2"],
            "baidu_app_builder_key": "baidu-secret-key",
        },
        webui={"auth_token": "ui-auth-secret"},
    )
    save_config(initial, cfg_path)

    applied: list[AppConfig] = []

    async def _on_saved(new_cfg: AppConfig) -> None:
        applied.append(new_cfg)

    app = create_webui_app(
        initial.webui,
        config_path=cfg_path,
        bot_running=True,
        on_config_saved=_on_saved,
    )
    hdrs = {"Authorization": "Bearer ui-auth-secret"}

    async with app.test_app():
        c = app.test_client()
        # 1. GET /api/config masks secrets and keeps safe headers/empty strings intact.
        get_resp = await c.get("/api/config", headers=hdrs)
        assert get_resp.status_code == 200
        raw_text = await get_resp.get_data(as_text=True)
        for secret in (
            "sk-llm-real-key",
            "hdr-secret",
            "x-key-secret",
            "nc-access-secret",
            "nc-webui-secret",
            "tvly-key-1",
            "tvly-key-2",
            "baidu-secret-key",
            "ui-auth-secret",
        ):
            assert secret not in raw_text
        body = await get_resp.get_json()
        cfg_view = body["config"]
        assert cfg_view["llm"]["api_key"] == SECRET_MASK
        assert cfg_view["llm"]["custom_headers"]["Authorization"] == SECRET_MASK
        assert cfg_view["llm"]["custom_headers"]["X-Api-Key"] == SECRET_MASK
        assert cfg_view["llm"]["custom_headers"]["X-Safe-Header"] == "plain-value"
        assert cfg_view["napcat"]["access_token"] == SECRET_MASK
        assert cfg_view["napcat"]["webui_token"] == SECRET_MASK
        assert cfg_view["web_search"]["tavily_keys"] == [SECRET_MASK, SECRET_MASK]
        assert cfg_view["web_search"]["baidu_app_builder_key"] == SECRET_MASK
        assert cfg_view["webui"]["auth_token"] == SECRET_MASK

        # 2. POST /api/config/validate restores sentinels and returns masked config.
        val_resp = await c.post("/api/config/validate", headers=hdrs, json=cfg_view)
        assert val_resp.status_code == 200
        val_body = await val_resp.get_json()
        assert val_body["valid"] is True
        assert val_body["normalized"]["llm"]["api_key"] == SECRET_MASK

        # 3. PUT with unchanged sentinels + hot-only dry_run preserves real secrets
        #    and does NOT falsely report restart_required.
        cfg_view["napcat"]["dry_run"] = True
        put1 = await c.put("/api/config", headers=hdrs, json=cfg_view)
        assert put1.status_code == 200
        put1_body = await put1.get_json()
        assert put1_body["saved"] is True
        assert put1_body["restart_required"] is False
        assert put1_body["hot_reloaded"] is True
        assert put1_body["config"]["llm"]["api_key"] == SECRET_MASK

        disk1 = load_config(cfg_path)
        assert disk1.llm.api_key == "sk-llm-real-key"
        assert disk1.llm.custom_headers["Authorization"] == "Bearer hdr-secret"
        assert disk1.napcat.webui_token == "nc-webui-secret"
        assert disk1.web_search.tavily_keys == ["tvly-key-1", "tvly-key-2"]
        assert disk1.web_search.baidu_app_builder_key == "baidu-secret-key"
        assert disk1.webui.auth_token == "ui-auth-secret"

        # 4. PUT with new secret value overwrites it, and clearing to "" clears it.
        cfg_view["llm"]["api_key"] = "sk-llm-rotated"
        cfg_view["napcat"]["webui_token"] = ""
        put2 = await c.put("/api/config", headers=hdrs, json=cfg_view)
        assert put2.status_code == 200
        put2_body = await put2.get_json()
        assert put2_body["restart_required"] is True
        assert put2_body["config"]["llm"]["api_key"] == SECRET_MASK
        assert put2_body["config"]["napcat"]["webui_token"] == ""

        disk2 = load_config(cfg_path)
        assert disk2.llm.api_key == "sk-llm-rotated"
        assert disk2.napcat.webui_token == ""


@pytest.mark.asyncio
async def test_corrupted_config_422_masks_secrets(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    bad_cfg = {
        "llm": {"api_key": "sk-corrupt-secret"},
        "napcat": {"port": 99999, "webui_token": "tok-corrupt-secret"},
    }
    cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
    app = create_webui_app(WebUIConfig(), config_path=cfg_path)
    async with app.test_app():
        c = app.test_client()
        resp = await c.get("/api/config")
        assert resp.status_code == 422
        raw = await resp.get_data(as_text=True)
        assert "sk-corrupt-secret" not in raw
        assert "tok-corrupt-secret" not in raw
        body = await resp.get_json()
        assert body["raw_config"]["llm"]["api_key"] == SECRET_MASK
        assert body["raw_config"]["napcat"]["webui_token"] == SECRET_MASK


def test_log_redaction_and_mask_helpers() -> None:
    line = (
        'webui_token=abc123 access_token="def456" '
        '"api_key": "my-custom-key" auth_token=xyz789 '
        "baidu_app_builder_key=bd-secret-01"
    )
    redacted = redact_secrets(line)
    for leaked in ("abc123", "def456", "my-custom-key", "xyz789", "bd-secret-01"):
        assert leaked not in redacted

    masked = mask_config_secrets({"llm": {"api_key": ""}})
    assert masked["llm"]["api_key"] == ""
    restored = restore_masked_secrets(
        {"llm": {"api_key": SECRET_MASK}}, {"llm": {"api_key": "real-k"}}
    )
    assert restored["llm"]["api_key"] == "real-k"


@pytest.mark.asyncio
async def test_dns_rebinding_and_csrf_guards(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    save_config(AppConfig(), cfg_path)
    app = create_webui_app(
        WebUIConfig(host="127.0.0.1", auth_token=""), config_path=cfg_path
    )

    async with app.test_app():
        c = app.test_client()
        # Loopback host allowed
        ok_resp = await c.get("/api/meta", headers={"Host": "127.0.0.1:6200"})
        assert ok_resp.status_code == 200
        # DNS Rebinding external Host & userinfo-spoofed Host blocked with 403
        rebind_resp = await c.get(
            "/api/config", headers={"Host": "evil.attacker.example:6200"}
        )
        assert rebind_resp.status_code == 403
        spoof_resp = await c.get("/api/config", headers={"Host": "evil.com@localhost"})
        assert spoof_resp.status_code == 403

        # Sec-Fetch-Site: cross-site blocked on mutating route
        sfs_resp = await c.post(
            "/api/config/validate",
            json=AppConfig().model_dump(mode="json"),
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert sfs_resp.status_code == 403

        # Cross-origin Referer without Origin blocked
        ref_resp = await c.post(
            "/api/config/validate",
            json=AppConfig().model_dump(mode="json"),
            headers={"Referer": "https://evil.example/attack.html"},
        )
        assert ref_resp.status_code == 403

        # Scheme mismatch Origin blocked
        scheme_resp = await c.post(
            "/api/config/validate",
            json=AppConfig().model_dump(mode="json"),
            headers={"Origin": "https://localhost"},
        )
        assert scheme_resp.status_code == 403


@pytest.mark.asyncio
async def test_avatar_sticker_media_security_and_import_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.json"
    storage_dir = tmp_path / "stickers"
    save_config(AppConfig(stickers=StickerConfig(storage_dir=storage_dir)), cfg_path)

    outside_dir = tmp_path.parent / f"outside_pack_{tmp_path.name}"
    outside_dir.mkdir(exist_ok=True)
    try:
        async with Database(tmp_path / "bot.db") as db:
            store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
            await store.init()
            rec, _ = await store.add_sticker_bytes(
                _make_tiny_png(), description="hi", use_vlm=False
            )
            assert rec is not None

            app = create_webui_app(
                WebUIConfig(auth_token="tok-sec"),
                config_path=cfg_path,
                sticker_store=store,
            )
            hdrs = {"Authorization": "Bearer tok-sec"}

            # Mock httpx.AsyncClient.stream to return SVG for user 123456
            class _FakeStreamCtx:
                def __init__(self, status: int, ct: str, body: bytes) -> None:
                    self.status_code = status
                    self.headers = {"content-type": ct}
                    self._body = body

                async def __aenter__(self) -> _FakeStreamCtx:
                    return self

                async def __aexit__(self, *args: object) -> None:
                    return None

                async def aiter_bytes(self):
                    yield self._body

            def _fake_stream(self: Any, method: str, url: str, **kwargs: Any):
                return _FakeStreamCtx(
                    200, "image/svg+xml", b"<svg><script>alert(1)</script></svg>"
                )

            monkeypatch.setattr(httpx.AsyncClient, "stream", _fake_stream)

            async with app.test_app():
                c = app.test_client()
                # Avatar proxy rejects upstream SVG and falls back to sandboxed SVG
                av_resp = await c.get("/api/avatar/user/123456", headers=hdrs)
                assert av_resp.status_code == 200
                body_bytes = await av_resp.get_data()
                assert b"<script>" not in body_bytes
                assert (
                    av_resp.headers["Content-Security-Policy"]
                    == "default-src 'none'; sandbox"
                )
                assert av_resp.headers["X-Content-Type-Options"] == "nosniff"
                assert av_resp.headers["Cache-Control"].startswith("private")

                # Sticker image has private cache + sandbox CSP
                st_resp = await c.get(f"/api/stickers/{rec.id}/image", headers=hdrs)
                assert st_resp.status_code == 200
                assert st_resp.headers["Cache-Control"].startswith("private")
                assert (
                    st_resp.headers["Content-Security-Policy"]
                    == "default-src 'none'; sandbox"
                )

                # import-pack rejects outside directory with 403
                imp_resp = await c.post(
                    "/api/stickers/import-pack",
                    headers=hdrs,
                    json={"pack_dir": str(outside_dir)},
                )
                assert imp_resp.status_code == 403

                # Full-width Unicode digits rejected for QQ endpoints
                aff_resp = await c.put(
                    "/api/memories/users/１２３４５/affinity",
                    headers=hdrs,
                    json={"affinity_score": 10, "affinity_locked": True},
                )
                assert aff_resp.status_code == 400
                ql_resp = await c.post(
                    "/api/napcat/quick-login",
                    headers=hdrs,
                    json={"uin": "１２３４５"},
                )
                assert ql_resp.status_code == 422
    finally:
        if outside_dir.exists():
            outside_dir.rmdir()


def test_napcat_webui_url_validator() -> None:
    assert NapCatConfig(webui_url="").webui_url == ""
    assert (
        NapCatConfig(webui_url="http://127.0.0.1:6099").webui_url
        == "http://127.0.0.1:6099"
    )
    for bad_url in (
        "file:///etc/passwd",
        "ftp://127.0.0.1:21",
        "http://user:pass@127.0.0.1:6099",
        "http://127.0.0.1:6099/api?foo=1",
        "http://127.0.0.1:6099/#frag",
        "http:///no-host",
    ):
        with pytest.raises(ValidationError):
            NapCatConfig(webui_url=bad_url)


@pytest.mark.asyncio
async def test_hot_reload_baseline_default_persona_and_standalone_mode(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    base_cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        webui=WebUIConfig(auth_token="tok-hot"),
    )
    save_config(base_cfg, cfg_path)

    # 1. session.default_persona_id is hot-reloadable via apply_hot_config
    after_persona = base_cfg.model_copy(deep=True)
    after_persona.session.default_persona_id = "custom_p1"
    assert config_change_requires_restart(base_cfg, after_persona) is False
    bot = SpectraBot(base_cfg.model_copy(deep=True))
    await bot.apply_hot_config(after_persona)
    assert bot.config.session.default_persona_id == "custom_p1"

    # 2. Runtime baseline prevents false restart_required=False on second hot-only save
    async def _on_saved(new_cfg: AppConfig) -> None:
        await bot.apply_hot_config(new_cfg)

    app_live = create_webui_app(
        base_cfg.webui,
        config_path=cfg_path,
        bot_running=True,
        on_config_saved=_on_saved,
    )
    hdrs = {"Authorization": "Bearer tok-hot"}
    async with app_live.test_app():
        c = app_live.test_client()
        payload = base_cfg.model_dump(mode="json")
        payload["llm"]["model"] = "gpt-5-changed"
        r1 = await (await c.put("/api/config", headers=hdrs, json=payload)).get_json()
        assert r1["restart_required"] is True
        assert r1["hot_reloaded"] is False

        # Second save only changes hot-reloadable dry_run -> MUST still require restart!
        payload["napcat"]["dry_run"] = True
        r2 = await (await c.put("/api/config", headers=hdrs, json=payload)).get_json()
        assert r2["restart_required"] is True
        assert r2["hot_reloaded"] is False

    # 3. Standalone mode (on_config_saved=None) returns hot_reloaded=False
    cfg_path2 = tmp_path / "standalone.json"
    save_config(base_cfg, cfg_path2)
    app_standalone = create_webui_app(
        base_cfg.webui,
        config_path=cfg_path2,
        bot_running=False,
        on_config_saved=None,
    )
    async with app_standalone.test_app():
        c2 = app_standalone.test_client()
        p = base_cfg.model_dump(mode="json")
        p["napcat"]["dry_run"] = True
        put_st = await (await c2.put("/api/config", headers=hdrs, json=p)).get_json()
        assert put_st["saved"] is True
        assert put_st["hot_reloaded"] is False

        dr_st = await (
            await c2.post("/api/napcat/dry-run", headers=hdrs, json={"dry_run": False})
        ).get_json()
        assert dr_st["ok"] is True
        assert dr_st["hot_reloaded"] is False

    # 4. Callback exception degrades gracefully (no 500 after disk write)
    async def _failing_cb(_cfg: AppConfig) -> None:
        raise RuntimeError("boom")

    app_fail = create_webui_app(
        base_cfg.webui,
        config_path=cfg_path2,
        bot_running=True,
        on_config_saved=_failing_cb,
    )
    async with app_fail.test_app():
        c3 = app_fail.test_client()
        p = base_cfg.model_dump(mode="json")
        p["napcat"]["dry_run"] = True
        resp = await c3.put("/api/config", headers=hdrs, json=p)
        assert resp.status_code == 200
        body = await resp.get_json()
        assert body["saved"] is True
        assert body["hot_reloaded"] is False
        assert body["restart_required"] is True


def test_frontend_strip_redundant_media_and_static_hygiene() -> None:
    root = Path(__file__).resolve().parent.parent / "spectra" / "static"
    js_path = root / "webui.js"
    css_path = root / "webui.css"
    js_text = js_path.read_text(encoding="utf-8")
    css_text = css_path.read_text(encoding="utf-8")

    # Static hygiene contract
    assert "innerHTML" not in js_text
    assert "res.json()" not in js_text
    assert "fieldSchema.x_secret === true" in js_text
    assert ".btn-danger {" in css_text
    assert ".persona-badge-danger {" in css_text
    assert "--bg-soft" not in css_text
    assert "--surface" not in css_text

    # Node runtime regression test for stripRedundantMediaText
    node_script = f"""
import {{ stripRedundantMediaText }} from {json.dumps(js_path.as_uri())};
import assert from "node:assert/strict";

// 1. Quote containing [图片] must be preserved while own captioned image is stripped
assert.equal(
  stripRedundantMediaText(
    "[回复 远野汉娜: [图片]] [图片: 二次元插画]",
    [{{ kind: "image", caption: "二次元插画" }}]
  ),
  "[回复 远野汉娜: [图片]]"
);

// 2. Bare [图片] in body must not steal captioned media slot
assert.equal(
  stripRedundantMediaText(
    "刚才那张 [图片] 很好看 [图片: 二次元插画]",
    [{{ kind: "image", caption: "二次元插画" }}]
  ),
  "刚才那张 [图片] 很好看"
);

// 3. Bare media item (empty caption) is still stripped cleanly
assert.equal(
  stripRedundantMediaText(
    "[回复 某人: [表情包]] [图片]",
    [{{ kind: "image", caption: "" }}]
  ),
  "[回复 某人: [表情包]]"
);

// 4. Unmatched bracket in caption must not half-strip and leave trailing garbage
assert.equal(
  stripRedundantMediaText(
    "[图片: 选项 1] 确认按钮]",
    [{{ kind: "image", caption: "选项 1] 确认按钮" }}]
  ),
  "[图片: 选项 1] 确认按钮]"
);

// 5. Generic placeholder caption [动画表情] is treated as bare and stripped cleanly
assert.equal(
  stripRedundantMediaText(
    "[动画表情]",
    [{{ kind: "sticker", sticker_id: 1, caption: "[动画表情]" }}]
  ),
  ""
);

// 6. Bare [擦边/色图] placeholder matches unconsumed nsfw media item
assert.equal(
  stripRedundantMediaText(
    "[擦边/色图]",
    [{{ kind: "nsfw", sha256: "abc", caption: "二次元泳装插画" }}]
  ),
  ""
);

// 7. Bare [图片] in normal prose is preserved when media has a real caption
assert.equal(
  stripRedundantMediaText(
    "我说了一句 [图片] 哈哈",
    [{{ kind: "image", caption: "二次元插画" }}]
  ),
  "我说了一句 [图片] 哈哈"
);
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stderr}\n{proc.stdout}"
