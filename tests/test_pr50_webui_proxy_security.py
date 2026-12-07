"""Regression tests for PR #50 WebUI proxy CSRF, /api/meta minimization, and CSP."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from spectra.config import (
    AppConfig,
    StickerConfig,
    WebUIConfig,
    config_change_requires_restart,
    save_config,
)
from spectra.db import Database
from spectra.stickers import StickerStore
from spectra.webui import (
    _INDEX_HTML_CSP,
    _SANDBOX_MEDIA_CSP,
    _effective_request_scheme_and_host,
    create_webui_app,
)


def _make_tiny_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (90, 160, 220)).save(buf, format="PNG")
    return buf.getvalue()


def test_trust_proxy_headers_default_and_restart_required() -> None:
    default_cfg = AppConfig()
    assert default_cfg.webui.trust_proxy_headers is False

    updated_cfg = default_cfg.model_copy(
        update={
            "webui": default_cfg.webui.model_copy(update={"trust_proxy_headers": True})
        }
    )
    assert config_change_requires_restart(default_cfg, updated_cfg) is True


def test_effective_request_scheme_and_host_validation() -> None:
    req = SimpleNamespace(
        scheme="http",
        host="127.0.0.1:6200",
        headers={
            "X-Forwarded-Proto": "https, http",
            "X-Forwarded-Host": "Spectra.Yayoinanoka.com, proxy.internal:8080",
        },
    )
    assert _effective_request_scheme_and_host(req, trust_proxy_headers=False) == (
        "http",
        "127.0.0.1:6200",
    )
    assert _effective_request_scheme_and_host(req, trust_proxy_headers=True) == (
        "https",
        "spectra.yayoinanoka.com",
    )

    # Malformed proto/host values must fall back to request.scheme / request.host.
    for bad_proto in ("ftp", "javascript", "https://evil.com", " ", "ws"):
        bad_req = SimpleNamespace(
            scheme="http",
            host="127.0.0.1:6200",
            headers={"X-Forwarded-Proto": bad_proto},
        )
        assert _effective_request_scheme_and_host(
            bad_req, trust_proxy_headers=True
        ) == ("http", "127.0.0.1:6200")

    for bad_host in (
        "evil.com@spectra.yayoinanoka.com",
        "spectra.yayoinanoka.com/path",
        "spectra.yayoinanoka.com evil.com",
        "spectra.yayoinanoka.com:99999",
        "spectra.yayoinanoka.com?x=1",
        "spectra.yayoinanoka.com#frag",
        "",
        ", fallback.example",
    ):
        bad_req = SimpleNamespace(
            scheme="http",
            host="127.0.0.1:6200",
            headers={"X-Forwarded-Host": bad_host},
        )
        assert _effective_request_scheme_and_host(
            bad_req, trust_proxy_headers=True
        ) == ("http", "127.0.0.1:6200")


@pytest.mark.asyncio
async def test_same_origin_ignores_proxy_headers_when_disabled(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        webui=WebUIConfig(
            host="127.0.0.1",
            auth_token="proxy-secret",
            trust_proxy_headers=False,
        )
    )
    save_config(cfg, cfg_path)
    app = create_webui_app(cfg.webui, config_path=cfg_path)
    payload = cfg.model_dump(mode="json")

    async with app.test_app():
        client = app.test_client()
        resp = await client.post(
            "/api/config/validate",
            json=payload,
            headers={
                "Authorization": "Bearer proxy-secret",
                "Host": "spectra.yayoinanoka.com",
                "X-Forwarded-Proto": "https",
                "Origin": "https://spectra.yayoinanoka.com",
                "Sec-Fetch-Site": "same-origin",
            },
        )
        assert resp.status_code == 403


@pytest.mark.asyncio
async def test_same_origin_allows_trusted_https_proxy_and_blocks_attacks(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        webui=WebUIConfig(
            host="127.0.0.1",
            auth_token="proxy-secret",
            trust_proxy_headers=True,
        )
    )
    save_config(cfg, cfg_path)
    app = create_webui_app(cfg.webui, config_path=cfg_path)
    payload = cfg.model_dump(mode="json")
    auth = {"Authorization": "Bearer proxy-secret"}

    async with app.test_app():
        client = app.test_client()

        # 1. Valid HTTPS proxy with matching Host and Origin passes.
        ok_host = await client.post(
            "/api/config/validate",
            json=payload,
            headers={
                **auth,
                "Host": "spectra.yayoinanoka.com",
                "X-Forwarded-Proto": "https",
                "Origin": "https://spectra.yayoinanoka.com",
                "Sec-Fetch-Site": "same-origin",
            },
        )
        assert ok_host.status_code == 200

        # 2. Valid HTTPS proxy with X-Forwarded-Host overriding internal Host passes.
        ok_xfh = await client.post(
            "/api/config/validate",
            json=payload,
            headers={
                **auth,
                "Host": "127.0.0.1:6200",
                "X-Forwarded-Proto": "https, http",
                "X-Forwarded-Host": "spectra.yayoinanoka.com, 127.0.0.1:6200",
                "Origin": "https://spectra.yayoinanoka.com",
                "Sec-Fetch-Site": "none",
            },
        )
        assert ok_xfh.status_code == 200

        # 3. Matching Referer without Origin passes.
        ok_ref = await client.post(
            "/api/config/validate",
            json=payload,
            headers={
                **auth,
                "Host": "127.0.0.1:6200",
                "X-Forwarded-Proto": "https",
                "X-Forwarded-Host": "spectra.yayoinanoka.com",
                "Referer": "https://spectra.yayoinanoka.com/",
            },
        )
        assert ok_ref.status_code == 200

        # 4. Cross-origin Origin is still rejected with 403.
        evil_origin = await client.post(
            "/api/config/validate",
            json=payload,
            headers={
                **auth,
                "Host": "127.0.0.1:6200",
                "X-Forwarded-Proto": "https",
                "X-Forwarded-Host": "spectra.yayoinanoka.com",
                "Origin": "https://evil.attacker.example",
            },
        )
        assert evil_origin.status_code == 403

        # 5. Sec-Fetch-Site: cross-site is rejected even if Origin matches.
        cross_site = await client.post(
            "/api/config/validate",
            json=payload,
            headers={
                **auth,
                "Host": "spectra.yayoinanoka.com",
                "X-Forwarded-Proto": "https",
                "Origin": "https://spectra.yayoinanoka.com",
                "Sec-Fetch-Site": "cross-site",
            },
        )
        assert cross_site.status_code == 403

        # 6. Malformed X-Forwarded-Proto falls back to http and rejects https Origin.
        bad_proto = await client.post(
            "/api/config/validate",
            json=payload,
            headers={
                **auth,
                "Host": "spectra.yayoinanoka.com",
                "X-Forwarded-Proto": "javascript",
                "Origin": "https://spectra.yayoinanoka.com",
            },
        )
        assert bad_proto.status_code == 403

        # 7. Malformed X-Forwarded-Host (@ or /) falls back to Host and rejects.
        for bad_xfh in (
            "evil.com@spectra.yayoinanoka.com",
            "spectra.yayoinanoka.com/admin",
        ):
            bad_host_resp = await client.post(
                "/api/config/validate",
                json=payload,
                headers={
                    **auth,
                    "Host": "127.0.0.1:6200",
                    "X-Forwarded-Proto": "https",
                    "X-Forwarded-Host": bad_xfh,
                    "Origin": "https://spectra.yayoinanoka.com",
                },
            )
            assert bad_host_resp.status_code == 403


@pytest.mark.asyncio
async def test_api_meta_minimizes_unauthenticated_exposure(tmp_path: Path) -> None:
    cfg_path = tmp_path / "secret_dir" / "config.json"
    cfg_auth = AppConfig(webui=WebUIConfig(auth_token="meta-secret"))
    save_config(cfg_auth, cfg_path)

    app_auth = create_webui_app(
        cfg_auth.webui,
        config_path=cfg_path,
        bot_running=True,
    )
    async with app_auth.test_app():
        client = app_auth.test_client()

        # Unauthenticated request receives only minimal auth status.
        unauth = await client.get("/api/meta")
        assert unauth.status_code == 200
        assert await unauth.get_json() == {
            "auth_required": True,
            "authenticated": False,
        }
        raw_unauth = await unauth.get_data(as_text=True)
        assert "config_path" not in raw_unauth
        assert "secret_dir" not in raw_unauth
        assert "version" not in raw_unauth
        assert "bot_running" not in raw_unauth

        # Invalid Bearer token also receives only minimal auth status.
        wrong = await client.get(
            "/api/meta",
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert wrong.status_code == 200
        assert await wrong.get_json() == {
            "auth_required": True,
            "authenticated": False,
        }

        # Valid Bearer token receives full metadata.
        authed = await client.get(
            "/api/meta",
            headers={"Authorization": "Bearer meta-secret"},
        )
        assert authed.status_code == 200
        authed_body = await authed.get_json()
        assert authed_body["auth_required"] is True
        assert authed_body["authenticated"] is True
        assert authed_body["bot_running"] is True
        assert authed_body["config_path"] == str(cfg_path)
        assert isinstance(authed_body["version"], str) and authed_body["version"]

    # auth_required=False preserves full metadata without Authorization header.
    app_open = create_webui_app(
        WebUIConfig(host="127.0.0.1", auth_token=""),
        config_path=cfg_path,
        bot_running=False,
    )
    async with app_open.test_app():
        client = app_open.test_client()
        open_resp = await client.get("/api/meta")
        assert open_resp.status_code == 200
        open_body = await open_resp.get_json()
        assert open_body["auth_required"] is False
        assert open_body["authenticated"] is True
        assert open_body["bot_running"] is False
        assert open_body["config_path"] == str(cfg_path)
        assert isinstance(open_body["version"], str) and open_body["version"]


@pytest.mark.asyncio
async def test_index_csp_and_media_sandbox_csp(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    storage_dir = tmp_path / "stickers"
    save_config(AppConfig(stickers=StickerConfig(storage_dir=storage_dir)), cfg_path)

    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_tiny_png(), description="csp-test", use_vlm=False
        )
        assert rec is not None

        app = create_webui_app(
            WebUIConfig(host="127.0.0.1", auth_token="csp-token"),
            config_path=cfg_path,
            sticker_store=store,
        )
        async with app.test_app():
            client = app.test_client()
            index_resp = await client.get("/")
            assert index_resp.status_code == 200
            assert index_resp.headers["Content-Security-Policy"] == _INDEX_HTML_CSP

            media_resp = await client.get(
                f"/api/stickers/{rec.id}/image",
                headers={"Authorization": "Bearer csp-token"},
            )
            assert media_resp.status_code == 200
            assert media_resp.headers["Content-Security-Policy"] == _SANDBOX_MEDIA_CSP
