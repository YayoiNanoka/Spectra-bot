"""Regression tests for PR #51: NapCat QR stale guard and stuck recovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from spectra.config import AppConfig, NapCatConfig, WebUIConfig, save_config
from spectra.napcat_webui import (
    NapCatQRRefreshStuckError,
    NapCatWebUIClient,
    NapCatWebUIError,
)
from spectra.webui import create_webui_app

_STATIC_DIR = Path(__file__).resolve().parent.parent / "spectra" / "static"


@pytest.mark.asyncio
async def test_qr_age_tracking_stale_threshold_and_clear_on_login() -> None:
    now = [1000.0]
    qr_state: dict[str, Any] = {
        "isLogin": False,
        "isOffline": True,
        "loginPhase": "waiting_qrcode",
        "qrcodeurl": "https://ssl.ptlogin2.qq.com/qr?id=old",
        "loginError": "",
    }

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/auth/login":
            return httpx.Response(
                200, json={"code": 0, "data": {"Credential": "cred-1"}}
            )
        if req.url.path == "/api/QQLogin/CheckLoginStatus":
            return httpx.Response(200, json={"code": 0, "data": dict(qr_state)})
        return httpx.Response(404, json={"code": -1, "message": "not found"})

    cfg = NapCatConfig(webui_url="http://127.0.0.1:6099", webui_token="tok")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        nc = NapCatWebUIClient(cfg, client=hc, clock_fn=lambda: now[0])

        st0 = await nc.check_login_status()
        assert st0["qr_age_sec"] == 0
        assert st0["qr_possibly_stale"] is False

        now[0] += 149.0
        st1 = await nc.check_login_status()
        assert st1["qr_age_sec"] == 149
        assert st1["qr_possibly_stale"] is False

        now[0] += 1.0
        st2 = await nc.check_login_status()
        assert st2["qr_age_sec"] == 150
        assert st2["qr_possibly_stale"] is True

        # New QR resets age and stale flag
        qr_state["qrcodeurl"] = "https://ssl.ptlogin2.qq.com/qr?id=fresh"
        now[0] += 30.0
        st3 = await nc.check_login_status()
        assert st3["qr_age_sec"] == 0
        assert st3["qr_possibly_stale"] is False

        # Login clears QR tracking
        qr_state["isLogin"] = True
        qr_state["isOffline"] = False
        qr_state["qrcodeurl"] = ""
        st4 = await nc.check_login_status()
        assert st4["qr_age_sec"] is None
        assert st4["qr_possibly_stale"] is False
        assert nc._qr_last_url == ""


@pytest.mark.asyncio
async def test_refresh_qrcode_enforces_min_timeout_and_never_falls_back_on_error() -> (
    None
):
    recorded_timeouts: list[float] = []
    get_qr_called = False

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal get_qr_called
        if req.url.path == "/api/auth/login":
            return httpx.Response(
                200, json={"code": 0, "data": {"Credential": "cred-1"}}
            )
        if req.url.path == "/api/QQLogin/CheckLoginStatus":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "isLogin": False,
                        "isOffline": True,
                        "qrcodeurl": "https://ssl.ptlogin2.qq.com/qr?id=10h-old",
                    },
                },
            )
        if req.url.path == "/api/QQLogin/RefreshQRcode":
            timeout_ext = req.extensions.get("timeout", {})
            recorded_timeouts.append(float(timeout_ext.get("read", 0.0)))
            return httpx.Response(
                500, json={"code": -1, "message": "ErrType:1 ErrCode:1 timeout"}
            )
        if req.url.path == "/api/QQLogin/GetQQLoginQrcode":
            get_qr_called = True
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {"qrcode": "https://ssl.ptlogin2.qq.com/qr?id=10h-old"},
                },
            )
        return httpx.Response(404, json={"code": -1, "message": "not found"})

    # Default config timeout is 10.0s -> refresh_qrcode must bump to >= 15.0s
    cfg = NapCatConfig(
        webui_url="http://127.0.0.1:6099",
        webui_token="tok",
        webui_timeout_sec=10.0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        nc = NapCatWebUIClient(cfg, client=hc)
        await nc.check_login_status()
        with pytest.raises(NapCatQRRefreshStuckError) as exc_info:
            await nc.refresh_qrcode()
        assert exc_info.value.stale_unchanged is False
        assert exc_info.value.status_code == 500
        assert recorded_timeouts == [15.0]
        assert get_qr_called is False


@pytest.mark.asyncio
async def test_refresh_qrcode_detects_unchanged_qr_and_resets_on_new_qr() -> None:
    now = [500.0]
    current_qr = ["https://ssl.ptlogin2.qq.com/qr?id=v1"]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/auth/login":
            return httpx.Response(
                200, json={"code": 0, "data": {"Credential": "cred-1"}}
            )
        if req.url.path == "/api/QQLogin/CheckLoginStatus":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "isLogin": False,
                        "isOffline": True,
                        "qrcodeurl": current_qr[0],
                    },
                },
            )
        if req.url.path == "/api/QQLogin/RefreshQRcode":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {"qrcodeurl": current_qr[0], "restarting": False},
                },
            )
        return httpx.Response(404, json={"code": -1, "message": "not found"})

    cfg = NapCatConfig(
        webui_url="http://127.0.0.1:6099",
        webui_token="tok",
        webui_timeout_sec=20.0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        nc = NapCatWebUIClient(cfg, client=hc, clock_fn=lambda: now[0])
        await nc.check_login_status()
        now[0] += 200.0

        # Refresh returns the exact same URL -> must raise stale_unchanged=True
        with pytest.raises(NapCatQRRefreshStuckError) as exc_info:
            await nc.refresh_qrcode()
        assert exc_info.value.stale_unchanged is True
        # Age must remain stale (not reset)
        st_still_stale = await nc.check_login_status()
        assert st_still_stale["qr_age_sec"] == 200
        assert st_still_stale["qr_possibly_stale"] is True

        # Now NapCat returns a genuinely new QR -> succeeds and resets age to 0
        current_qr[0] = "https://ssl.ptlogin2.qq.com/qr?id=v2"
        now[0] += 10.0
        res = await nc.refresh_qrcode()
        assert res["qrcodeurl"] == "https://ssl.ptlogin2.qq.com/qr?id=v2"
        assert res["restarting"] is False
        assert res["qr_age_sec"] == 0
        assert res["qr_possibly_stale"] is False


class _StuckFakeWebUI:
    def __init__(self, *, mode: str = "stuck_unchanged") -> None:
        self.mode = mode
        self.auto_qq_updates: list[str] = []
        self.restarts = 0

    def is_configured(self) -> bool:
        return True

    async def check_login_status(self) -> dict[str, Any]:
        return {
            "isLogin": False,
            "isOffline": True,
            "loginPhase": "waiting_qrcode",
            "qrLoginAccepted": False,
            "coreReady": True,
            "qrcodeurl": "https://ssl.ptlogin2.qq.com/qr?id=stale",
            "loginError": "",
            "qr_age_sec": 240,
            "qr_possibly_stale": True,
        }

    async def get_quick_login_list(self) -> list[dict[str, Any]]:
        return []

    async def get_auto_login_qq(self) -> str:
        return "10001"

    async def refresh_qrcode(self) -> dict[str, Any]:
        if self.mode == "stuck_unchanged":
            raise NapCatQRRefreshStuckError(
                "NapCat 登录通道未返回新二维码（二维码无变化，可能已卡死），"
                "请点击「切号 / 重启 NapCat」重置登录会话。",
                stale_unchanged=True,
            )
        if self.mode == "upstream_error":
            upstream = NapCatWebUIError("timeout", status_code=504)
            raise NapCatQRRefreshStuckError(
                "NapCat 刷新二维码失败",
                stale_unchanged=False,
                status_code=504,
            ) from upstream
        return {
            "qrcodeurl": "https://ssl.ptlogin2.qq.com/qr?id=new",
            "restarting": False,
            "qr_age_sec": 0,
            "qr_possibly_stale": False,
        }

    async def set_auto_login_qq(self, uin: str) -> None:
        self.auto_qq_updates.append(uin)

    async def restart_napcat(self) -> dict[str, Any]:
        self.restarts += 1
        return {"restarting": True}


@pytest.mark.asyncio
async def test_webui_napcat_status_and_refresh_stuck_409_and_auto_restart(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        webui=WebUIConfig(auth_token="tok-51"),
        napcat=NapCatConfig(webui_url="http://127.0.0.1:6099", webui_token="nc-tok"),
    )
    save_config(cfg, cfg_path)
    ui = _StuckFakeWebUI(mode="stuck_unchanged")
    app = create_webui_app(cfg.webui, config_path=cfg_path, napcat_webui=ui)  # type: ignore[arg-type]
    hdrs = {"Authorization": "Bearer tok-51"}

    async with app.test_app():
        c = app.test_client()

        # Cross-origin guard remains active on refresh endpoint
        csrf = await c.post(
            "/api/napcat/qrcode/refresh",
            headers={**hdrs, "Origin": "https://evil.example"},
        )
        assert csrf.status_code == 403

        # GET /api/napcat/status exposes qr_age_sec and qr_possibly_stale
        st = await c.get("/api/napcat/status", headers=hdrs)
        assert st.status_code == 200
        st_json = await st.get_json()
        assert st_json["qr_age_sec"] == 240
        assert st_json["qr_possibly_stale"] is True
        assert st_json["login_status"]["qr_age_sec"] == 240
        assert st_json["login_status"]["qr_possibly_stale"] is True

        # POST /api/napcat/qrcode/refresh returns 409 when stuck/unchanged
        stuck = await c.post("/api/napcat/qrcode/refresh", headers=hdrs)
        assert stuck.status_code == 409
        stuck_json = await stuck.get_json()
        assert stuck_json["ok"] is False
        assert stuck_json["stale_unchanged"] is True
        assert stuck_json["can_restart"] is True
        assert "卡死" in stuck_json["error"]

        # Upstream error returns 502 (never 200)
        ui.mode = "upstream_error"
        up_err = await c.post("/api/napcat/qrcode/refresh", headers=hdrs)
        assert up_err.status_code == 502
        up_json = await up_err.get_json()
        assert up_json["ok"] is False
        assert up_json["stale_unchanged"] is False
        assert up_json["can_restart"] is True

        # auto_restart_on_stuck=True restarts without clearing auto_login_qq
        ui.mode = "stuck_unchanged"
        auto = await c.post(
            "/api/napcat/qrcode/refresh",
            headers=hdrs,
            json={"auto_restart_on_stuck": True},
        )
        assert auto.status_code == 200
        auto_json = await auto.get_json()
        assert auto_json["ok"] is True
        assert auto_json["restarted"] is True
        assert ui.restarts == 1
        assert ui.auto_qq_updates == []

        # POST /api/napcat/restart with clear_auto_login=False preserves auto-login QQ
        rst = await c.post(
            "/api/napcat/restart",
            headers=hdrs,
            json={"clear_auto_login": False},
        )
        assert rst.status_code == 200
        assert ui.restarts == 2
        assert ui.auto_qq_updates == []

        # Genuine refresh returns 200 with ok=True and reset age
        ui.mode = "ok"
        ok = await c.post("/api/napcat/qrcode/refresh", headers=hdrs)
        assert ok.status_code == 200
        ok_json = await ok.get_json()
        assert ok_json["ok"] is True
        assert ok_json["has_qr"] is True
        assert ok_json["qr_age_sec"] == 0
        assert ok_json["qr_possibly_stale"] is False


def test_frontend_qr_stale_and_stuck_contract() -> None:
    js = (_STATIC_DIR / "webui.js").read_text(encoding="utf-8")
    css = (_STATIC_DIR / "webui.css").read_text(encoding="utf-8")
    html = (_STATIC_DIR / "webui.html").read_text(encoding="utf-8")

    # QR age hint & stale warning copy
    assert 'qrAgeHint.id = "napcat-qr-age-hint"' in js
    assert "napcat-qr-age-stale" in js
    assert "napcat-qr-age-stale" in css
    assert "可能已过期" in js

    # Refresh handler must check ok === true and handle 409/stale_unchanged
    assert "data.ok !== true" in js
    assert "res.status === 409" in js
    assert "stale_unchanged" in js
    assert "检测到登录通道卡死 — 一键重置 NapCat 会话" in js
    assert "clear_auto_login: false" in js

    # Security hygiene: no innerHTML/raw .json() in NapCat QR code, no inline handlers
    refresh_idx = js.index("async function handleNapcatRefreshQr")
    restart_idx = js.index("async function handleNapcatQuickLogin")
    assert "innerHTML" not in js[refresh_idx:restart_idx]
    assert ".json()" not in js[refresh_idx:restart_idx]
    assert "onclick=" not in html.lower()
