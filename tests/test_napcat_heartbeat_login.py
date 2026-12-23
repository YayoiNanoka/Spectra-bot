"""Tests for PR #37: QR generator, NapCat WebUI client, watchdog, and WebUI API."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from spectra.bot import SpectraBot
from spectra.config import (
    AppConfig,
    NapCatConfig,
    WebUIConfig,
    load_config,
    save_config,
)
from spectra.db import Database
from spectra.messages import MessageStore
from spectra.napcat import NapCatAdapter
from spectra.napcat_webui import NapCatWebUIClient, NapCatWebUIError
from spectra.qrcode_gen import (
    _ALIGNMENT_CENTERS,
    build_qr_blocks,
    encode_qr_matrix,
    render_qr_png,
    rs_syndromes,
)
from spectra.webui import create_webui_app


def _assert_finder(m: list[list[bool]], top: int, left: int) -> None:
    for dr in range(7):
        for dc in range(7):
            want = dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4)
            assert m[top + dr][left + dc] is want


@pytest.mark.parametrize(
    ("url", "ecc"),
    [
        ("https://qq.com", "M"),
        ("https://qq.com", "L"),
        (
            "https://ssl.ptlogin2.qq.com/jump?ptlang=2052&clientuin=123456789"
            "&u1=https%3A%2F%2Fqzone.qq.com%2F&pt_randsalt=2&pt_uistyle=40"
            "&daid=5&aid=549000912&sig=ABCDEF0123456789ABCDEF0123456789XYZ",
            "M",
        ),
    ],
)
def test_qrcode_gen_structure_rs_syndromes_and_png(url: str, ecc: str) -> None:
    version, blocks = build_qr_blocks(url.encode("utf-8"), ecc=ecc)  # type: ignore[arg-type]
    for data_cw, ec_cw in blocks:
        assert rs_syndromes(data_cw + ec_cw, len(ec_cw)) == [0] * len(ec_cw)

    matrix = encode_qr_matrix(url, ecc=ecc)  # type: ignore[arg-type]
    size = 21 + 4 * (version - 1)
    assert len(matrix) == size and all(len(row) == size for row in matrix)
    _assert_finder(matrix, 0, 0)
    _assert_finder(matrix, 0, size - 7)
    _assert_finder(matrix, size - 7, 0)
    assert matrix[4 * version + 9][8] is True
    if version >= 7:
        mid = _ALIGNMENT_CENTERS[version][1]
        for cy, cx in ((6, mid), (mid, 6)):
            assert matrix[cy][cx] is True and matrix[cy - 1][cx - 1] is False

    png = render_qr_png(url, scale=4, border=2, ecc=ecc)  # type: ignore[arg-type]
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(BytesIO(png)) as img:
        assert img.size == ((size + 4) * 4, (size + 4) * 4)


@pytest.mark.asyncio
async def test_napcat_webui_client_auth_retry_and_endpoints() -> None:
    login_count, unauth_once = 0, True

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal login_count, unauth_once
        p, auth, body = req.url.path, req.headers.get("Authorization", ""), req.read()
        if p == "/api/auth/login":
            login_count += 1
            assert hashlib.sha256(b"secret-tok.napcat").hexdigest() in body.decode()
            data = {"Credential": f"cred-{login_count}"}
            return httpx.Response(200, json={"code": 0, "data": data, "message": "ok"})
        if p == "/api/QQLogin/CheckLoginStatus":
            if unauth_once:
                unauth_once = False
                return httpx.Response(200, json={"code": -1, "message": "Unauthorized"})
            assert auth == "Bearer cred-2"
            data = {
                "isLogin": False,
                "isOffline": True,
                "loginPhase": "waiting_qrcode",
                "qrcodeurl": "https://ssl.ptlogin2.qq.com/qr?id=1",
                "loginError": "",
            }
            return httpx.Response(200, json={"code": 0, "data": data})
        routes: dict[str, dict[str, Any]] = {
            "/api/QQLogin/GetQQLoginInfo": {
                "code": 0,
                "data": {"uin": "10001", "nick": "Spectra", "online": True},
            },
            "/api/QQLogin/RefreshQRcode": {
                "code": 0,
                "data": {"qrcodeurl": "", "restarting": False},
            },
            "/api/QQLogin/GetQQLoginQrcode": {
                "code": 0,
                "data": {"qrcode": "https://ssl.ptlogin2.qq.com/qr?fallback=1"},
            },
            "/api/QQLogin/GetQuickLoginListNew": {"code": -2, "message": "legacy"},
            "/api/QQLogin/GetQuickLoginList": {
                "code": 0,
                "data": ["10001", {"uin": "20002", "nickName": "Alt"}],
            },
            "/api/QQLogin/GetQuickLoginQQ": {"code": 0, "data": "10001"},
            "/api/QQLogin/SetQuickLogin": {"code": -1, "message": "already online"},
            "/api/QQLogin/SetQuickLoginQQ": {"code": 0, "data": None},
            "/api/QQLogin/RestartNapCat": {"code": 0, "data": {"restarting": True}},
        }
        if p in routes:
            return httpx.Response(200, json=routes[p])
        return httpx.Response(404, json={"code": -1, "message": "not found"})

    cfg = NapCatConfig(webui_url="http://127.0.0.1:6099", webui_token="secret-tok")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        nc = NapCatWebUIClient(cfg, client=hc)
        assert nc.is_configured()
        assert (await nc.check_login_status())["loginPhase"] == "waiting_qrcode"
        assert login_count == 2
        assert (await nc.get_login_info())["nick"] == "Spectra"
        assert (await nc.refresh_qrcode())["qrcodeurl"].endswith("fallback=1")
        assert [x["uin"] for x in await nc.get_quick_login_list()] == ["10001", "20002"]
        assert await nc.get_auto_login_qq() == "10001"
        with pytest.raises(NapCatWebUIError, match="already online"):
            await nc.set_quick_login("10001")
        assert login_count == 2  # code=-1 business error must NOT re-login/retry
        await nc.set_auto_login_qq("")
        assert (await nc.restart_napcat())["restarting"] is True
        await nc.close()


class _FakeWS:
    closed = False

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True


class _FakeWebUI:
    def __init__(self, status: dict[str, Any], *, fail: bool = False) -> None:
        self.status, self.fail = status, fail
        self.quick_logins: list[str] = []
        self.auto_qq_updates: list[str] = []
        self.restarts: list[bool] = []

    def is_configured(self) -> bool:
        return True

    async def check_login_status(self) -> dict[str, Any]:
        if self.fail:
            raise NapCatWebUIError("connection refused")
        return dict(self.status)

    async def get_login_info(self) -> dict[str, Any]:
        return {"uin": "10001", "nick": "Bot", "online": True}

    async def get_qrcode(self) -> str:
        return str(self.status.get("qrcodeurl") or "")

    async def refresh_qrcode(self) -> dict[str, Any]:
        return {"qrcodeurl": self.status.get("qrcodeurl", ""), "restarting": False}

    async def get_quick_login_list(self) -> list[dict[str, Any]]:
        return [{"uin": "10001", "nickName": "Bot", "isAutoLogin": True}]

    async def get_auto_login_qq(self) -> str:
        return "10001"

    async def set_quick_login(self, uin: str) -> None:
        self.quick_logins.append(uin)

    async def set_auto_login_qq(self, uin: str) -> None:
        self.auto_qq_updates.append(uin)

    async def restart_napcat(self) -> dict[str, Any]:
        self.restarts.append(True)
        return {"restarting": True}


@pytest.mark.asyncio
async def test_napcat_heartbeat_watchdog_and_single_shot_quick_login(
    tmp_path: Path,
) -> None:
    now = [1000.0]
    cfg = AppConfig(napcat=NapCatConfig(heartbeat_timeout_sec=30.0))
    db = Database(tmp_path / "test.db")
    await db.connect()
    try:
        store = MessageStore(db)
        await store.init()
        adapter = NapCatAdapter(cfg, store, wall_clock_fn=lambda: now[0])
        await adapter.handle_lifecycle_event({"sub_type": "connect", "self_id": 10001})
        await adapter.handle_heartbeat_event(
            {"self_id": 10001, "status": {"online": True, "good": True}}
        )
        ws = _FakeWS()
        adapter.bot._wsr_api_clients = {10001: ws}  # type: ignore[attr-defined]
        snap = adapter.get_connection_status()
        assert (
            snap["ws_connected"]
            and snap["qq_online"]
            and snap["heartbeat_age_sec"] == 0.0
        )

        now[0] += 60.0

        async def _fail(action: str, **params: Any) -> Any:
            raise TimeoutError("ws hung")

        adapter._call_action = _fail  # type: ignore[method-assign]
        assert await adapter.run_health_check_once() == "kicked_stale_ws"
        assert ws.closed and adapter.get_connection_status()["reconnect_attempts"] == 1

        err_ui = _FakeWebUI(
            {"isLogin": False, "isOffline": True, "loginError": "需扫码"}
        )
        assert await adapter.run_health_check_once(err_ui) == "aborted_login_error"  # type: ignore[arg-type]
        assert err_ui.quick_logins == []
        assert (
            await adapter.run_health_check_once(err_ui)  # type: ignore[arg-type]
            == "quick_login_already_attempted"
        )

        await adapter.handle_heartbeat_event(
            {"self_id": 10001, "status": {"online": True}}
        )
        ok_ui = _FakeWebUI({"isLogin": False, "isOffline": True, "loginError": ""})
        assert await adapter.run_health_check_once(ok_ui) == "quick_login_triggered"  # type: ignore[arg-type]
        assert ok_ui.quick_logins == ["10001"]
        assert (
            await adapter.run_health_check_once(ok_ui)  # type: ignore[arg-type]
            == "quick_login_already_attempted"
        )
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_webui_napcat_routes_auth_qr_and_degradation(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        webui=WebUIConfig(auth_token="tok-37"),
        napcat=NapCatConfig(webui_url="http://127.0.0.1:6099", webui_token="nc-tok"),
    )
    save_config(cfg, cfg_path)
    schema = AppConfig.model_json_schema()
    assert schema["$defs"]["NapCatConfig"]["properties"]["webui_token"]["x_secret"]

    ui = _FakeWebUI(
        {
            "isLogin": False,
            "isOffline": True,
            "loginPhase": "waiting_qrcode",
            "qrcodeurl": "https://ssl.ptlogin2.qq.com/jump?id=37",
            "loginError": "",
        }
    )
    app = create_webui_app(cfg.webui, config_path=cfg_path, napcat_webui=ui)  # type: ignore[arg-type]
    hdrs = {"Authorization": "Bearer tok-37"}

    async with app.test_app():
        c = app.test_client()
        for m, p in (
            ("GET", "/api/napcat/status"),
            ("POST", "/api/napcat/qrcode/refresh"),
            ("GET", "/api/napcat/qrcode/image"),
            ("POST", "/api/napcat/quick-login"),
            ("POST", "/api/napcat/reconnect"),
            ("POST", "/api/napcat/restart"),
        ):
            assert (await c.open(p, method=m)).status_code == 401

        st = await c.get("/api/napcat/status", headers=hdrs)
        assert st.status_code == 200 and (await st.get_json())["webui_reachable"]

        qr = await c.get("/api/napcat/qrcode/image", headers=hdrs)
        assert qr.status_code == 200 and qr.mimetype == "image/png"
        assert (await qr.get_data()).startswith(b"\x89PNG\r\n\x1a\n")
        assert "no-store" in qr.headers.get("Cache-Control", "")

        bad = await c.post("/api/napcat/quick-login", headers=hdrs, json={"uin": "abc"})
        assert bad.status_code == 422
        ok = await c.post(
            "/api/napcat/quick-login", headers=hdrs, json={"uin": "10001"}
        )
        assert ok.status_code == 200 and ui.quick_logins == ["10001"]

        rst = await c.post(
            "/api/napcat/restart", headers=hdrs, json={"auto_login_uin": ""}
        )
        assert rst.status_code == 200 and ui.auto_qq_updates == [""] and ui.restarts

        ov = await c.get("/api/overview", headers=hdrs)
        assert ov.status_code == 200 and "napcat_connection" in (await ov.get_json())

        ui.fail = True
        deg = await c.get("/api/napcat/status", headers=hdrs)
        dj = await deg.get_json()
        assert (
            deg.status_code == 200 and not dj["webui_reachable"] and dj["webui_error"]
        )


def test_napcat_webui_url_default_and_explicit_disable() -> None:
    default_cfg = NapCatConfig()
    assert default_cfg.webui_url == "http://127.0.0.1:6099"
    assert NapCatWebUIClient(default_cfg).is_configured() is True

    disabled_cfg = NapCatConfig(webui_url="")
    assert disabled_cfg.webui_url == ""
    assert NapCatWebUIClient(disabled_cfg).is_configured() is False


@pytest.mark.asyncio
async def test_napcat_webui_client_update_config_hot_reloads_and_invalidates_cred() -> (
    None
):
    seen_calls: list[tuple[str, str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = req.read().decode("utf-8", errors="ignore")
        seen_calls.append((str(req.url), req.headers.get("Authorization", ""), body))
        if req.url.path == "/api/auth/login":
            if hashlib.sha256(b"tok-1.napcat").hexdigest() in body:
                return httpx.Response(
                    200, json={"code": 0, "data": {"Credential": "cred-1"}}
                )
            if hashlib.sha256(b"tok-2.napcat").hexdigest() in body:
                return httpx.Response(
                    200, json={"code": 0, "data": {"Credential": "cred-2"}}
                )
            return httpx.Response(401, json={"code": -1, "message": "bad token"})
        if req.url.path == "/api/QQLogin/CheckLoginStatus":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "isLogin": True,
                        "isOffline": False,
                        "loginPhase": "ready",
                    },
                },
            )
        return httpx.Response(404, json={"code": -1, "message": "not found"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        nc = NapCatWebUIClient(
            NapCatConfig(webui_url="http://127.0.0.1:6099", webui_token="tok-1"),
            client=hc,
        )
        assert nc.config_signature == ("http://127.0.0.1:6099", "tok-1", 10.0)
        assert (await nc.check_login_status())["isLogin"] is True
        assert nc._credential == "cred-1"

        # No-op update returns False and keeps credential
        assert (
            await nc.update_config(
                NapCatConfig(webui_url="http://127.0.0.1:6099/", webui_token="tok-1")
            )
            is False
        )
        assert nc._credential == "cred-1"

        # Changing URL + token invalidates credential and switches target immediately
        changed = await nc.update_config(
            NapCatConfig(
                webui_url="http://127.0.0.1:7099",
                webui_token="tok-2",
                webui_timeout_sec=15.0,
            )
        )
        assert changed is True
        assert nc._credential == ""
        assert nc.config_signature == ("http://127.0.0.1:7099", "tok-2", 15.0)
        assert (await nc.check_login_status())["isLogin"] is True
        assert seen_calls[-2][0] == "http://127.0.0.1:7099/api/auth/login"
        assert seen_calls[-1][0] == "http://127.0.0.1:7099/api/QQLogin/CheckLoginStatus"
        assert seen_calls[-1][1] == "Bearer cred-2"

        # Clearing URL disables client
        assert await nc.update_config(NapCatConfig(webui_url="")) is True
        assert nc.is_configured() is False


@pytest.mark.asyncio
async def test_hot_reload_put_config_and_bot_apply_hot_config(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    initial_cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        webui=WebUIConfig(auth_token="tok-39"),
        napcat=NapCatConfig(webui_url="", webui_token=""),
    )
    save_config(initial_cfg, cfg_path)

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/auth/login":
            return httpx.Response(
                200, json={"code": 0, "data": {"Credential": "cred-live"}}
            )
        if req.url.path == "/api/QQLogin/CheckLoginStatus":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "isLogin": True,
                        "isOffline": False,
                        "loginPhase": "ready",
                    },
                },
            )
        if req.url.path == "/api/QQLogin/GetQQLoginInfo":
            return httpx.Response(
                200, json={"code": 0, "data": {"uin": "10001", "nick": "Spectra"}}
            )
        return httpx.Response(200, json={"code": 0, "data": []})

    class _DummyAdapter:
        def __init__(self) -> None:
            self._quick_login_attempted_in_outage = True

        def reset_outage_reconnect_flag(self) -> None:
            self._quick_login_attempted_in_outage = False

        def get_connection_status(self) -> dict[str, Any]:
            return {
                "ws_connected": True,
                "qq_online": True,
                "self_id": "10001",
                "last_heartbeat_at": None,
                "heartbeat_age_sec": 1.0,
                "last_lifecycle_event": "connect",
                "reconnect_attempts": 0,
                "last_reconnect_at": None,
                "last_error": "",
                "auto_reconnect_enabled": True,
            }

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        nc_client = NapCatWebUIClient(initial_cfg.napcat, client=hc)
        dummy_adapter = _DummyAdapter()
        bot = SpectraBot(
            initial_cfg,
            adapter=dummy_adapter,  # type: ignore[arg-type]
            napcat_webui=nc_client,
        )
        app = create_webui_app(
            initial_cfg.webui,
            config_path=cfg_path,
            bot_running=True,
            adapter=dummy_adapter,  # type: ignore[arg-type]
            napcat_webui=nc_client,
            on_config_saved=bot.apply_hot_config,
        )
        hdrs = {"Authorization": "Bearer tok-39"}

        async with app.test_app():
            c = app.test_client()
            st0 = await (await c.get("/api/napcat/status", headers=hdrs)).get_json()
            assert st0["webui_configured"] is False

            # Hot-only update: webui_url + webui_token + dry_run + owner_qq
            payload = initial_cfg.model_dump(mode="json")
            payload["napcat"]["webui_url"] = "http://127.0.0.1:6099"
            payload["napcat"]["webui_token"] = "live-tok"
            payload["napcat"]["dry_run"] = True
            payload["napcat"]["dry_run_groups"] = ["12345"]
            payload["access"]["owner_qq"] = "999999"

            put_res = await c.put("/api/config", headers=hdrs, json=payload)
            assert put_res.status_code == 200
            put_body = await put_res.get_json()
            assert put_body["saved"] is True
            assert put_body["restart_required"] is False
            assert put_body["hot_reloaded"] is True

            # Bot in-memory config, adapter outage flag, and NapCat client all updated
            assert bot.config.napcat.dry_run is True
            assert bot.config.napcat.dry_run_groups == ["12345"]
            assert bot.config.access.owner_qq == "999999"
            assert dummy_adapter._quick_login_attempted_in_outage is False

            # Immediately querying /api/napcat/status uses the new config
            st1 = await (await c.get("/api/napcat/status", headers=hdrs)).get_json()
            assert st1["webui_configured"] is True
            assert st1["webui_reachable"] is True
            assert st1["dry_run"] is True
            assert st1["dry_run_groups"] == ["12345"]

            # Non-hot field change still reports restart_required=True
            payload["llm"]["model"] = "gpt-5-mini"
            put_res2 = await c.put("/api/config", headers=hdrs, json=payload)
            assert put_res2.status_code == 200
            put_body2 = await put_res2.get_json()
            assert put_body2["restart_required"] is True
            assert put_body2["hot_reloaded"] is False


@pytest.mark.asyncio
async def test_napcat_dry_run_quick_toggle_endpoint(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        webui=WebUIConfig(auth_token="tok-dry"),
        napcat=NapCatConfig(webui_url="", dry_run=False, dry_run_groups=[]),
    )
    save_config(cfg, cfg_path)
    applied: list[tuple[bool, list[str]]] = []

    async def _on_saved(new_cfg: AppConfig) -> None:
        applied.append((new_cfg.napcat.dry_run, list(new_cfg.napcat.dry_run_groups)))

    app = create_webui_app(
        cfg.webui,
        config_path=cfg_path,
        bot_running=True,
        on_config_saved=_on_saved,
    )
    hdrs = {"Authorization": "Bearer tok-dry"}

    async with app.test_app():
        c = app.test_client()
        # Auth protection
        unauth = await c.post("/api/napcat/dry-run", json={"dry_run": True})
        assert unauth.status_code == 401

        # Strict bool validation -> 400
        for bad_body in (
            {},
            {"dry_run": "true"},
            {"dry_run": 1},
            {"dry_run": None},
            {"dry_run": True, "dry_run_groups": "12345"},
            {"dry_run": True, "dry_run_groups": [12345]},
        ):
            bad = await c.post("/api/napcat/dry-run", headers=hdrs, json=bad_body)
            assert bad.status_code == 400

        # Valid toggle ON with dry_run_groups
        res_on = await c.post(
            "/api/napcat/dry-run",
            headers=hdrs,
            json={"dry_run": True, "dry_run_groups": [" 10001 ", ""]},
        )
        assert res_on.status_code == 200
        body_on = await res_on.get_json()
        assert body_on == {
            "ok": True,
            "dry_run": True,
            "dry_run_groups": ["10001"],
            "dry_run_overrides": {},
            "hot_reloaded": True,
            "restart_required": False,
        }
        assert load_config(cfg_path).napcat.dry_run is True
        assert load_config(cfg_path).napcat.dry_run_groups == ["10001"]
        assert applied == [(True, ["10001"])]

        # Overview and napcat/status both expose dry_run state
        ov = await (await c.get("/api/overview", headers=hdrs)).get_json()
        assert ov["dry_run"] is True and ov["dry_run_groups"] == ["10001"]
        st = await (await c.get("/api/napcat/status", headers=hdrs)).get_json()
        assert st["dry_run"] is True and st["dry_run_groups"] == ["10001"]

        # Toggle OFF preserves dry_run_groups when omitted
        res_off = await c.post(
            "/api/napcat/dry-run", headers=hdrs, json={"dry_run": False}
        )
        assert res_off.status_code == 200
        body_off = await res_off.get_json()
        assert body_off["dry_run"] is False
        assert body_off["dry_run_groups"] == ["10001"]
        assert applied[-1] == (False, ["10001"])


def test_webui_frontend_static_hygiene() -> None:
    root = Path(__file__).resolve().parent.parent / "spectra" / "static"
    js_text = (root / "webui.js").read_text(encoding="utf-8")
    html_text = (root / "webui.html").read_text(encoding="utf-8")
    assert "innerHTML" not in js_text and "res.json()" not in js_text
    assert 'id="overview-napcat-card"' in html_text
    assert 'id="overview-dry-run-toggle"' in html_text
    assert 'id="chat-dry-run-toggle"' in html_text
    assert "/api/napcat/status" in js_text and "/api/napcat/qrcode/image" in js_text
    assert "/api/napcat/dry-run" in js_text
    assert "去配置 NapCat 地址/Token" in js_text
