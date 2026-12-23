"""Tests for PR #47: full-width chatroom layout and per-group dry-run toggles."""

from __future__ import annotations

import re
from pathlib import Path

from spectra.config import (
    AppConfig,
    NapCatConfig,
    WebUIConfig,
    load_config,
    save_config,
)
from spectra.db import Database
from spectra.messages import MessageStore
from spectra.webui import create_webui_app

_REPO_ROOT = Path(__file__).resolve().parent.parent


async def test_api_napcat_dry_run_per_group_atomic_and_global(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        webui=WebUIConfig(auth_token="tok-pr47"),
        napcat=NapCatConfig(dry_run=False, dry_run_groups=["20002", "20002"]),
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
    hdrs = {"Authorization": "Bearer tok-pr47"}

    async with app.test_app():
        c = app.test_client()

        # 1. Per-group ON: appends new group, dedupes existing preserving order
        r1 = await c.post(
            "/api/napcat/dry-run",
            headers=hdrs,
            json={"group_id": " 10001 ", "group_dry_run": True},
        )
        assert r1.status_code == 200
        b1 = await r1.get_json()
        assert b1 == {
            "ok": True,
            "dry_run": False,
            "dry_run_groups": ["20002", "10001"],
            "dry_run_overrides": {},
            "hot_reloaded": True,
            "restart_required": False,
        }
        assert load_config(cfg_path).napcat.dry_run_groups == ["20002", "10001"]
        assert applied[-1] == (False, ["20002", "10001"])

        # 2. Idempotent per-group ON does not duplicate or reorder
        r2 = await c.post(
            "/api/napcat/dry-run",
            headers=hdrs,
            json={"group_id": "20002", "group_dry_run": True},
        )
        assert r2.status_code == 200
        b2 = await r2.get_json()
        assert b2["dry_run_groups"] == ["20002", "10001"]
        assert b2["restart_required"] is False

        # 3. Per-group OFF removes only the specified group
        r3 = await c.post(
            "/api/napcat/dry-run",
            headers=hdrs,
            json={"group_id": "20002", "group_dry_run": False},
        )
        assert r3.status_code == 200
        b3 = await r3.get_json()
        assert b3["dry_run"] is False
        assert b3["dry_run_groups"] == ["10001"]
        assert b3["restart_required"] is False
        assert load_config(cfg_path).napcat.dry_run_groups == ["10001"]

        # 4. Idempotent per-group OFF on absent group is a safe no-op
        r4 = await c.post(
            "/api/napcat/dry-run",
            headers=hdrs,
            json={"group_id": "99999", "group_dry_run": False},
        )
        assert r4.status_code == 200
        assert (await r4.get_json())["dry_run_groups"] == ["10001"]

        # 5. Global toggle preserves dry_run_groups and returns restart_required=False
        r5 = await c.post(
            "/api/napcat/dry-run",
            headers=hdrs,
            json={"dry_run": True},
        )
        assert r5.status_code == 200
        b5 = await r5.get_json()
        assert b5["dry_run"] is True
        assert b5["dry_run_groups"] == ["10001"]
        assert b5["restart_required"] is False

        # 6. Combined global + per-group toggle works atomically
        r6 = await c.post(
            "/api/napcat/dry-run",
            headers=hdrs,
            json={"dry_run": False, "group_id": "30003", "group_dry_run": True},
        )
        assert r6.status_code == 200
        b6 = await r6.get_json()
        assert b6["dry_run"] is False
        assert b6["dry_run_groups"] == ["10001", "30003"]
        assert b6["restart_required"] is False


async def test_api_napcat_dry_run_validation_auth_and_csrf(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(webui=WebUIConfig(auth_token="tok-sec"))
    save_config(cfg, cfg_path)

    app = create_webui_app(cfg.webui, config_path=cfg_path)
    hdrs = {"Authorization": "Bearer tok-sec"}

    async with app.test_app():
        c = app.test_client()

        # Missing auth -> 401
        unauth = await c.post(
            "/api/napcat/dry-run",
            json={"group_id": "10001", "group_dry_run": True},
        )
        assert unauth.status_code == 401

        # Cross-origin CSRF -> 403
        csrf = await c.post(
            "/api/napcat/dry-run",
            headers={**hdrs, "Origin": "https://evil.example"},
            json={"group_id": "10001", "group_dry_run": True},
        )
        assert csrf.status_code == 403

        # Invalid payloads -> 400
        bad_payloads = [
            {},
            {"dry_run_groups": ["10001"]},
            {"dry_run": "true"},
            {"dry_run": 1},
            {"group_id": "10001"},
            {"group_dry_run": True},
            {"group_id": "", "group_dry_run": True},
            {"group_id": "   ", "group_dry_run": True},
            {"group_id": "abc", "group_dry_run": True},
            {"group_id": "group:10001", "group_dry_run": True},
            {"group_id": "100 01", "group_dry_run": True},
            {"group_id": "1" * 33, "group_dry_run": True},
            {"group_id": 10001, "group_dry_run": True},
            {"group_id": "10001", "group_dry_run": "true"},
            {"group_id": "10001", "group_dry_run": 1},
            {"group_id": "10001", "group_dry_run": None},
        ]
        for body in bad_payloads:
            res = await c.post("/api/napcat/dry-run", headers=hdrs, json=body)
            assert res.status_code == 400, (
                f"Expected 400 for {body!r}, got {res.status_code}"
            )


async def test_api_chats_syncs_with_per_group_and_global_dry_run(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(webui=WebUIConfig(auth_token="tok-chats"))
    cfg.db.path = db_path
    cfg.napcat.dry_run = False
    cfg.napcat.dry_run_groups = []
    save_config(cfg, cfg_path)

    db = Database(db_path)
    await db.connect()
    try:
        store = MessageStore(db)
        await store.init()
        await store.append_message(
            group_id="10001",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="群1消息",
            created_at=1000,
        )
        await store.append_message(
            group_id="20002",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="群2消息",
            created_at=1001,
        )
        await store.append_message(
            group_id=None,
            user_id="30003",
            sender_name="Carol",
            role="user",
            content="私聊消息",
            created_at=1002,
        )
    finally:
        await db.close()

    app = create_webui_app(cfg.webui, config_path=cfg_path)
    hdrs = {"Authorization": "Bearer tok-chats"}

    async def _fetch_dry_map(client) -> dict[str, bool]:
        resp = await client.get("/api/chats", headers=hdrs)
        assert resp.status_code == 200
        data = await resp.get_json()
        return {s["session_key"]: bool(s["is_dry_run"]) for s in data["sessions"]}

    async with app.test_app():
        c = app.test_client()
        assert await _fetch_dry_map(c) == {
            "group:10001": False,
            "group:20002": False,
            "private:30003": False,
        }

        # Enable dry-run for group 10001 only
        r_on = await c.post(
            "/api/napcat/dry-run",
            headers=hdrs,
            json={"group_id": "10001", "group_dry_run": True},
        )
        assert r_on.status_code == 200
        assert await _fetch_dry_map(c) == {
            "group:10001": True,
            "group:20002": False,
            "private:30003": False,
        }

        # Enable global dry-run -> all sessions dry-run
        r_glob = await c.post(
            "/api/napcat/dry-run",
            headers=hdrs,
            json={"dry_run": True},
        )
        assert r_glob.status_code == 200
        assert await _fetch_dry_map(c) == {
            "group:10001": True,
            "group:20002": True,
            "private:30003": True,
        }

        # Disable global dry-run -> group 10001 remains dry-run
        r_glob_off = await c.post(
            "/api/napcat/dry-run",
            headers=hdrs,
            json={"dry_run": False},
        )
        assert r_glob_off.status_code == 200
        assert await _fetch_dry_map(c) == {
            "group:10001": True,
            "group:20002": False,
            "private:30003": False,
        }

        # Disable group 10001 -> all live
        r_off = await c.post(
            "/api/napcat/dry-run",
            headers=hdrs,
            json={"group_id": "10001", "group_dry_run": False},
        )
        assert r_off.status_code == 200
        assert await _fetch_dry_map(c) == {
            "group:10001": False,
            "group:20002": False,
            "private:30003": False,
        }


def test_pr47_frontend_fullwidth_and_dryrun_contracts() -> None:
    static_dir = _REPO_ROOT / "spectra" / "static"
    html_text = (static_dir / "webui.html").read_text(encoding="utf-8")
    css_text = (static_dir / "webui.css").read_text(encoding="utf-8")
    js_text = (static_dir / "webui.js").read_text(encoding="utf-8")

    # Security / hygiene
    assert "innerHTML" not in js_text
    assert "res.json()" not in js_text

    # HTML elements for global + per-group dry-run
    assert 'id="overview-dry-run-toggle"' in html_text
    assert 'id="chat-dry-run-toggle"' in html_text
    assert 'id="chat-group-dry-run-toggle"' in html_text
    assert 'id="chat-private-dry-run-hint"' in html_text
    assert "全局 Dry-Run" in html_text

    # CSS full-width chats layout
    assert ".main-pane.is-chats-page" in css_text
    assert ".editor-view.chats-view" in css_text
    assert re.search(
        r"\.editor-view\.chats-view\s*\{[^}]*max-width:\s*none;[^}]*margin:\s*0;[^}]*width:\s*100%;[^}]*height:\s*100vh;[^}]*max-height:\s*100vh;",
        css_text,
        re.S,
    )
    assert re.search(
        r"\.chat-workspace\s*\{[^}]*border:\s*none;\s*border-radius:\s*0;",
        css_text,
        re.S,
    )
    assert re.search(
        r"@media\s*\(max-width:\s*900px\)\s*\{.*?\.main-pane\.is-chats-page\s*\{[^}]*padding:\s*0;",
        css_text,
        re.S,
    )
    assert ".dry-run-group-toggle" in css_text

    # JS contracts
    assert 'classList.toggle("is-chats-page", page === "chats")' in js_text
    assert "handleToggleGroupDryRun" in js_text
    assert "renderGroupDryRunToggle" in js_text
    assert "syncChatSessionsDryRunFlags" in js_text
    assert "group_dry_run" in js_text
    assert "全局 Dry-Run 生效中" in js_text
