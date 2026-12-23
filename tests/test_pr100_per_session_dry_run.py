"""Tests for PR #100: per-session bidirectional dry-run overrides & WebUI controls."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from spectra.bot import SpectraBot
from spectra.config import (
    HOT_RELOAD_NAPCAT_FIELDS,
    AccessConfig,
    AppConfig,
    NapCatConfig,
    WebUIConfig,
    load_config,
    normalize_dry_run_session_key,
    save_config,
)
from spectra.db import Database
from spectra.eval_replay import _prepare_replay_config
from spectra.gate import EntryGate
from spectra.messages import MessageStore
from spectra.napcat import InboundPokeEvent, NapCatAdapter
from spectra.owner_channel import (
    OwnerChannel,
    OwnerOutboundMessage,
    QQOwnerTransport,
)
from spectra.poke import PokeManager
from spectra.webui import create_webui_app

# ---------------------------------------------------------------------------
# 1. NapCatConfig.dry_run_overrides & is_dry_run truth table
# ---------------------------------------------------------------------------


def test_normalize_dry_run_session_key_and_validation() -> None:
    assert normalize_dry_run_session_key("group:10001") == "group:10001"
    assert normalize_dry_run_session_key("  GROUP : 10001 ") == "group:10001"
    assert normalize_dry_run_session_key(" Private:20002 ") == "private:20002"

    for bad in [
        "",
        "   ",
        "10001",
        "group:",
        "private:",
        "group:   ",
        "private:   ",
        "channel:10001",
        "group:100 01",
        "private:200\n02",
        f"group:{'1' * 65}",
    ]:
        with pytest.raises(ValueError):
            normalize_dry_run_session_key(bad)

    # Pydantic validator normalizes keys and rejects invalid keys or non-bool values
    cfg = NapCatConfig(
        dry_run_overrides={" GROUP:10001 ": False, "private:20002": True}
    )
    assert cfg.dry_run_overrides == {"group:10001": False, "private:20002": True}

    with pytest.raises(ValidationError):
        NapCatConfig(dry_run_overrides={"bad:1": False})

    with pytest.raises(ValidationError):
        NapCatConfig(dry_run_overrides={"group:10001": "false"})  # type: ignore[dict-item]

    with pytest.raises(ValidationError):
        NapCatConfig(dry_run_overrides={"group:10001": 0})  # type: ignore[dict-item]

    assert "dry_run_overrides" in HOT_RELOAD_NAPCAT_FIELDS


def test_is_dry_run_full_truth_table() -> None:
    # Global dry_run=True: only explicit False overrides go live
    cfg_global_on = NapCatConfig(
        dry_run=True,
        dry_run_groups=["30003"],
        dry_run_overrides={
            "group:10001": False,
            "group:30003": False,
            "private:20002": False,
            "group:40004": True,
            "private:50005": True,
        },
    )
    assert cfg_global_on.is_dry_run(None) is True
    assert cfg_global_on.is_dry_run("10001") is False
    assert cfg_global_on.is_dry_run("30003") is False  # override wins over legacy list
    assert cfg_global_on.is_dry_run("40004") is True
    assert cfg_global_on.is_dry_run("99999") is True
    assert cfg_global_on.is_dry_run(None, user_id="20002") is False
    assert cfg_global_on.is_dry_run(None, user_id="50005") is True
    assert cfg_global_on.is_dry_run(None, user_id="88888") is True
    assert cfg_global_on.is_dry_run(session_key="group:10001") is False
    assert cfg_global_on.is_dry_run(session_key="private:20002") is False
    assert cfg_global_on.is_dry_run(session_key="private:88888") is True

    # Global dry_run=False: legacy dry_run_groups + explicit overrides
    cfg_global_off = NapCatConfig(
        dry_run=False,
        dry_run_groups=["10001", "30003"],
        dry_run_overrides={
            "group:30003": False,  # override beats legacy list
            "group:40004": True,
            "private:20002": True,
            "private:50005": False,
        },
    )
    assert cfg_global_off.is_dry_run(None) is False
    assert cfg_global_off.is_dry_run("10001") is True  # legacy dry_run_groups
    assert cfg_global_off.is_dry_run("30003") is False  # override beats legacy
    assert cfg_global_off.is_dry_run("40004") is True
    assert cfg_global_off.is_dry_run("99999") is False
    assert cfg_global_off.is_dry_run(None, user_id="20002") is True
    assert cfg_global_off.is_dry_run(None, user_id="50005") is False
    assert cfg_global_off.is_dry_run(None, user_id="88888") is False
    assert cfg_global_off.is_dry_run(session_key="group:10001") is True
    assert cfg_global_off.is_dry_run(session_key="private:20002") is True


def test_config_example_and_eval_replay_isolation(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    example_path = repo_root / "config.example.json"
    regenerated = tmp_path / "config.example.json"
    save_config(AppConfig(), regenerated)
    assert example_path.read_text(encoding="utf-8") == regenerated.read_text(
        encoding="utf-8"
    )

    base_cfg = AppConfig(
        napcat=NapCatConfig(
            dry_run=True,
            dry_run_groups=["10001"],
            dry_run_overrides={"group:10001": False, "private:20002": False},
        )
    )
    replay_cfg = _prepare_replay_config(base_cfg, run_dir=tmp_path / "replay_run")
    assert replay_cfg.napcat.dry_run is False
    assert replay_cfg.napcat.dry_run_groups == []
    assert replay_cfg.napcat.dry_run_overrides == {}


# ---------------------------------------------------------------------------
# 2. Backend adapter, OwnerChannel, PokeManager, and hot-reload Gate clearing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_napcat_adapter_per_session_dry_run_routing(tmp_path: Path) -> None:
    cfg = AppConfig(
        napcat=NapCatConfig(
            dry_run=True,
            dry_run_overrides={
                "group:10001": False,
                "private:20002": False,
            },
        )
    )
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        adapter = NapCatAdapter(cfg, msg_store)
        calls: list[tuple[str, dict[str, Any]]] = []

        async def _fake_call_action(action: str, **params: Any) -> dict[str, Any]:
            calls.append((action, params))
            return {"message_id": 100 + len(calls)}

        adapter._call_action = _fake_call_action  # type: ignore[method-assign]

        # 1. Allowed group 10001 -> live send + persisted with is_dry_run=False
        db_id_g_live = await adapter.send_reply(
            "hello live group", group_id="10001", user_id="999"
        )
        assert db_id_g_live is not None
        assert any(a == "send_group_msg" for a, _ in calls)

        # 2. Non-allowed group 10002 -> suppressed, persisted with is_dry_run=True
        before = len(calls)
        db_id_g_dry = await adapter.send_reply(
            "hello dry group", group_id="10002", user_id="999"
        )
        assert db_id_g_dry is not None
        assert len(calls) == before

        # 3. Allowed private 20002 -> live send + poke + sticker
        before = len(calls)
        await adapter.send_reply("hello live dm", group_id=None, user_id="20002")
        await adapter.send_poke(group_id=None, user_id="20002")
        await adapter.send_sticker("file:///tmp/a.gif", group_id=None, user_id="20002")
        new_actions = [a for a, _ in calls[before:]]
        assert "send_private_msg" in new_actions
        assert "send_poke" in new_actions

        # 4. Non-allowed private 20003 -> suppressed
        before = len(calls)
        await adapter.send_reply("hello dry dm", group_id=None, user_id="20003")
        await adapter.send_poke(group_id=None, user_id="20003")
        await adapter.send_sticker("file:///tmp/a.gif", group_id=None, user_id="20003")
        assert len(calls) == before

        # 5. Global signature stays suppressed when global dry_run=True
        before = len(calls)
        assert await adapter.set_self_longnick("new sig") is True
        assert len(calls) == before

        # Verify persisted DB flags
        live_dm = await msg_store.get_private_messages(
            "20002", limit=10, include_dry_run=False
        )
        assert len(live_dm) == 1
        assert live_dm[0].is_dry_run is False

        dry_dm_only = await msg_store.get_private_messages(
            "20003", limit=10, include_dry_run=False
        )
        assert dry_dm_only == []
        dry_dm_all = await msg_store.get_private_messages(
            "20003", limit=10, include_dry_run=True
        )
        assert len(dry_dm_all) == 1
        assert dry_dm_all[0].is_dry_run is True
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_owner_channel_respects_private_owner_override(tmp_path: Path) -> None:
    cfg = AppConfig(
        access=AccessConfig(owner_qq="77777"),
        napcat=NapCatConfig(
            dry_run=True,
            dry_run_overrides={"private:77777": False},
        ),
    )
    db = Database(tmp_path / "owner.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        adapter = NapCatAdapter(cfg, msg_store)
        sent_actions: list[str] = []

        async def _fake_call_action(action: str, **params: Any) -> dict[str, Any]:
            sent_actions.append(action)
            return {"message_id": 500}

        adapter._call_action = _fake_call_action  # type: ignore[method-assign]

        transport = QQOwnerTransport(adapter=adapter, config=cfg)
        channel = OwnerChannel(config=cfg, message_store=msg_store)
        channel.register_transport(transport, primary=True)

        assert transport._is_dry_run() is False
        assert channel._is_dry_run() is False

        res_live = await channel.send_direct(
            OwnerOutboundMessage(kind="diary_brief", text="早安主人")
        )
        assert res_live.ok is True
        assert res_live.dry_run is False
        assert sent_actions == ["send_private_msg"]

        # Remove override -> owner notifications become dry_run=True again
        cfg.napcat.dry_run_overrides = {}
        assert transport._is_dry_run() is True
        assert channel._is_dry_run() is True

        res_dry = await channel.send_direct(
            OwnerOutboundMessage(kind="diary_brief", text="晚安主人")
        )
        assert res_dry.ok is True
        assert res_dry.dry_run is True
        assert sent_actions == ["send_private_msg"]  # no new live QQ send
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_poke_manager_private_poke_respects_override(tmp_path: Path) -> None:
    cfg = AppConfig(
        napcat=NapCatConfig(
            dry_run=True,
            dry_run_overrides={"private:20002": False},
        )
    )
    cfg.poke.enabled = True
    cfg.poke.reverse_poke_probability = 1.0
    db = Database(tmp_path / "poke.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        adapter = NapCatAdapter(cfg, msg_store)
        pokes: list[dict[str, Any]] = []

        async def _fake_call_action(action: str, **params: Any) -> dict[str, Any]:
            if action == "send_poke":
                pokes.append(params)
            return {}

        adapter._call_action = _fake_call_action  # type: ignore[method-assign]

        pm = PokeManager(cfg.poke, bot_name="Spectra", rand_fn=lambda: 0.0)
        now = int(time.time())
        status = await pm.handle_inbound_poke(
            InboundPokeEvent(
                group_id=None,
                user_id="20002",
                target_id="10000",
                self_id="10000",
                timestamp=now,
            ),
            adapter=adapter,
            message_store=msg_store,
            gate=None,
        )
        assert status == "reversed"
        assert len(pokes) == 1
        rows = await msg_store.get_private_messages(
            "20002", limit=10, include_dry_run=False
        )
        assert any(r.role == "assistant" and not r.is_dry_run for r in rows)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_hot_reload_clears_only_groups_exiting_dry_run(tmp_path: Path) -> None:
    cfg = AppConfig(
        napcat=NapCatConfig(dry_run=True, dry_run_overrides={}),
    )
    bot = SpectraBot(cfg)
    db = Database(tmp_path / "gate.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        gate = EntryGate(cfg, msg_store, jev_client=None)
        bot._gate = gate

        # Seed transient Gate runtime state for 3 groups under global dry_run=True
        for gid in ("10001", "20002", "30003"):
            gate._last_bot_reply_at[gid] = 1000.0
            gate._dry_run_backoff_until[gid] = 9999.0

        # 1. Global stays True, only group:10001 is exempted to live (False)
        next_cfg1 = cfg.model_copy(deep=True)
        next_cfg1.napcat.dry_run = True
        next_cfg1.napcat.dry_run_overrides = {"group:10001": False}
        await bot.apply_hot_config(next_cfg1)

        assert "10001" not in gate._last_bot_reply_at
        assert "10001" not in gate._dry_run_backoff_until
        assert "20002" in gate._last_bot_reply_at
        assert "30003" in gate._last_bot_reply_at

        # Give group:10001 live state, then flip global True -> False (30003 stays dry)
        gate._last_bot_reply_at["10001"] = 2000.0
        next_cfg2 = next_cfg1.model_copy(deep=True)
        next_cfg2.napcat.dry_run = False
        next_cfg2.napcat.dry_run_overrides = {
            "group:10001": False,
            "group:30003": True,
        }
        await bot.apply_hot_config(next_cfg2)

        # group:20002 transitioned dry -> live -> cleared
        assert "20002" not in gate._last_bot_reply_at
        # group:10001 was already live -> preserved
        assert gate._last_bot_reply_at.get("10001") == 2000.0
        # group:30003 remains dry -> preserved
        assert "30003" in gate._last_bot_reply_at
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. WebUI API & Frontend contract tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_webui_dry_run_overrides_api_and_chats(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "bot.db"
    cfg = AppConfig(
        webui=WebUIConfig(auth_token="tok-pr100"),
        napcat=NapCatConfig(
            dry_run=True,
            dry_run_groups=["10001"],
            dry_run_overrides={},
        ),
    )
    cfg.db.path = db_path
    save_config(cfg, cfg_path)

    db = Database(db_path)
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        await msg_store.append_message(
            group_id="10001",
            user_id="111",
            sender_name="Alice",
            role="user",
            content="hi group",
            created_at=1000,
        )
        await msg_store.append_message(
            group_id=None,
            user_id="20002",
            sender_name="Bob",
            role="user",
            content="hi dm",
            created_at=1001,
        )

        reloaded: list[dict[str, bool]] = []

        async def _on_saved(new_cfg: AppConfig) -> None:
            reloaded.append(dict(new_cfg.napcat.dry_run_overrides))

        app = create_webui_app(
            cfg.webui,
            config_path=cfg_path,
            bot_running=True,
            on_config_saved=_on_saved,
        )
        hdrs = {"Authorization": "Bearer tok-pr100"}

        async with app.test_app():
            c = app.test_client()

            # GET /api/napcat/dry-run
            g0 = await c.get("/api/napcat/dry-run", headers=hdrs)
            assert g0.status_code == 200
            d0 = await g0.get_json()
            assert d0["dry_run"] is True
            assert d0["dry_run_groups"] == ["10001"]
            assert d0["dry_run_overrides"] == {}

            # POST override=False on group:10001 -> exempts & cleans dry_run_groups
            r1 = await c.post(
                "/api/napcat/dry-run",
                headers=hdrs,
                json={"session_key": "group:10001", "override": False},
            )
            assert r1.status_code == 200
            b1 = await r1.get_json()
            assert b1["ok"] is True
            assert b1["dry_run"] is True
            assert b1["dry_run_groups"] == []
            assert b1["dry_run_overrides"] == {"group:10001": False}
            assert reloaded[-1] == {"group:10001": False}

            # POST override=False on private:20002
            r2 = await c.post(
                "/api/napcat/dry-run",
                headers=hdrs,
                json={"session_key": "private:20002", "override": False},
            )
            assert r2.status_code == 200
            b2 = await r2.get_json()
            assert b2["dry_run_overrides"] == {
                "group:10001": False,
                "private:20002": False,
            }

            # /api/overview, /api/napcat/status, /api/chats reflect overrides
            ov = await (await c.get("/api/overview", headers=hdrs)).get_json()
            assert ov["dry_run_overrides"] == {
                "group:10001": False,
                "private:20002": False,
            }
            st = await (await c.get("/api/napcat/status", headers=hdrs)).get_json()
            assert st["dry_run_overrides"] == {
                "group:10001": False,
                "private:20002": False,
            }
            chats = await (await c.get("/api/chats", headers=hdrs)).get_json()
            by_key = {s["session_key"]: s for s in chats["sessions"]}
            assert by_key["group:10001"]["is_dry_run"] is False
            assert by_key["group:10001"]["dry_run_override"] is False
            assert by_key["private:20002"]["is_dry_run"] is False
            assert by_key["private:20002"]["dry_run_override"] is False

            # POST override=None clears override -> returns to global dry_run=True
            r3 = await c.post(
                "/api/napcat/dry-run",
                headers=hdrs,
                json={"session_key": "private:20002", "override": None},
            )
            assert r3.status_code == 200
            assert (await r3.get_json())["dry_run_overrides"] == {"group:10001": False}
            chats2 = await (await c.get("/api/chats", headers=hdrs)).get_json()
            by_key2 = {s["session_key"]: s for s in chats2["sessions"]}
            assert by_key2["private:20002"]["is_dry_run"] is True
            assert by_key2["private:20002"]["dry_run_override"] is None

            # Whole-map update via dry_run_overrides
            r4 = await c.post(
                "/api/napcat/dry-run",
                headers=hdrs,
                json={
                    "dry_run": False,
                    "dry_run_overrides": {"private:20002": True},
                },
            )
            assert r4.status_code == 200
            b4 = await r4.get_json()
            assert b4["dry_run"] is False
            assert b4["dry_run_overrides"] == {"private:20002": True}
            assert load_config(cfg_path).napcat.dry_run_overrides == {
                "private:20002": True
            }

            # Validation errors -> 400
            for bad in [
                {"session_key": "group:10001"},
                {"override": False},
                {"session_key": "bad:10001", "override": False},
                {"session_key": "group:", "override": False},
                {"session_key": "private: 12 34", "override": False},
                {"session_key": "group:10001", "override": "false"},
                {"dry_run_overrides": ["group:10001"]},
                {"dry_run_overrides": {"bad:1": True}},
                {"dry_run_overrides": {"group:10001": 1}},
            ]:
                bad_res = await c.post("/api/napcat/dry-run", headers=hdrs, json=bad)
                assert bad_res.status_code == 400, f"Expected 400 for {bad!r}"

            # Replay mode with run_id -> 403 read-only
            assert (
                await c.post(
                    "/api/napcat/dry-run?run_id=run_demo",
                    headers=hdrs,
                    json={"session_key": "group:10001", "override": False},
                )
            ).status_code == 403
            assert (
                await c.post(
                    "/api/napcat/dry-run",
                    headers=hdrs,
                    json={
                        "run_id": "run_demo",
                        "session_key": "group:10001",
                        "override": False,
                    },
                )
            ).status_code == 403
    finally:
        await db.close()


def test_webui_static_zero_innerhtml_and_per_session_ui_contracts() -> None:
    static_dir = Path(__file__).resolve().parent.parent / "spectra" / "static"
    js_text = (static_dir / "webui.js").read_text(encoding="utf-8")
    css_text = (static_dir / "webui.css").read_text(encoding="utf-8")

    # Security: zero innerHTML / outerHTML / insertAdjacentHTML
    assert "innerHTML" not in js_text
    assert "outerHTML" not in js_text
    assert "insertAdjacentHTML" not in js_text

    # Per-session bidirectional UI labels & state classes
    assert "dryRunOverrides" in js_text
    assert "dry_run_overrides" in js_text
    assert "实盘真发" in js_text
    assert "静默（跟全局）" in js_text
    assert "实盘（跟全局）" in js_text
    assert "静默测试" in js_text
    assert "会话实盘" in js_text
    assert ".dry-run-group-toggle.dry-run-session-live" in css_text
    assert ".chat-mini-badge.is-live" in css_text
