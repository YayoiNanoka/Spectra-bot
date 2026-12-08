"""Tests for PR #42: pure behavioral-layer user affinity system."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from spectra.affinity import (
    AFFINITY_TIER_LABELS,
    clamp_delta,
    clamp_score,
    make_affinity_snapshot,
    parse_affinity_delta,
    resolve_user_affinity,
    score_to_tier,
)
from spectra.config import AppConfig, config_change_requires_restart, save_config
from spectra.db import Database
from spectra.gate import EntryGate, GateDecision
from spectra.jev import JevDecision
from spectra.llm import LLMResponse
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, InboundPokeEvent
from spectra.personas import PersonaStore
from spectra.poke import PokeManager
from spectra.proactive import ProactiveChatScheduler
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.sessions import SessionStore
from spectra.webui import create_webui_app


def _inmsg(
    db_id: int,
    mid: str,
    gid: str | None,
    uid: str,
    text: str,
    *,
    mentioned: bool = False,
    ts: int = 100,
) -> InboundMessage:
    return InboundMessage(
        db_id=db_id,
        message_id=mid,
        self_id="bot",
        group_id=gid,
        user_id=uid,
        sender_name=uid,
        content=text,
        is_mentioned_bot=mentioned,
        starts_with_at_other=False,
        timestamp=ts,
    )


async def _drain_gate(gate: EntryGate) -> None:
    for _ in range(20):
        tasks = list(gate._tasks)
        if not tasks:
            return
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize(
    ("score", "expected_tier"),
    [
        (0, "estranged"),
        (14, "estranged"),
        (15, "stranger"),
        (29, "stranger"),
        (30, "familiar"),
        (59, "familiar"),
        (60, "close"),
        (99, "close"),
        (100, "trusted"),
        (120, "trusted"),
    ],
)
def test_score_to_tier_boundaries(score: int, expected_tier: str) -> None:
    tier = score_to_tier(score)
    assert tier == expected_tier
    assert AFFINITY_TIER_LABELS[tier] in {"疏离", "路人", "熟络", "亲近", "信赖"}


def test_clamp_parse_and_hot_reload_fields() -> None:
    assert AppConfig().affinity.default_score == 20
    assert (clamp_score(-10), clamp_score(0), clamp_score(120), clamp_score(999)) == (
        0,
        0,
        120,
        120,
    )
    assert (clamp_delta(-10), clamp_delta(-3), clamp_delta(0), clamp_delta(9)) == (
        -3,
        -3,
        0,
        3,
    )
    assert [
        parse_affinity_delta(v) for v in (5, -9, "+2", "-1", "bad", True, None)
    ] == [3, -3, 2, -1, 0, 0, 0]

    before = AppConfig()
    after = AppConfig.model_validate(
        {
            **before.model_dump(mode="json"),
            "affinity": {
                **before.affinity.model_dump(mode="json"),
                "enabled": False,
                "estranged_avoid_direct_prob": 0.8,
            },
        }
    )
    assert config_change_requires_restart(before, after) is False


async def test_memory_store_affinity_migration_lock_and_no_empty_rows(
    tmp_path: Path,
) -> None:
    cfg = AppConfig.model_validate(
        {"db": {"path": str(tmp_path / "bot.db")}, "access": {"owner_qq": "10001"}}
    )
    async with Database(cfg.db.path) as db:
        store = MemoryStore(db, cfg.memory)
        await store.init()
        await store.init()  # idempotent

        snap = await resolve_user_affinity(
            "20002",
            memory_store=store,
            access_config=cfg.access,
            affinity_config=cfg.affinity,
        )
        assert (snap.score, snap.tier, snap.tier_label, snap.locked) == (
            20,
            "stranger",
            "路人",
            False,
        )
        assert await store.get_user_profile("20002") is None

        assert await store.adjust_user_affinity("20002", 0) == (20, 20, False)
        assert await store.get_user_profile("20002") is None

        owner_snap = await resolve_user_affinity(
            "10001",
            memory_store=store,
            access_config=cfg.access,
            affinity_config=cfg.affinity,
        )
        assert (owner_snap.score, owner_snap.tier, owner_snap.locked) == (
            120,
            "trusted",
            True,
        )
        assert await store.get_user_profile("10001") is None

        assert await store.adjust_user_affinity("20002", 10) == (20, 23, True)
        prof = await store.set_user_affinity("20002", 80, locked=True)
        assert (prof.affinity_score, prof.affinity_locked) == (80, True)
        assert await store.adjust_user_affinity("20002", -3) == (80, 80, False)

        await store.set_user_affinity("10001", 95, locked=False)
        unlocked = await resolve_user_affinity(
            "10001",
            memory_store=store,
            access_config=cfg.access,
            affinity_config=cfg.affinity,
        )
        assert (unlocked.score, unlocked.tier, unlocked.locked) == (95, "close", False)

        await store.upsert_user_brief_profile("20002", "【称呼与性格】友好爱聊")
        await store.upsert_user_detailed_profile("20002", "【称呼与基本底色】很随和")
        pub_entry = await store.get_public_user_brief_entry("20002")
        priv_md = await store.render_private_profile("20002")
        assert pub_entry is not None
        for forbidden in ("好感", "80", "亲近", "affinity"):
            assert forbidden not in pub_entry[1] and forbidden not in priv_md

        # Existing row with affinity_updated_at IS NULL uses custom default_score.
        await store.upsert_user_brief_profile("20003", "新朋友")
        assert (await store.get_user_affinity("20003", default_score=50))[0] == 50
        assert await store.adjust_user_affinity("20003", 2, default_score=50) == (
            50,
            52,
            True,
        )


class _FakeSynthLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    async def complete(
        self, _messages: list[dict[str, Any]], **_kwargs: Any
    ) -> LLMResponse:
        return LLMResponse(content=self._responses.pop(0), model="fake-synth")


async def test_profile_synthesis_piggybacks_affinity_delta(tmp_path: Path) -> None:
    cfg = AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "bot.db")},
            "access": {"owner_qq": "99999"},
            "memory": {
                "enabled": True,
                "profile_synthesis_enabled": True,
                "min_group_messages_for_profile": 1,
                "min_group_observations_for_profile": 1,
                "min_user_observations_for_profile": 1,
                "min_private_messages_for_profile": 1,
                "min_private_observations_for_profile": 1,
            },
        }
    )
    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()

        await msg_store.append_message(
            group_id="g1",
            user_id="30001",
            sender_name="Alice",
            role="user",
            content="今天聊得很开心呀！",
            created_at=1_700_000_000,
        )
        await msg_store.append_message(
            group_id=None,
            user_id="30001",
            sender_name="Alice",
            role="user",
            content="私聊也谢谢你的建议！",
            created_at=1_700_000_010,
        )
        await mem_store.add_profile_observation(
            scope="group", group_id="g1", note="群里氛围友好", now=1_700_000_000
        )
        await mem_store.add_profile_observation(
            scope="user_public",
            group_id="g1",
            user_id="30001",
            aliases=["Alice"],
            note="发言友善热情",
            now=1_700_000_000,
        )
        await mem_store.add_profile_observation(
            scope="user_private",
            user_id="30001",
            note="私聊真诚致谢",
            now=1_700_000_010,
        )

        llm = _FakeSynthLLM(
            [
                json.dumps(
                    {
                        "group_profile": "【群定位与氛围】友好闲聊群",
                        "user_brief_updates": [
                            {
                                "user_id": "30001",
                                "brief_profile": "【称呼与性格】Alice，热情友善",
                                "affinity_delta": 10,
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "detailed_profile": "【称呼与基本底色】Alice，私聊真诚礼貌",
                        "affinity_delta": 2,
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        mgr = ProfileSynthesisManager(
            config=cfg,
            message_store=msg_store,
            memory_store=mem_store,
            llm_client=llm,  # type: ignore[arg-type]
            time_fn=lambda: 1_700_000_100.0,
        )
        report = await mgr.run_once(force=True)
        assert (report.groups_updated, report.private_users_updated) == (1, 1)

        score, locked, updated_at = await mem_store.get_user_affinity("30001")
        assert (score, locked) == (23, False) and updated_at is not None
        assert "好感" not in (await mem_store.render_private_profile("30001"))
        group_snap, _ = await mem_store.render_group_snapshot_with_top_users(
            "g1", ["30001"]
        )
        assert "好感" not in group_snap and "23" not in group_snap

        # owner_auto_lock=False with existing profile row (affinity_updated_at IS NULL):
        # +1 stays at 120 (not 21!), then -2 drops cleanly from 120 to 118.
        cfg.affinity.owner_auto_lock = False
        await mem_store.upsert_user_brief_profile("99999", "主人画像")
        await mgr._apply_affinity_delta("99999", 1, 1_700_000_200)
        assert (
            await resolve_user_affinity(
                "99999",
                memory_store=mem_store,
                access_config=cfg.access,
                affinity_config=cfg.affinity,
            )
        ).score == 120
        await mgr._apply_affinity_delta("99999", -2, 1_700_000_201)
        assert (await mem_store.get_user_affinity("99999", default_score=120))[0] == 118


class _FakeJevClient:
    def __init__(self, prob: float = 0.52) -> None:
        self.prob = prob
        self.thresholds: list[float | None] = []
        self.states: list[dict[str, Any]] = []

    async def evaluate(
        self,
        state: dict[str, Any],
        *,
        include_should_reply: bool = True,
        reply_threshold_override: float | None = None,
    ) -> JevDecision:
        self.states.append(state)
        self.thresholds.append(reply_threshold_override)
        thresh = (
            reply_threshold_override if reply_threshold_override is not None else 0.6
        )
        return JevDecision(
            should_reply=self.prob >= thresh if include_should_reply else True,
            reply_probability=self.prob,
            effort="default",
            high_effort_probability=0.1,
            degraded=False,
        )

    async def close(self) -> None:
        return None


async def test_gate_affinity_estranged_and_tier_thresholds(tmp_path: Path) -> None:
    cfg = AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "bot.db")},
            "jev": {
                "enabled": True,
                "base_url": "http://127.0.0.1:9",
                "api_key": "k",
                "model": "jev-test",
                "reply_threshold": 0.60,
            },
            "gate": {
                "group_debounce_sec": 0.0,
                "private_debounce_sec": 0.0,
                "proactive_mode": "on",
                "proactive_cooldown_sec": 0.0,
            },
            "affinity": {"enabled": True, "estranged_avoid_direct_prob": 0.5},
        }
    )
    scores = {"u_est": 10, "u_cls": 80}

    async def _noop_sleep(_sec: float) -> None:
        return None

    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        decisions: list[GateDecision] = []
        jev = _FakeJevClient(prob=0.52)
        rand_vals = iter([0.2, 0.8])
        gate = EntryGate(
            cfg,
            msg_store,
            jev_client=jev,  # type: ignore[arg-type]
            on_decision=decisions.append,
            affinity_resolver=lambda u: make_affinity_snapshot(u, scores.get(u, 20)),
            sleep_fn=_noop_sleep,
            rand_fn=lambda: next(rand_vals, 0.9),
        )
        try:
            for mid, gid, uid, txt, ment, ts in (
                ("m1", "g1", "u_est", "大家好", False, 100),
                ("m2", "g1", "u_est", "@Bot 你好", True, 101),
                ("m3", None, "u_est", "在吗", True, 102),
                ("m4", "g2", "u_cls", "今晚吃啥", False, 103),
            ):
                db_id = await msg_store.append_message(
                    group_id=gid,
                    user_id=uid,
                    sender_name=uid,
                    role="user",
                    content=txt,
                    created_at=ts,
                )
                await gate.submit(_inmsg(db_id, mid, gid, uid, txt, mentioned=ment))
                await _drain_gate(gate)

            assert decisions[0].reason == "filtered_affinity_avoid"
            assert decisions[1].reason == "filtered_affinity_avoid"
            assert (
                decisions[2].should_reply is True and decisions[2].reason == "private"
            )
            assert decisions[3].should_reply is True
            assert decisions[3].effective_threshold == pytest.approx(0.50)
            assert "affinity" not in json.dumps(jev.states[-1], ensure_ascii=False)
        finally:
            await gate.close()


async def test_gate_affinity_prob_fallback_multiplier(tmp_path: Path) -> None:
    cfg = AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "bot.db")},
            "gate": {
                "group_debounce_sec": 0.0,
                "proactive_mode": "on",
                "proactive_cooldown_sec": 0.0,
                "active_reply": {"possibility_reply": 0.2},
            },
            "affinity": {"enabled": True},
        }
    )

    async def _noop_sleep(_sec: float) -> None:
        return None

    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        decisions: list[GateDecision] = []
        gate = EntryGate(
            cfg,
            msg_store,
            on_decision=decisions.append,
            affinity_resolver=lambda u: make_affinity_snapshot(
                u, 110 if u == "u_tru" else 20
            ),
            sleep_fn=_noop_sleep,
            rand_fn=lambda: 0.30,
        )
        try:
            for idx, uid in enumerate(("u_str", "u_tru"), start=1):
                db_id = await msg_store.append_message(
                    group_id=f"g_p{idx}",
                    user_id=uid,
                    sender_name=uid,
                    role="user",
                    content="随便聊聊",
                    created_at=200 + idx,
                )
                await gate.submit(
                    _inmsg(db_id, f"mp{idx}", f"g_p{idx}", uid, "随便聊聊")
                )
                await _drain_gate(gate)
            assert decisions[0].reason == "filtered_prob_rejected"
            assert decisions[1].should_reply is True
            assert decisions[1].reason == "proactive_astrbot_prob"
        finally:
            await gate.close()


class _FakePokeAdapter:
    def __init__(self) -> None:
        self.pokes: list[tuple[str, str | None]] = []

    def get_cached_member_name(self, _gid: str | None, uid: str) -> str:
        return f"User-{uid}"

    async def send_poke(
        self, *, user_id: str, group_id: str | None = None, self_id: str | None = None
    ) -> bool:
        self.pokes.append((user_id, group_id))
        return True


async def test_poke_and_proactive_affinity_integration(tmp_path: Path) -> None:
    cfg = AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "bot.db")},
            "access": {"private_blacklist": ["u_blocked"]},
            "poke": {"enabled": True, "reverse_poke_probability": 0.25},
            "proactive": {
                "enabled": True,
                "include_owner": False,
                "target_users": ["u_est", "u_str"],
                "quiet_hours_start": 0,
                "quiet_hours_end": 0,
                "min_interval_minutes": 100,
                "max_interval_minutes": 100,
            },
            "affinity": {"enabled": True, "proactive_auto_include_min_tier": "close"},
            "sleep": {"enabled": False},
        }
    )
    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        persona_store = PersonaStore(db, prompts_dir=tmp_path / "prompts")
        await persona_store.init()
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()

        await mem_store.set_user_affinity("u_est", 5)
        await mem_store.set_user_affinity("u_str", 20)
        await mem_store.set_user_affinity("u_close", 70)
        await mem_store.set_user_affinity("u_blocked", 90)
        await mem_store.set_user_affinity("u_tru", 110)

        adapter = _FakePokeAdapter()
        pm = PokeManager(
            cfg.poke,
            affinity_config=cfg.affinity,
            affinity_resolver=lambda u: make_affinity_snapshot(
                u, 5 if u == "u_est" else 110
            ),
            clock_fn=lambda: 100.0,
            rand_fn=lambda: 0.40,
        )
        assert (
            await pm.handle_inbound_poke(
                InboundPokeEvent("bot", "g1", "u_est", "bot", 100),
                adapter=adapter,  # type: ignore[arg-type]
                message_store=msg_store,
                gate=None,
            )
            == "filtered_affinity_avoid"
        )
        assert (
            await pm.handle_inbound_poke(
                InboundPokeEvent("bot", "g1", "u_tru", "bot", 101),
                adapter=adapter,  # type: ignore[arg-type]
                message_store=msg_store,
                gate=None,
            )
            == "reversed"
        )
        assert adapter.pokes == [("u_tru", "g1")]

        sched = ProactiveChatScheduler(
            db,
            cfg,
            message_store=msg_store,
            session_store=session_store,
            persona_store=persona_store,
            llm_client=object(),  # type: ignore[arg-type]
            adapter=object(),  # type: ignore[arg-type]
            memory_store=mem_store,
            rand_fn=lambda: 0.0,
        )
        await sched.init()
        targets = await sched.resolve_target_users_async()
        assert "u_close" in targets and "u_blocked" not in targets

        now_ts = 1_700_000_000
        await sched.run_once(now_ts=now_ts)
        assert await sched.get_state("u_est") is None
        st_str = await sched.get_state("u_str")
        st_cls = await sched.get_state("u_close")
        assert st_str is not None and st_cls is not None
        assert st_str.next_trigger_at - now_ts == 6000
        assert st_cls.next_trigger_at - now_ts == 4200


async def test_webui_affinity_api(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig.model_validate(
        {
            "db": {"path": str(tmp_path / "bot.db")},
            "access": {"owner_qq": "10001"},
            "webui": {"auth_token": "secret-tok"},
        }
    )
    save_config(cfg, cfg_path)
    async with Database(cfg.db.path) as db:
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()
        await mem_store.upsert_user_brief_profile("10001", "主人公开简版")
        await mem_store.upsert_user_brief_profile("20002", "普通群友")

    app = create_webui_app(webui_config=cfg.webui, config_path=cfg_path)
    async with app.test_app() as test_app:
        client = test_app.test_client()
        assert (
            await client.put(
                "/api/memories/users/20002/affinity",
                json={"affinity_score": 50, "affinity_locked": False},
            )
        ).status_code == 401

        hdr = {"Authorization": "Bearer secret-tok"}
        assert (
            await client.put(
                "/api/memories/users/20002/affinity",
                headers={**hdr, "Origin": "https://evil.example"},
                json={"affinity_score": 50, "affinity_locked": False},
            )
        ).status_code == 403
        for path, payload in (
            (
                "/api/memories/users/abc/affinity",
                {"affinity_score": 50, "affinity_locked": False},
            ),
            (
                "/api/memories/users/20002/affinity",
                {"affinity_score": 999, "affinity_locked": False},
            ),
            (
                "/api/memories/users/20002/affinity",
                {"affinity_score": 50, "affinity_locked": "yes"},
            ),
            (
                "/api/memories/users/20002/affinity",
                {"affinity_score": True, "affinity_locked": False},
            ),
        ):
            assert (
                await client.put(path, headers=hdr, json=payload)
            ).status_code == 400

        r_ok = await client.put(
            "/api/memories/users/20002/affinity",
            headers=hdr,
            json={"affinity_score": 68, "affinity_locked": True},
        )
        assert r_ok.status_code == 200
        d_ok = await r_ok.get_json()
        assert (
            d_ok["affinity_score"],
            d_ok["affinity_tier"],
            d_ok["affinity_tier_label"],
            d_ok["affinity_locked"],
        ) == (68, "close", "亲近", True)

        r_mem = await client.get("/api/memories", headers=hdr)
        assert r_mem.status_code == 200
        by_uid = {u["user_id"]: u for u in (await r_mem.get_json())["users"]}
        assert (
            by_uid["10001"]["affinity_score"],
            by_uid["10001"]["affinity_locked"],
        ) == (
            120,
            True,
        )
        assert (
            by_uid["20002"]["affinity_score"],
            by_uid["20002"]["affinity_locked"],
        ) == (
            68,
            True,
        )


def test_webui_frontend_hygiene() -> None:
    webui_js = Path("spectra/static/webui.js").read_text(encoding="utf-8")
    assert "innerHTML" not in webui_js
    assert "res.json()" not in webui_js
    assert '"affinity"' in webui_js
