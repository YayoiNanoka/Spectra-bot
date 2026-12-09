"""Regression tests for PR #44 audit backend hardening fixes."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from spectra.affinity import AffinitySnapshot
from spectra.bot import SpectraBot
from spectra.config import AppConfig, NapCatConfig, VisionConfig
from spectra.db import Database
from spectra.diary import (
    DiaryManager,
    DiaryStore,
    SessionDiaryRecord,
    _extract_loose_subagent_json,
)
from spectra.gate import EntryGate, _SessionState
from spectra.jev import JevClient
from spectra.llm import AgentResult, LLMResponse, TokenUsage
from spectra.memory import MemoryStore, _compile_jargon_pattern, _dedupe_aliases
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, NapCatAdapter, OutboundSticker
from spectra.napcat_webui import NapCatWebUIClient
from spectra.owner_channel import OwnerChannel, OwnerDeliveryResult
from spectra.personas import PersonaStore
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.prompts import PromptLoader
from spectra.sessions import SessionStore
from spectra.signature import SignatureManager
from spectra.vision import ImageCaptioner, _is_vlm_refusal, _normalize_caption


class _QueueLLM:
    def __init__(self, replies: list[str]) -> None:
        self._replies, self.calls = list(replies), []

    async def chat_with_tools(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        self.calls.append({"messages": messages, **kw})
        txt = self._replies.pop(0) if self._replies else ""
        return AgentResult(
            content=txt, usage=TokenUsage(), steps=1, messages=list(messages)
        )

    run_tool_loop = chat_with_tools

    async def complete(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        self.calls.append({"messages": messages, **kw})
        return LLMResponse(self._replies.pop(0) if self._replies else "", TokenUsage())


def _j(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _cfg(tmp: Path, **extra: Any) -> AppConfig:
    base: dict[str, Any] = {"db": {"path": str(tmp / "b.db")}}
    base.update(extra)
    return AppConfig.model_validate(base)


async def test_diary_privacy_isolation_and_broken_json(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, access={"owner_qq": "99999"}, diary={"enabled": True})
    async with Database(cfg.db.path) as db:
        ms, ps, ds = MessageStore(db), PersonaStore(db), DiaryStore(db, cfg)
        await asyncio.gather(ms.init(), ps.init(), ds.init())
        loose = _extract_loose_subagent_json(
            '{"mood":"开心","summary":"他说"你好"然后笑了","highlights":[]}'
        )
        assert loose is not None and "你好" in loose["summary"]
        note = SessionDiaryRecord(
            *(1, "2026-05-01", "private:99999", None, "99999", 5, 0, 1.0, 1.0),
            *("安静", "主人私密心事：绝对不能公开", (), "", "", 100),
        )
        sup_ok = {
            "title": "私聊日",
            "mood": "平静",
            "tier": "ordinary",
            "public_diary": "",
            "private_diary": "只给主人看的秘密",
        }
        llm = _QueueLLM([_j(sup_ok), "{broken json with private_diary: 绝对不能泄密"])
        kw: dict[str, Any] = dict(diary_store=ds, message_store=ms, persona_store=ps)
        mgr = DiaryManager(db, cfg, llm_client=llm, **kw)  # type: ignore[arg-type]
        rec1 = await mgr._run_supervisor("2026-05-01", [note])
        rec2 = await mgr._run_supervisor("2026-05-01", [note])
        assert rec1.public_diary == "" and "秘密" in rec1.private_diary
        assert rec2.public_diary == ""
        keys = (
            "diary_date title mood tier public_diary "
            "private_diary owner_brief session_count"
        ).split()
        await ds.upsert_daily_diary(**{k: getattr(rec1, k) for k in keys})
        assert (
            await ds.render_fuzzy_impression(
                group_id="g1", is_owner=False, today_date="2026-05-02"
            )
            == ""
        )
        assert "秘密" in await ds.render_fuzzy_impression(
            group_id=None, is_owner=True, today_date="2026-05-02"
        )
        sig = SignatureManager(
            db,
            cfg,
            persona_store=ps,
            llm_client=llm,
            adapter=object(),  # type: ignore[arg-type]
        )
        assert await sig.update_from_diary(rec1) is None
        await ms.append_message(
            group_id="g1",
            user_id="1001",
            sender_name="A",
            role="user",
            content="hello",
            created_at=1_777_708_800,
        )
        bad = _QueueLLM(['{"mood":"开心","summary":"截断了没闭合', '{"summary":'])
        mgr_bad = DiaryManager(db, cfg, llm_client=bad, **kw)  # type: ignore[arg-type]
        assert await mgr_bad.generate_for_date("2026-05-02") is None
        assert "2026-05-02" not in await ds.get_empty_dates()


async def test_profile_synthesis_legacy_orphan_and_daily_cap(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path,
        access={"owner_qq": "99999"},
        affinity={"max_daily_delta": 3},
        memory={
            "enabled": True,
            "profile_synthesis_enabled": True,
            "min_group_messages_for_profile": 1,
            "min_group_observations_for_profile": 1,
            "min_user_observations_for_profile": 2,
            "min_private_messages_for_profile": 1,
            "min_private_observations_for_profile": 1,
        },
    )
    now_ts = 1_700_000_000
    async with Database(cfg.db.path) as db:
        ms, mem = MessageStore(db), MemoryStore(db, cfg.memory)
        await asyncio.gather(ms.init(), mem.init())
        await mem.patch_user_profile(
            "u1",
            add_aliases=["Alice"],
            topic_preferences="写代码",
            interaction_style="直爽",
            now=now_ts - 100,
        )
        for gid in ("g1", "g2"):
            await ms.append_message(
                group_id=gid,
                user_id="u1",
                sender_name="Alice",
                role="user",
                content="今天在群里聊写代码聊得很开心",
                created_at=now_ts,
            )
            await mem.add_profile_observation(
                scope="group", group_id=gid, note="热闹", now=now_ts
            )
            await mem.add_profile_observation(
                scope="user_public", group_id=gid, user_id="u1", note="活跃", now=now_ts
            )
        await mem.add_profile_observation(
            scope="user_public",
            group_id="g1",
            user_id="u_orphan",
            note="路过",
            now=now_ts - 15 * 86400,
        )
        llm = _QueueLLM(
            [
                _j(
                    {
                        "group_profile": f"群{i}",
                        "user_brief_updates": [
                            {"user_id": "u1", "brief_profile": "A", "affinity_delta": d}
                        ],
                    }
                )
                for i, d in ((1, 2), (2, 3))
            ]
        )
        mgr = ProfileSynthesisManager(
            config=cfg,
            message_store=ms,
            memory_store=mem,
            llm_client=llm,  # type: ignore[arg-type]
            time_fn=lambda: float(now_ts + 10),
        )
        await mgr.run_once(force=False)
        assert "写代码" in _j(llm.calls[0]["messages"])
        assert (await mem.get_user_affinity("u1"))[0] == 23
        rem = await mem.list_unconsumed_group_user_observations("g1")
        assert all(o.user_id != "u_orphan" for o in rem)


async def test_proactive_turn_and_owner_notify_no_double_send(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, access={"owner_qq": "99999"})
    async with Database(cfg.db.path) as db:
        ms = MessageStore(db)
        ss, ps = SessionStore(db, ms, cfg.session), PersonaStore(db)
        await asyncio.gather(ms.init(), ss.init(), ps.init())
        await ms.append_message(
            group_id="g0", user_id="2", sender_name="O", role="user", content="old"
        )
        mk: dict[str, Any] = dict(
            group_id=None, user_id="1001", sender_name="Bot", role="assistant"
        )
        m1 = await ms.append_message(**mk, content="早安", created_at=1_700_000_000)
        c1 = await ss.record_proactive_turn(
            "private:1001", message_id=m1, now=1_700_000_000
        )
        assert c1 is None and (await ss.min_protected_message_id() or 0) > 0
        m2 = await ms.append_message(**mk, content="次日早安", created_at=1_700_100_000)
        enq: list[Any] = []
        c2 = await ss.record_proactive_turn(
            "private:1001",
            message_id=m2,
            now=1_700_100_000,
            consolidator_enqueue=enq.append,
        )
        assert c2 is not None and c2.episode_id == 1 and len(enq) == 1
        row = await db.fetchone(
            "SELECT episode_id, episode_start_id FROM sessions WHERE session_key = ?",
            ("private:1001",),
        )
        assert row is not None and (row["episode_id"], row["episode_start_id"]) == (
            2,
            m2,
        )
        bot, sent = SpectraBot(cfg), []
        assert bot.get_session_lock("private:99999") is bot.get_session_lock(
            "private:99999"
        )

        class _BoomTrace:
            async def write(self, _e: Any) -> None:
                raise RuntimeError("disk full")

        class _StubT:
            name = "qq"
            is_available = staticmethod(lambda: True)

        class _StubOC(OwnerChannel):
            async def send_direct(self, msg: Any) -> OwnerDeliveryResult:
                sent.append(msg.text)
                return OwnerDeliveryResult(ok=True, transport="qq", message_db_id=1)

        bot._db, bot._message_store = db, ms
        bot._session_store, bot._persona_store = ss, ps
        bot._llm_client = _QueueLLM(["主人，任务完成啦"])  # type: ignore[assignment]
        bot._trace_logger = _BoomTrace()  # type: ignore[assignment]
        bot._owner_channel = _StubOC(config=cfg)
        bot._owner_channel.register_transport(_StubT())  # type: ignore[arg-type]
        bot._owner_channel.set_agent_turn_handler(bot._run_owner_notify_turn)
        res = await bot._owner_channel.notify("test", "done", fallback_text="NO_DOUBLE")
        assert res.ok is True and sent == ["主人，任务完成啦"]


async def test_napcat_webui_hot_reload_and_401_cas() -> None:
    logins, cred_v, gate, entered = 0, 0, asyncio.Event(), asyncio.Event()

    async def handler(req: httpx.Request) -> httpx.Response:
        nonlocal logins, cred_v
        if req.url.path == "/api/auth/login":
            logins, cred_v = logins + 1, cred_v + 1
            await asyncio.sleep(0.01)
            return httpx.Response(
                200, json={"code": 0, "data": {"Credential": f"c-{cred_v}"}}
            )
        if req.headers.get("Authorization") == "Bearer c-0":
            return httpx.Response(401, json={"code": 401, "message": "expired"})
        if str(req.url).startswith("http://old.local"):
            entered.set()
            await gate.wait()
        return httpx.Response(200, json={"code": 0, "data": {"isLogin": True}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        nc = NapCatWebUIClient(
            NapCatConfig(webui_url="http://old.local:6099", webui_token="t1"), client=hc
        )
        nc._credential, nc._credential_obtained_at = "c-0", nc._clock()
        nc._credential_sig = ("http://old.local:6099", "t1")
        t1 = asyncio.create_task(nc.check_login_status())
        t2 = asyncio.create_task(nc.check_login_status())
        await entered.wait()
        assert await nc.update_config(
            NapCatConfig(webui_url="http://new.local:6099", webui_token="t2")
        )
        gate.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert r1["isLogin"] and r2["isLogin"] and logins == 1


async def test_gate_and_napcat_partial_send_mute_persistence(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path,
        access={"owner_qq": "99999"},
        affinity={"estranged_avoid_direct_prob": 1.0},
        gate={
            "proactive_mode": "on",
            "active_reply": {"possibility_reply": 1.0},
            "refusal_cooldown_sec": 600.0,
            "proactive_cooldown_sec": 0.0,
        },
        napcat={"dry_run": False, "segmented_reply": {"enable": True}},
    )
    aff = {
        "bad": AffinitySnapshot("bad", 0, "estranged", "疏离", False),
        "good": AffinitySnapshot("good", 80, "close", "亲近", False),
        "99999": AffinitySnapshot("99999", 0, "estranged", "疏离", True),
    }
    decs: list[Any] = []
    now = 1_700_000_000.0
    async with Database(cfg.db.path) as db:
        ms = MessageStore(db)
        await ms.init()
        gate = EntryGate(
            cfg,
            ms,
            jev_client=JevClient(cfg.jev),
            on_decision=decs.append,
            affinity_resolver=lambda u: asyncio.sleep(0, result=aff.get(u)),
            rand_fn=lambda: 0.0,
        )

        def _im(
            i: int,
            gid: str | None,
            uid: str,
            txt: str,
            m: bool = False,
            s: bool = False,
        ) -> InboundMessage:
            return InboundMessage(
                db_id=i,
                message_id=f"m{i}",
                group_id=gid,
                user_id=uid,
                self_id="10000",
                sender_name=uid,
                content=txt,
                is_mentioned_bot=m,
                starts_with_at_other=False,
                timestamp=int(now),
                is_pure_sticker=s,
            )

        block_reason = gate.check_director_guardrails(
            "g1",
            (_im(1, "g1", "bad", "闭嘴", m=True),),
            batch_mentioned=True,
            target_user_id="bad",
            affinity=aff["bad"],
        )
        assert "g1" in gate._refusal_until and block_reason == "filtered_affinity_avoid"
        gate._refusal_until.clear()
        target_msg, _ = await gate._select_target_and_affinity(
            "g1",
            (_im(2, "g1", "good", "嗨"), _im(3, "g1", "bad", "[动画表情]", s=True)),
            False,
        )
        assert target_msg.user_id == "good"
        await gate._evaluate_and_dispatch(
            "private:99999", _SessionState(), (_im(4, None, "99999", "在吗"),)
        )
        assert decs[-1].should_reply

        adapter = NapCatAdapter(
            cfg, ms, sleep_fn=lambda _: asyncio.sleep(0), wall_clock_fn=lambda: now
        )
        await adapter.init_mute_store()
        n = 0

        async def flaky(**_kw: Any) -> str:
            nonlocal n
            n += 1
            if n == 1:
                return "mid-1"
            raise RuntimeError("drop")

        adapter._send_segments = flaky  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="drop") as ei:
            await adapter.send_reply(
                "第一句。第二句。",
                group_id="g1",
                user_id="1001",
                stickers=[OutboundSticker(file_uri="data:image/png;base64,AA==")],
            )
        assert getattr(ei.value, "partial_sent", False) is True
        rows = await ms.get_group_messages("g1", limit=10)
        assert len(rows) == 1 and rows[0].content == "第一句。"

        lgate, lstart = asyncio.Event(), asyncio.Event()

        async def slow_op(_g: str, _u: str, _r: dict[str, Any]) -> str:
            lstart.set()
            await lgate.wait()
            return "Admin"

        adapter._resolve_member_name = slow_op  # type: ignore[method-assign]
        ev = {
            "group_id": "g2",
            "self_id": "10000",
            "user_id": "10000",
            "operator_id": "888",
            "sub_type": "ban",
            "duration": 600,
        }
        bt = asyncio.create_task(adapter.handle_group_ban_event(ev))
        await lstart.wait()
        await adapter.handle_group_ban_event({**ev, "sub_type": "lift_ban"})
        lgate.set()
        await bt
        assert not adapter.is_group_muted("g2")

        await adapter.handle_group_ban_event(
            {"group_id": "g3", "self_id": "10000", "user_id": "0", "sub_type": "ban"}
        )
        adapter2 = NapCatAdapter(cfg, ms, wall_clock_fn=lambda: now + 10)
        await adapter2.init_mute_store()
        assert adapter2.is_group_muted("g3")


async def test_item6_cleanup_fixes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pat = _compile_jargon_pattern("原")
    assert pat is not None and pat.search("原来如此") is None and pat.search("原")
    assert _dedupe_aliases(["Alice\u202e"]) == ["Alice"]
    cfg = _cfg(tmp_path)
    async with Database(cfg.db.path) as db:
        ms = MemoryStore(db, cfg.memory)
        await ms.init()
        mid = await ms.add_memory(
            kind="fact",
            content="猫",
            visibility="group_only",
            source_group_id="g1",
            confidence=0.1,
        )
        await ms.reinforce_memory(mid, confidence_boost=0.2)
        row = await db.fetchone(
            "SELECT confidence FROM memory_items WHERE id = ?", (mid,)
        )
        assert row is not None and row["confidence"] == 0.3
        await ms.patch_user_profile("u_def", add_aliases=["D"])
        assert await ms.list_user_ids_by_min_affinity(20, default_score=20) == ["u_def"]
        assert await ms.list_user_ids_by_min_affinity(25, default_score=20) == []
        assert _normalize_caption("一只可爱的橘猫（约26字）") == "一只可爱的橘猫"
        assert _is_vlm_refusal("抱歉，我无法协助描述此图片内容。")
        cap = ImageCaptioner(db, VisionConfig(enabled=True))
        await cap.init()
        await cap._store_cached_caption("a" * 64, "Sorry, I can't assist.", "ph")
        assert await cap._get_cached_caption("a" * 64, "ph") is None
    with caplog.at_level(logging.WARNING, logger="spectra.prompts"):
        assert PromptLoader(tmp_path).load_override(group_id=None, user_id="") is None
    assert "Ignoring unsafe user_id" not in caplog.text

    async def boom(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("")

    async with httpx.AsyncClient(transport=httpx.MockTransport(boom)) as hc:
        jev = JevClient(
            _cfg(
                tmp_path,
                jev={"base_url": "http://jev.local", "api_key": "k", "model": "m"},
            ).jev,
            http_client=hc,
        )
        with caplog.at_level(logging.WARNING, logger="spectra.jev"):
            await jev.evaluate({"chat_type": "group"}, include_should_reply=True)
    assert "ReadTimeout" in caplog.text
