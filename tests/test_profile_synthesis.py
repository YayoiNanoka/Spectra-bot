"""Tests for v1->v2 migration, content cleaning, 2-call split, and synthesis."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from openai import AsyncOpenAI
from tenacity import wait_none

from spectra.config import AppConfig, LLMConfig, MemoryConfig, SessionConfig
from spectra.consolidation import MemoryConsolidator, _clean_memory_content
from spectra.db import Database
from spectra.llm import LLMClient
from spectra.memory import _MIGRATIONS, MemoryStore
from spectra.messages import MessageStore, is_effective_profile_message
from spectra.profile_synthesis import ProfileSynthesisManager
from spectra.sessions import ClosedEpisode, SessionStore


def _chat(obj: dict[str, Any]) -> httpx.Response:
    m = {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)}
    b = {"id": "p", "object": "chat.completion", "created": 1, "model": "m"}
    c = [{"index": 0, "message": m, "finish_reason": "stop"}]
    return httpx.Response(200, json={**b, "choices": c, "usage": {"total_tokens": 1}})


def _llm(handler: Any) -> tuple[LLMClient, httpx.AsyncClient, AsyncOpenAI]:
    url = "https://llm.example.invalid/v1"
    cfg = LLMConfig(base_url=url, api_key="sk-t", model="m", max_retries=1)
    hc = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sdk = AsyncOpenAI(api_key="sk-t", base_url=url, http_client=hc)
    return LLMClient(cfg, openai_client=sdk, retry_wait=wait_none()), hc, sdk


async def _msg(ms: MessageStore, gid: str | None, uid: str, txt: str, ts: int) -> int:
    kw: dict[str, Any] = dict(group_id=gid, user_id=uid, sender_name=uid, role="user")
    return await ms.append_message(**kw, content=txt, created_at=ts)


async def test_pr31_migration_two_call_and_sequential_synthesis() -> None:
    assert _clean_memory_content("2026-04-20 下午，在群里 [偏好] 爱拿铁") == "爱拿铁"
    assert _clean_memory_content("[事实] 2026-05-01 在私聊中提到：换工作") == "换工作"
    assert _clean_memory_content("群里人大多喜欢二次元") == "群里人大多喜欢二次元"
    assert _clean_memory_content("群里，今天讨论了重构") == "今天讨论了重构"
    assert _clean_memory_content("2026-04-20 在群里") == ""
    assert not is_effective_profile_message("[表情包: 哈哈] 哈哈")
    assert not is_effective_profile_message("[图片: 风景] [梗图: 摸鱼] ...")
    assert is_effective_profile_message("[表情] 今天晚上一起去吃火锅吧")

    cons_reqs, cons_hdrs, seen_grp, seen_priv = [], [], [], []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        s0, s1 = body["messages"][0]["content"], body["messages"][1]["content"]
        if "上下文 A" in s0:
            cons_reqs.append(body)
            cons_hdrs.append(dict(req.headers))
            if len(cons_reqs) == 1:
                b = {"action": "add", "owner_user_id": "u1", "visibility": "public"}
                c1 = "2026-05-04 在群里 [偏好] 爱冰美式"
                op1 = {**b, "kind": "preference", "content": c1, "confidence": 0.8}
                op2 = {**b, "kind": "fact", "content": "低置信", "confidence": 0.45}
                return _chat({"memory_ops": [op1, op2]})
            un = [{"user_id": "u1", "aliases": ["明明"], "note": "爱咖啡"}]
            return _chat({"group_note": "咖啡", "user_notes": un})
        pl = json.loads(s1)
        if "私聊深度画像模式" in s0:
            seen_priv.append(pl)
            return _chat({"detailed_profile": "深度_DM"})
        seen_grp.append(pl)
        gid, prev = pl["group_id"], pl["users_to_update"][0]["existing_brief_profile"]
        upd = [{"user_id": "u_s", "brief_profile": f"{prev}+{gid}" if prev else gid}]
        return _chat({"group_profile": f"群{gid}", "user_brief_updates": upd})

    cfg = AppConfig(
        session=SessionConfig(timezone="Asia/Shanghai"),
        memory=MemoryConfig(min_memory_confidence=0.6),
    )
    llm, hc, sdk = _llm(handler)
    try:
        async with Database(":memory:") as db:
            await db.migrate("memory", _MIGRATIONS[:1])
            q1 = "INSERT INTO group_profiles(group_id,interaction_style,updated_at)"
            q2 = "INSERT INTO user_profiles(user_id,aliases,private_notes,updated_at)"
            await db.execute(f"{q1} VALUES ('g1','旧群',100)")
            await db.execute(f"{q2} VALUES ('u0','[\"明\"]','旧私',100)")
            ms, mem = MessageStore(db), MemoryStore(db, cfg.memory)
            ss = SessionStore(db, ms, cfg.session)
            await ms.init()
            await ss.init()
            await mem.init()

            # 1. v1->v2 migration + 2-tier isolation + WebUI fields
            gp = await mem.get_group_profile("g1")
            assert gp and gp.interaction_style == "旧群" and gp.summary == ""
            await mem.upsert_group_profile_summary("g1", "活跃群", last_source_msg_id=1)
            assert "活跃群" in await mem.render_group_profile("g1")
            als = ("明明",)
            p0 = await mem.upsert_user_brief_profile("u0", "简版", add_aliases=als)
            assert set(p0.aliases) == {"明", "明明"}
            assert "旧私" not in await mem.render_public_user_brief("u0")
            f0 = await mem.upsert_user_detailed_profile("u0", "深度_SEC", last_msg_id=2)
            assert f0.brief_profile == "简版" and f0.detailed_profile == "深度_SEC"
            assert not hasattr(
                await mem.get_public_user_profile("u0"), "detailed_profile"
            )
            w = await mem.query_webui_memories()
            assert w["groups"][0]["summary"] == "活跃群"
            assert w["users"][0]["detailed_profile"] == "深度_SEC"

            # 2. Prefix-shared 2-call + confidence drop + zero shell profiles
            m1 = await _msg(ms, "g2", "u1", "每天喝冰美式咖啡", 1700000000)
            await _msg(ms, "g2", "passerby", "嗯嗯", 1700000010)
            m3 = await _msg(ms, "g2", "u2", "有效消息一二三四五", 1700000020)
            m4 = await _msg(ms, "g2", "u2", "有效消息六七八九十", 1700000030)
            assert await ms.count_effective_group_messages_after("g2", 0) == (3, m4)
            assert await ms.list_top_active_group_users(
                "g2", since_ts=1700000000, limit=1
            ) == ["u2"]
            kw: dict[str, Any] = {
                "config": cfg,
                "message_store": ms,
                "memory_store": mem,
                "llm_client": llm,
            }
            c = MemoryConsolidator(session_store=ss, **kw)
            ep = ClosedEpisode("group:g2", "g2", "u1", 1, m1, m3, 1700003600)
            res = await c.consolidate_episode(ep)
            assert res.memories_added == 1 and res.observations_added == 2
            h0 = {k: v for k, v in cons_hdrs[0].items() if k != "content-length"}
            h1 = {k: v for k, v in cons_hdrs[1].items() if k != "content-length"}
            assert len(cons_reqs) == 2 and h0 == h1
            assert cons_reqs[0]["messages"][0] == cons_reqs[1]["messages"][0]
            mems = await mem.list_active_memories(
                group_id="g2", active_speaker_ids=["u1"]
            )
            assert [m.content for m in mems] == ["爱冰美式"]
            assert await mem.get_user_profile("passerby") is None
            assert await mem.get_user_profile("u1") is None

            # 3. Threshold gating + sequential multi-group + 04:00 scheduler
            add_obs = mem.add_profile_observation

            async def _seed(gid: str, nm: int, ngo: int, nuo: int, t0: int) -> None:
                for i in range(nm):
                    await _msg(ms, gid, "u_s", f"群{gid}有效消息{i}条", t0 + i)
                for i in range(ngo):
                    await add_obs("group", group_id=gid, note=f"g{i}")
                for i in range(nuo):
                    als_g = [f"{gid}别"]
                    await add_obs(
                        "user_public",
                        group_id=gid,
                        user_id="u_s",
                        aliases=als_g,
                        note=f"u{i}",
                    )

            await _seed("g_low", 199, 20, 0, 1000)
            await _seed("gA", 200, 18, 2, 3000)
            # u_omit has 2 obs in gA but LLM omits u_omit -> must stay unconsumed!
            for i in range(2):
                await add_obs(
                    "user_public", group_id="gA", user_id="u_omit", note=f"om{i}"
                )
            await _seed("gB", 200, 18, 2, 4000)
            # g_empty has 200 msgs & 20 1-obs users (no g_obs, no sel_users) -> skip!
            for i in range(200):
                await _msg(ms, "g_empty", f"p{i % 20}", f"空组有效消息{i}条", 4500 + i)
            for i in range(20):
                await add_obs(
                    "user_public", group_id="g_empty", user_id=f"p{i}", note=f"e{i}"
                )
            for i in range(30):
                await _msg(ms, None, "u_s", f"私聊有效消息{i}条", 5000 + i)
            for i in range(5):
                await add_obs("user_private", user_id="u_s", note=f"p{i}")
            tz = ZoneInfo("Asia/Shanghai")
            t0330 = datetime(2026, 5, 4, 3, 30, tzinfo=tz).timestamp()
            t0430 = datetime(2026, 5, 4, 4, 30, tzinfo=tz).timestamp()
            sleeps, ran = [], asyncio.Event()

            async def fake_sleep(sec: float) -> None:
                sleeps.append(sec)
                if len(sleeps) >= 2:
                    ran.set()
                    await asyncio.Future()

            fn_t = lambda: t0330  # noqa: E731
            mgr = ProfileSynthesisManager(**kw, time_fn=fn_t, sleep_fn=fake_sleep)
            assert mgr._seconds_until_next_run(t0330) == 1800.0
            assert mgr._seconds_until_next_run(t0430) == 23.5 * 3600
            mgr.start()
            async with asyncio.timeout(2.0):
                await ran.wait()
            await mgr.close()
            # Same-day early wakeup must target next day, never double-fire.
            assert sleeps[1] == 1800.0 + 86400.0
            # DST spring-forward (2026-03-07 04:30 -> 03-08 04:00 NY = 22.5h real).
            ny = ZoneInfo("America/New_York")
            ny_cfg = AppConfig(session=SessionConfig(timezone="America/New_York"))
            ny_mgr = ProfileSynthesisManager(**{**kw, "config": ny_cfg})
            t_dst = datetime(2026, 3, 7, 4, 30, tzinfo=ny).timestamp()
            assert ny_mgr._seconds_until_next_run(t_dst) == 22.5 * 3600
            assert len(await mem.list_unconsumed_group_observations("g_low")) == 20
            assert len(await mem.list_unconsumed_group_observations("g_empty")) == 20
            assert [
                o.user_id for o in await mem.list_unconsumed_group_observations("gA")
            ] == ["u_omit", "u_omit"]
            assert [p["group_id"] for p in seen_grp] == ["gA", "gB"]
            assert seen_grp[0]["users_to_update"][0]["existing_brief_profile"] == ""
            assert seen_grp[1]["users_to_update"][0]["existing_brief_profile"] == "gA"
            assert seen_priv[0]["public_brief_profile_readonly"] == "gA+gB"
            pub = await mem.get_public_user_profile("u_s")
            full = await mem.get_user_profile("u_s")
            assert pub and pub.brief_profile == "gA+gB"
            assert set(pub.aliases) == {"gA别", "gB别"}
            assert full and full.detailed_profile == "深度_DM"
            assert not await mem.list_unconsumed_private_observations("u_s")
    finally:
        await sdk.close()
        await hc.aclose()
