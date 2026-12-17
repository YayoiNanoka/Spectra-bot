"""Tests for PR #33: full-pipeline trace payloads + QQ chatroom & avatar APIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from spectra.bot import SpectraBot
from spectra.config import AppConfig, JevConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.jev import JevClient
from spectra.llm import AgentResult, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage, InboundPokeEvent, NapCatAdapter
from spectra.proactive import ProactiveChatScheduler
from spectra.trace import TraceEntry, TracePayloadStore, new_trace_id
from spectra.webui import WebUIServer, create_webui_app


def _make_entry(
    *,
    session_key: str = "group:100",
    trace_id: str = "",
    reply_db_id: int | None = None,
    batch_db_ids: list[int] | None = None,
    source: str = "gate",
    reason: str = "mentioned",
) -> TraceEntry:
    return TraceEntry(
        timestamp="2026-06-01T10:00:00.000+00:00",
        session_key=session_key,
        group_id="100" if session_key.startswith("group:") else None,
        user_id="42",
        batch_size=len(batch_db_ids or []),
        batch_db_ids=list(batch_db_ids or []),
        batch_mentioned=True,
        should_reply=True,
        shadow=False,
        reason=reason,
        effort="default",
        decision_latency_ms=5.0,
        reply_sent=True,
        total_latency_ms=25.0,
        trace_id=trace_id or new_trace_id(),
        reply_db_id=reply_db_id,
        has_payload=True,
        source=source,
    )


def test_config_example_validates_with_trace_payload_fields() -> None:
    raw = json.loads(
        (Path(__file__).resolve().parent.parent / "config.example.json").read_text(
            encoding="utf-8"
        )
    )
    cfg = AppConfig.model_validate(raw)
    assert cfg.trace.capture_payloads is True
    assert cfg.trace.payload_max_entries == 2000


async def test_trace_payload_store_save_decompress_prune_and_query(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        store = TracePayloadStore(db)
        await store.init()
        for tid, b_ids, r_id, ts in (
            ("t1", [1, 2], 3, 100),
            ("t2", [4], 5, 200),
            ("t3", [6], None, 300),
        ):
            await store.save_payload(
                _make_entry(trace_id=tid, batch_db_ids=b_ids, reply_db_id=r_id),
                {"gate": {"k": tid}},
                max_entries=2,
                created_at=ts,
            )
        assert await store.get_payload("t1") is None
        got2 = await store.get_payload("t2")
        assert got2 is not None
        assert got2["summary"]["reply_db_id"] == 5
        assert got2["payload"] == {"gate": {"k": "t2"}}
        assert [
            m["trace_id"]
            for m in await store.list_summaries_for_session_msgs("group:100", [5])
        ] == ["t2"]
        assert [
            m["trace_id"]
            for m in await store.list_summaries_for_session_msgs("group:100", [6])
        ] == ["t3"]
        assert await store.list_summaries_for_session_msgs("group:999", [5, 6]) == []
    finally:
        await db.close()


async def test_jev_client_captures_raw_payload_and_debug_out() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        qs = json.loads(request.content.decode("utf-8")).get("questions") or {}
        if "should_reply" in qs:
            ans = {
                "should_reply": {"noul": 0.88},
                "effort": {
                    "choice": "high",
                    "probabilities": {"default": 0.2, "high": 0.8},
                },
            }
        elif "should_continue" in qs:
            ans = {"should_continue": {"noul": 0.72}}
        elif "selected" in qs:
            ans = {
                "selected": {"choice": "c0", "probabilities": {"c0": 0.9, "none": 0.1}}
            }
        else:
            ans = {"m0": {"noul": 0.81}}
        return httpx.Response(
            200,
            json={"model": "jev-test", "usage": {"input_tokens": 12}, "answers": ans},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_handler)
    ) as http_client:
        client = JevClient(
            JevConfig(
                enabled=True,
                base_url="https://jev.local/v1/decisions",
                api_key="sk-test",
                model="jev-test",
                protocol="system_one",
            ),
            http_client=http_client,
        )
        dec = await client.evaluate({"latest_batch": ["hi"]}, include_should_reply=True)
        assert dec.should_reply and dec.input_payload and dec.raw_response
        cont = await client.evaluate_continuity({"idle_minutes": 40})
        assert cont.should_continue and cont.input_payload and cont.raw_response

        sel_debug: dict[str, Any] = {}
        sel = await client.select_sticker(
            query="laugh",
            reply_text="haha",
            candidates=[{"description": "cat"}],
            debug_out=sel_debug,
        )
        assert sel.selected_index == 0 and "raw_response" in sel_debug

        rr_debug: dict[str, Any] = {}
        rr = await client.rerank_memories(
            query="coffee", candidates=["likes latte"], debug_out=rr_debug
        )
        assert rr.ranked_indices == (0,) and "input_payload" in rr_debug


class _FakeLLM:
    async def run_tool_loop(
        self, messages: list[dict[str, Any]], **_kw: Any
    ) -> AgentResult:
        tc = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "demo", "arguments": "{}"},
                }
            ],
        }
        tr = {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "demo",
            "content": '{"ok":1}',
        }
        return AgentResult(
            content="你好呀！",
            messages=[*messages, tc, tr, {"role": "assistant", "content": "你好呀！"}],
            steps=2,
            usage=TokenUsage(input_other=80, input_cached=20, output=15),
        )

    async def close(self) -> None:
        return None


class _FakeAdapter:
    def __init__(self, msg_store: MessageStore | None = None) -> None:
        self._msg_store = msg_store
        self.self_id = "999999"

    async def send_reply(
        self,
        text: str,
        *,
        group_id: str | None,
        user_id: str,
        self_id: str | None = None,
        **_kw: Any,
    ) -> int:
        assert self._msg_store is not None
        return await self._msg_store.append_message(
            group_id=group_id,
            user_id=self_id if (group_id is not None and self_id) else user_id,
            sender_name="Spectra",
            role="assistant",
            content=text,
            created_at=1_700_000_050,
        )

    async def send_poke(self, **_kw: Any) -> bool:
        return True

    def get_cached_member_name(self, _gid: str | None, uid: str) -> str | None:
        return f"User{uid}"

    def is_dry_run(self, _gid: str | None = None) -> bool:
        return False

    def is_group_muted(self, gid: str | None = None) -> bool:
        return gid == "888888"

    async def get_group_name(self, gid: str) -> str | None:
        return {"100001": "技术交流群", "888888": "禁言群"}.get(gid)

    async def get_user_nickname(self, uid: str) -> str | None:
        return {"200002": "小明"}.get(uid)

    async def shutdown(self) -> None:
        return None


async def test_bot_proactive_and_poke_trace_payload_capture(tmp_path: Path) -> None:
    cfg = AppConfig(
        db={"path": tmp_path / "bot.db"},
        trace={
            "enabled": True,
            "path": tmp_path / "traces.jsonl",
            "capture_payloads": True,
        },
        jev={"enabled": False},
        vision={"enabled": False},
        memory={"enabled": False},
        stickers={"enabled": False},
        diary={"enabled": False},
        signature={"enabled": False},
        proactive={"enabled": False},
        poke={"enabled": True, "reverse_poke_probability": 1.0},
        gate={
            "proactive_mode": "off",
            "group_debounce_sec": 0.0,
            "private_debounce_sec": 0.0,
        },
    )
    from spectra.director import DirectorDecision, DirectorResult
    from tests.helpers_director import FakeDirectorClient

    adapter = _FakeAdapter()
    bot = SpectraBot(
        cfg,
        llm_client=_FakeLLM(),
        adapter=adapter,
        director_client=FakeDirectorClient(
            lambda kw: DirectorResult(
                [],
                DirectorDecision(
                    "reply",
                    target_msg_id=int(kw["pending_messages"][-1]["id"]),
                    reason="test",
                ),
            )
        ),
        rand_fn=lambda: 0.0,  # type: ignore[arg-type]
    )
    await bot.start()
    try:
        assert bot.message_store and bot.trace_payload_store and bot.gate
        adapter._msg_store = bot.message_store

        for uid, name, text, mentioned, mid, ts in (
            ("200002", "小明", "你好", True, "m1", 1_700_000_010),
            ("200003", "路人", "随便聊聊", False, "m2", 1_700_000_020),
        ):
            db_id = await bot.message_store.append_message(
                group_id="100001",
                user_id=uid,
                sender_name=name,
                role="user",
                content=text,
                created_at=ts,
            )
            await bot._handle_inbound_message(
                InboundMessage(
                    db_id=db_id,
                    message_id=mid,
                    self_id="999999",
                    group_id="100001",
                    user_id=uid,
                    sender_name=name,
                    content=text,
                    is_mentioned_bot=mentioned,
                    starts_with_at_other=False,
                    timestamp=ts,
                )
            )
            await bot.wait_director_idle()

        await bot._handle_poke(
            InboundPokeEvent(
                self_id="999999",
                group_id="100001",
                user_id="200002",
                target_id="999999",
                timestamp=1_700_000_030,
            )
        )

        grp_msgs = await bot.message_store.get_group_messages("100001", limit=20)
        reasons = {
            s["reason"]: s
            for s in await bot.trace_payload_store.list_summaries_for_session_msgs(
                "group:100001", [m.id for m in grp_msgs]
            )
        }
        assert {"director_mentioned", "filtered_proactive_off", "reverse_poke"} <= set(
            reasons
        )
        full = await bot.trace_payload_store.get_payload(
            reasons["director_mentioned"]["trace_id"]
        )
        assert full is not None and set(full["payload"]) == {
            "gate",
            "director",
            "context",
            "llm",
            "delivery",
        }
        assert full["payload"]["llm"]["cache_hit_rate"] == 0.2
        assert len(full["payload"]["llm"]["tool_steps"]) == 2
        assert (
            full["payload"]["delivery"]["reply_db_id"]
            == reasons["director_mentioned"]["reply_db_id"]
        )
        assert reasons["reverse_poke"]["source"] == "poke"
        assert await bot.trace_payload_store.get_payload(
            reasons["filtered_proactive_off"]["trace_id"]
        )

        assert bot.db and bot.session_store and bot.persona_store
        pro_cfg = cfg.model_copy(
            update={
                "proactive": cfg.proactive.model_copy(
                    update={
                        "enabled": True,
                        "include_owner": False,
                        "target_users": ["200002"],
                        "quiet_hours_start": 0,
                        "quiet_hours_end": 0,
                        "idle_before_trigger_minutes": 1,
                    }
                )
            }
        )
        sched = ProactiveChatScheduler(
            bot.db,
            pro_cfg,
            message_store=bot.message_store,
            session_store=bot.session_store,
            persona_store=bot.persona_store,
            llm_client=_FakeLLM(),
            adapter=adapter,  # type: ignore[arg-type]
            trace_logger=bot.trace_logger,
            trace_payload_store=bot.trace_payload_store,
        )
        await sched.init()
        await sched.record_user_activity("200002", now_ts=1_700_000_000)
        assert await sched.run_once(now_ts=1_700_050_000) == ["200002"]
        priv_msgs = await bot.message_store.get_private_messages("200002", limit=10)
        priv_tr = await bot.trace_payload_store.list_summaries_for_session_msgs(
            "private:200002", [m.id for m in priv_msgs]
        )
        assert len(priv_tr) == 1 and priv_tr[0]["source"] == "proactive"
        assert await bot.trace_payload_store.get_payload(priv_tr[0]["trace_id"])
    finally:
        await bot.close()


async def test_napcat_metadata_helpers_and_offline_fallback(tmp_path: Path) -> None:
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        adapter = NapCatAdapter(AppConfig(), msg_store)
        calls: list[str] = []

        async def _fake_call(action: str, **_p: Any) -> Any:
            calls.append(action)
            if action == "get_group_info":
                return {"group_name": "测试群"}
            if action == "get_stranger_info":
                return {"nickname": "小张"}
            raise RuntimeError("offline")

        adapter._call_action = _fake_call  # type: ignore[method-assign]
        adapter._notify_self_connected("123456")
        assert adapter.self_id == "123456"
        assert await adapter.get_group_name("10001") == "测试群"
        assert await adapter.get_group_name("10001") == "测试群"
        assert await adapter.get_user_nickname("20002") == "小张"
        assert calls == ["get_group_info", "get_stranger_info"]

        async def _boom(_action: str, **_p: Any) -> Any:
            raise RuntimeError("disconnected")

        adapter._call_action = _boom  # type: ignore[method-assign]
        assert await adapter.get_group_name("99999") is None
        assert await adapter.get_user_nickname("88888") is None
    finally:
        await db.close()


async def test_webui_chat_trace_and_avatar_apis(tmp_path: Path) -> None:
    db_path, trace_path, cfg_path = (
        tmp_path / "bot.db",
        tmp_path / "traces.jsonl",
        tmp_path / "config.json",
    )
    save_config(
        AppConfig(
            db={"path": db_path},
            trace={"enabled": True, "path": trace_path},
            napcat={"bot_name": "Spectra", "dry_run_groups": ["100001"]},
            webui={"enabled": True, "auth_token": "secret-token"},
        ),
        cfg_path,
    )
    db = Database(db_path)
    await db.connect()
    try:
        msg_store, payload_store = MessageStore(db), TracePayloadStore(db)
        await msg_store.init()
        await payload_store.init()
        rows = [
            ("100001", "200002", "小明", "user", "第一句", 100),
            ("100001", "999999", "Spectra", "assistant", "回复第一句", 101),
            ("100001", "200002", "小明", "user", "第二句", 102),
            ("888888", "200003", "路人", "user", "禁言群", 103),
            (None, "200002", "小明", "user", "私聊你好", 104),
        ]
        ids = [
            await msg_store.append_message(
                group_id=g,
                user_id=u,
                sender_name=s,
                role=r,
                content=c,
                created_at=t,  # type: ignore[arg-type]
            )
            for g, u, s, r, c, t in rows
        ]
        m1, m2, m3 = ids[0], ids[1], ids[2]
        await payload_store.save_payload(
            _make_entry(
                session_key="group:100001",
                trace_id="trace_abc",
                batch_db_ids=[m1],
                reply_db_id=m2,
            ),
            {"gate": {"ok": True}},
            created_at=101,
        )
        trace_path.write_text(
            json.dumps(
                {
                    "timestamp": "2026-06-01T10:01:00.000+00:00",
                    "session_key": "group:100001",
                    "group_id": "100001",
                    "user_id": "200002",
                    "batch_size": 1,
                    "batch_db_ids": [m3],
                    "batch_mentioned": False,
                    "should_reply": False,
                    "shadow": False,
                    "reason": "filtered_jev_rejected",
                    "effort": "default",
                    "decision_latency_ms": 12.0,
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        app = create_webui_app(
            WebUIConfig(auth_token="secret-token"),
            config_path=cfg_path,
            message_store=msg_store,
            trace_payload_store=payload_store,
            adapter=_FakeAdapter(msg_store),  # type: ignore[arg-type]
        )
        hdrs = {"Authorization": "Bearer secret-token"}
        async with app.test_app() as test_app:
            client = test_app.test_client()
            assert (await client.get("/api/chats")).status_code == 401
            assert (
                await client.get("/api/traces/trace_abc/payload")
            ).status_code == 401

            d_all = await (await client.get("/api/chats", headers=hdrs)).get_json()
            by_key = {s["session_key"]: s for s in d_all["sessions"]}
            assert d_all["total"] == 3
            assert by_key["group:100001"]["display_name"] == "技术交流群"
            assert by_key["group:100001"]["is_dry_run"] is True
            assert by_key["group:888888"]["is_muted"] is True
            assert (
                await (
                    await client.get("/api/chats?chat_type=private", headers=hdrs)
                ).get_json()
            )["total"] == 1
            r_q = await client.get(
                "/api/chats", query_string={"q": "技术交流"}, headers=hdrs
            )
            assert [s["session_key"] for s in (await r_q.get_json())["sessions"]] == [
                "group:100001"
            ]

            assert (
                await client.get("/api/chats/invalid/messages", headers=hdrs)
            ).status_code == 400
            p1 = await (
                await client.get(
                    "/api/chats/group:100001/messages?limit=2", headers=hdrs
                )
            ).get_json()
            assert [m["id"] for m in p1["messages"]] == [m2, m3] and p1[
                "has_more"
            ] is True
            assert p1["bot_self_id"] == "999999"
            assert "trace_abc" in p1["traces_by_msg_id"][str(m2)]
            assert len(p1["traces_by_msg_id"][str(m3)]) == 1
            p2 = await (
                await client.get(
                    f"/api/chats/group:100001/messages?limit=2&before_id={p1['oldest_id']}",
                    headers=hdrs,
                )
            ).get_json()
            assert [m["id"] for m in p2["messages"]] == [m1] and p2["has_more"] is False
            assert "trace_abc" in p2["traces_by_msg_id"][str(m1)]

            r_pay = await client.get("/api/traces/trace_abc/payload", headers=hdrs)
            assert r_pay.status_code == 200 and (await r_pay.get_json())["payload"] == {
                "gate": {"ok": True}
            }
            assert (
                await client.get("/api/traces/missing/payload", headers=hdrs)
            ).status_code == 404

            assert (
                await client.get("/api/avatar/badkind/12345", headers=hdrs)
            ).status_code == 400
            r_svg = await client.get("/api/avatar/user/alice", headers=hdrs)
            assert r_svg.status_code == 200 and r_svg.mimetype == "image/svg+xml"
            assert b"<svg" in await r_svg.get_data()
    finally:
        await db.close()


async def test_standalone_webui_closes_owned_chat_and_avatar_resources(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    save_config(
        AppConfig(
            db={"path": tmp_path / "standalone.db"},
            webui={"enabled": True, "host": "127.0.0.1", "port": 6200},
        ),
        cfg_path,
    )
    server = WebUIServer(
        WebUIConfig(enabled=True, host="127.0.0.1", port=6200),
        config_path=cfg_path,
        bot_running=False,
        port=0,
    )
    await server.start()
    try:
        assert server.url is not None
        async with httpx.AsyncClient() as client:
            assert (await client.get(f"{server.url}/api/chats")).json() == {
                "sessions": [],
                "total": 0,
            }
            r2 = await client.get(f"{server.url}/api/avatar/group/testgrp")
            assert r2.status_code == 200 and r2.headers["content-type"].startswith(
                "image/svg+xml"
            )
    finally:
        await server.close()
