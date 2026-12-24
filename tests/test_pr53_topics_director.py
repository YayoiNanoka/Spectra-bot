"""Unit and regression tests for PR #53: group topic pool & Director engine."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from tenacity import wait_none

from spectra.config import (
    HOT_RELOAD_DIRECTOR_FIELDS,
    HOT_RELOAD_FIELDS_BY_SECTION,
    AppConfig,
    DirectorConfig,
    JevConfig,
    LLMConfig,
    config_change_requires_restart,
)
from spectra.db import Database
from spectra.director import (
    DirectorClient,
    DirectorMessageUpdate,
    build_director_system_prompt,
    parse_director_response,
)
from spectra.log_system import redact_secrets
from spectra.messages import MessageStore
from spectra.topics import TopicStore
from spectra.usage import UsageRecord, UsageStore
from spectra.webui import SECRET_MASK, mask_config_secrets


async def _add(
    ms: MessageStore,
    gid: str | None,
    uid: str,
    name: str,
    text: str,
    ts: int,
    role: str = "user",
) -> tuple[int, int | None]:
    return await ms.append_message_with_seq(
        group_id=gid,
        user_id=uid,
        sender_name=name,
        role=role,  # type: ignore[arg-type]
        content=text,
        created_at=ts,
    )


def test_director_config_defaults_hot_reload_and_secret_masking() -> None:
    cfg = AppConfig()
    assert not hasattr(cfg.director, "enabled")
    assert "enabled" not in HOT_RELOAD_DIRECTOR_FIELDS
    assert cfg.director.topic_expire_messages == 50
    assert cfg.director.topic_promote_min_messages == 3
    assert cfg.director.max_active_topics == 8
    assert HOT_RELOAD_FIELDS_BY_SECTION["director"] == HOT_RELOAD_DIRECTOR_FIELDS

    d_hot = cfg.director.model_copy(update={"topic_expire_messages": 60})
    assert not config_change_requires_restart(
        cfg, cfg.model_copy(update={"director": d_hot})
    )

    d_conn = cfg.director.model_copy(update={"api_key": "sk-director-secret-123456"})
    conn = cfg.model_copy(update={"director": d_conn})
    assert config_change_requires_restart(cfg, conn)
    assert (
        mask_config_secrets(conn.model_dump(mode="json"))["director"]["api_key"]
        == SECRET_MASK
    )
    assert "sk-director-secret-123456" not in redact_secrets(
        'director.api_key="sk-director-secret-123456"'
    )


def test_director_config_strips_deprecated_enabled_and_forbids_other_extras(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from pydantic import ValidationError

    with caplog.at_level("INFO", logger="spectra.config"):
        c_false = AppConfig.model_validate(
            {"director": {"enabled": False, "model": "dir-m"}}
        )
        c_true = AppConfig.model_validate({"director": {"enabled": True}})
    assert c_false.director.model == "dir-m"
    assert "enabled" not in c_false.director.model_dump()
    assert "enabled" not in c_true.director.model_dump()
    assert any("director.enabled" in r.message for r in caplog.records)

    with pytest.raises(ValidationError):
        DirectorConfig.model_validate({"enabled": False, "unknown_extra_key": 123})
    with pytest.raises(ValidationError):
        DirectorConfig.model_validate({"unknown_extra_key": 123})


def test_director_config_connection_fallback() -> None:
    llm = LLMConfig(base_url="https://llm.example/v1", api_key="sk-llm", model="gpt-4o")
    j1 = JevConfig(
        base_url="https://openrouter.ai/api/alpha/decisions",
        api_key="sk-sys1",
        model="typesafe/jev-1.14",
        protocol="system_one",
    )
    j2 = JevConfig(
        base_url="https://api.deepseek.com/v1",
        api_key="sk-ds",
        model="deepseek-chat",
        protocol="openai_chat",
        custom_headers={"X-Jev": "1"},
    )
    assert DirectorConfig().resolve_connection(jev=j2, llm=llm) == (
        "https://api.deepseek.com/v1",
        "sk-ds",
        "deepseek-chat",
        {"X-Jev": "1"},
    )
    assert DirectorConfig().resolve_connection(jev=j1, llm=llm) == (
        "https://llm.example/v1",
        "sk-llm",
        "gpt-4o",
        {},
    )
    res = DirectorConfig(model="deepseek-v3").resolve_connection(jev=j2, llm=llm)
    assert res[:3] == ("https://api.deepseek.com/v1", "sk-ds", "deepseek-v3")

    # Explicit director.base_url with empty api_key never leaks jev/llm secrets.
    local_dir = DirectorConfig(base_url="http://127.0.0.1:11434/v1", model="qwen3:8b")
    assert local_dir.resolve_connection(jev=j2, llm=llm) == (
        "http://127.0.0.1:11434/v1",
        "",
        "qwen3:8b",
        {},
    )
    # Keyless jev(openai_chat) must never cross-borrow llm.api_key.
    j_nokey = JevConfig(
        base_url="http://127.0.0.1:8000/v1",
        api_key="",
        model="local-jev",
        protocol="openai_chat",
    )
    assert DirectorConfig().resolve_connection(jev=j_nokey, llm=llm) == (
        "http://127.0.0.1:8000/v1",
        "",
        "local-jev",
        {},
    )


@pytest.mark.asyncio
async def test_group_seq_monotonic_and_private_null() -> None:
    async with Database(":memory:") as db:
        store = MessageStore(db)
        await store.init()

        m1, s1 = await _add(store, "1001", "u1", "A", "g1-1", 100)
        _, s2 = await _add(store, "1001", "u2", "B", "g1-2", 101)
        _, g2s1 = await _add(store, "2002", "u3", "C", "g2-1", 102)
        pid, pseq = await _add(store, None, "u1", "A", "priv", 103)
        assert (s1, s2, g2s1, pseq) == (1, 2, 1, None)

        rec_g = await store.get_message(m1)
        rec_p = await store.get_message(pid)
        assert rec_g is not None and rec_g.group_seq == 1 and rec_g.topic_id is None
        assert rec_p is not None and rec_p.group_seq is None and rec_p.topic_id is None

        assert await store.cleanup_expired_messages(before_created_at=102) == 2
        _, s3 = await _add(store, "1001", "u1", "A", "g1-3", 200)
        assert s3 == 3


@pytest.mark.asyncio
async def test_topic_store_crud_vision_cross_group_and_expiration() -> None:
    async with Database(":memory:") as db:
        ms, ts = MessageStore(db), TopicStore(db)
        await ms.init()
        await ts.init()

        m1, _ = await _add(ms, "100", "u1", "小明", "怪猎更新了", 1000)
        m2, _ = await _add(ms, "100", "u2", "小红", "新太刀好强", 1010)
        m3, _ = await _add(ms, "100", "u1", "小明", "今晚开黑", 1020)
        other_m, other_s = await _add(ms, "200", "u9", "路人", "隔壁群", 1025)
        assert other_s == 1
        assert await ts.get_current_group_seq("100") == 3
        assert [m.id for m in await ts.list_unassigned_messages("100")] == [m1, m2, m3]

        # Cross-group seed must be rejected.
        bad = await ts.promote_topic(
            "group:100", [m1, m2, other_m], title="非法", summary="x", current_seq=3
        )
        assert bad is None

        t1 = await ts.promote_topic(
            "group:100",
            [m1, m2, m3],
            title="怪猎开黑",
            summary="讨论新版本",
            current_seq=3,
            min_messages=3,
            now=1020,
        )
        assert t1 is not None
        assert t1.participants == ("小明", "小红")
        assert (t1.created_seq, t1.last_msg_seq, t1.msg_count) == (1, 3, 3)
        assert await ts.list_unassigned_messages("100") == []

        # Vision-captioned game screenshot assigned by semantic relevance.
        m_img, s_img = await _add(
            ms, "100", "u2", "小红", "[图片: 怪猎太刀配装面板截图，攻击7见切5]", 1030
        )
        assert s_img == 4
        upd = await ts.assign_message(
            "group:100",
            m_img,
            s_img,
            t1.id,
            sender_name="小红",
            summary_update="含太刀配装截图",
            now=1030,
        )
        assert upd is not None and upd.msg_count == 4 and "配装截图" in upd.summary

        # Cross-group topic_id assign rejected safely.
        assert await ts.assign_message("group:200", other_m, other_s, t1.id) is None
        other_rec = await ms.get_message(other_m)
        assert other_rec is not None and other_rec.topic_id is None

        # Bot reply updates bot_reply_count & last_bot_seq.
        m_bot, s_bot = await _add(
            ms, "100", "bot", "Spectra", "带我一个", 1040, "assistant"
        )
        assert s_bot == 5
        t1_bot = await ts.assign_message(
            "group:100", m_bot, s_bot, t1.id, is_bot=True, now=1040
        )
        assert (
            t1_bot is not None
            and t1_bot.bot_reply_count == 1
            and t1_bot.last_bot_seq == 5
        )
        assert len(await ts.get_topic_messages("100", t1.id)) == 5

        # Exact 50-message inactivity expiration: 49 stays active, 50 archives.
        assert await ts.expire_stale_topics("group:100", 54, now=2000) == []
        expired = await ts.expire_stale_topics("group:100", 55, now=2010)
        assert len(expired) == 1 and expired[0].end_reason == "inactive_50"
        assert await ts.mark_consolidated(t1.id) is True
        t1_done = await ts.get_topic(t1.id)
        assert t1_done is not None and t1_done.consolidated is True

        # Pool overflow & nightly archive_all_active_topics.
        topics = []
        for idx in range(3):
            mid, seq = await _add(ms, "100", "u1", "小明", f"seed{idx}", 3000 + idx)
            assert seq is not None
            tp = await ts.promote_topic(
                "group:100",
                [mid],
                title=f"T{idx}",
                summary=f"S{idx}",
                current_seq=seq,
                now=3000 + idx,
            )
            assert tp is not None
            topics.append(tp)

        ov = await ts.expire_stale_topics(
            "group:100", topics[-1].last_msg_seq, max_active=2, now=3100
        )
        assert (
            len(ov) == 1
            and ov[0].id == topics[0].id
            and ov[0].end_reason == "pool_overflow"
        )
        # Reassigning a message owned by another active or archived topic is rejected.
        t_active_msgs = await ts.get_topic_messages("100", topics[1].id)
        assert await ts.assign_message("group:100", m1, 1, topics[2].id) is None
        assert (
            await ts.assign_message("group:100", t_active_msgs[0].id, 6, topics[2].id)
            is None
        )
        m1_rec = await ms.get_message(m1)
        assert m1_rec is not None and m1_rec.topic_id == t1.id

        nightly = await ts.archive_all_active_topics(
            "group:100", reason="nightly_reset", now=4000
        )
        assert len(nightly) == 2 and all(
            x.end_reason == "nightly_reset" for x in nightly
        )
        assert len(await ts.list_recent_archived_topics("group:100", limit=2)) == 2


@pytest.mark.asyncio
async def test_apply_director_updates_atomic_and_safe() -> None:
    async with Database(":memory:") as db:
        ms, ts = MessageStore(db), TopicStore(db)
        await ms.init()
        await ts.init()
        pairs = [await _add(ms, "300", "u1", "A", f"m{i}", 500 + i) for i in range(4)]
        m0, m1, m2, m3 = (p[0] for p in pairs)
        assert pairs[3][1] is not None
        u_prom = DirectorMessageUpdate(
            m2,
            topic_op="promote_new",
            title="新话题",
            summary="结晶",
            seed_msg_ids=(m0, m1, m2),
        )
        u_bad = DirectorMessageUpdate(m3, topic_op="assign", topic_id=999999)
        res = await ts.apply_director_updates(
            "group:300", [u_prom, u_bad], current_seq=pairs[3][1], now=600
        )
        assert len(res.promoted_topics) == 1 and res.ignored_updates == 1
        assert len(await ts.get_topic_messages("300", res.promoted_topics[0].id)) == 3


def _chat_resp(content: str, usage: dict[str, Any] | None = None) -> httpx.Response:
    body: dict[str, Any] = {
        "model": "deepseek-chat",
        "choices": [{"message": {"content": content}}],
    }
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


@pytest.mark.asyncio
async def test_director_client_prefix_cache_batch_usage_and_400_fallback() -> None:
    captured: list[dict[str, Any]] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        if calls == 1:
            updates = [
                {"msg_id": 10, "completeness": "incomplete", "topic_op": "none"},
                {
                    "msg_id": 11,
                    "completeness": "complete",
                    "topic_op": "assign",
                    "topic_id": 2,
                    "summary_update": "BOSS机制",
                    "addressee": "to_bot",
                },
                {
                    "msg_id": 12,
                    "completeness": "complete",
                    "topic_op": "promote_new",
                    "title": "晚饭",
                    "summary": "点外卖",
                    "seed_msg_ids": [7, 8, 12],
                },
            ]
            dec = {
                "action": "reply",
                "target_msg_id": 11,
                "should_quote": True,
                "reply_aspects": ["顺着机制吐槽", "附和建议"],
            }
            return _chat_resp(
                json.dumps(
                    {"message_updates": updates, "decision": dec}, ensure_ascii=False
                ),
                {
                    "prompt_tokens": 1200,
                    "completion_tokens": 180,
                    "prompt_cache_hit_tokens": 1152,
                },
            )
        if calls == 2:
            assert "response_format" in body
            return httpx.Response(400, text='{"error":"response_format unsupported"}')
        assert "response_format" not in body
        return _chat_resp(
            '```json\n{"message_updates":[],"decision":{"action":"wait"}}\n```',
            {
                "prompt_tokens": 1250,
                "completion_tokens": 40,
                "prompt_tokens_details": {"cached_tokens": 1152},
            },
        )

    async with Database(":memory:") as db:
        usage_store = UsageStore(db)
        await usage_store.init()
        recorded: list[UsageRecord] = []

        async def on_usage(rec: UsageRecord) -> None:
            recorded.append(rec)
            await usage_store.record(rec)

        cfg = DirectorConfig(
            enabled=True,
            base_url="https://api.deepseek.com",
            api_key="sk-test-director",
            model="deepseek-chat",
            extra_body={"model": "hacked", "messages": [], "top_p": 0.9},
        )
        static_kw: dict[str, Any] = {
            "persona_card": "爱玩游戏的活泼少女",
            "group_profile": "二次元游戏开黑群",
        }
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
            async with DirectorClient(
                cfg, http_client=hc, usage_callback=on_usage
            ) as client:
                assert client.endpoint == "https://api.deepseek.com/v1/chat/completions"
                r1 = await client.evaluate(
                    **static_kw,
                    matched_jargon=[{"term": "坐牢", "meaning": "副本反复团灭"}],
                    pending_messages=[
                        {"id": 10, "content": "卧槽"},
                        {"id": 11, "content": "@Bot 咋打"},
                    ],
                )
                r2 = await client.evaluate(
                    **static_kw, pending_messages=[{"id": 13, "content": "你们猜"}]
                )

        # Prefix-Cache byte-level stability across calls & deterministic builder.
        s0 = captured[0]["messages"][0]["content"]
        assert s0 == captured[1]["messages"][0]["content"]
        assert s0 == captured[2]["messages"][0]["content"]
        assert "坐牢" not in s0
        assert "坐牢" in captured[0]["messages"][-1]["content"]
        assert build_director_system_prompt(
            **static_kw, topic_promote_min_messages=4
        ) == (build_director_system_prompt(**static_kw, topic_promote_min_messages=4))
        assert captured[0]["model"] == "deepseek-chat" and captured[0]["top_p"] == 0.9

        assert not r1.degraded and len(r1.message_updates) == 3
        u0, u1, u2 = r1.message_updates
        assert u0.completeness == "incomplete"
        assert u1.topic_op == "assign" and u1.addressee == "to_self"
        assert u2.topic_op == "promote_new" and u2.seed_msg_ids == (7, 8, 12)
        assert r1.decision.action == "reply" and r1.decision.target_msg_id == 11
        assert r1.decision.should_quote is True
        assert r1.decision.reply_aspects == ("顺着机制吐槽", "附和建议")
        assert r1.cached_tokens == 1152 and r2.cached_tokens == 1152
        assert not r2.degraded and r2.decision.action == "wait"

        assert len(recorded) == 2
        assert all(r.kind == "director" and r.scene == "director" for r in recorded)
        summary = await usage_store.query_summary(window="today", kind="director")
        assert summary["totals"]["request_count"] == 2
        assert summary["totals"]["cached_tokens"] == 2304


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resp_fn",
    [
        lambda _r: httpx.Response(500, text="err"),
        lambda _r: httpx.Response(200, text="not json"),
        lambda _r: _chat_resp("无JSON"),
        lambda _r: _chat_resp('{"decision":{"action":"bad"}}'),
    ],
)
async def test_director_client_fail_closed_on_errors(resp_fn: Any) -> None:
    cfg = DirectorConfig(
        enabled=True,
        base_url="https://api.deepseek.com/v1",
        api_key="sk-x",
        model="deepseek-chat",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(resp_fn)) as hc:
        async with DirectorClient(
            cfg, http_client=hc, retry_wait=wait_none()
        ) as client:
            res = await client.evaluate(pending_messages=[{"id": 1, "content": "hi"}])
    assert res.degraded and res.decision.action == "ignore" and not res.message_updates


def test_parse_director_response_strict_should_quote_bool() -> None:
    p_false = parse_director_response(
        {
            "message_updates": [],
            "decision": {"action": "reply", "should_quote": "false"},
        }
    )
    p_true = parse_director_response(
        {"message_updates": [], "decision": {"action": "reply", "should_quote": "TRUE"}}
    )
    assert p_false is not None and p_false[1].should_quote is False
    assert p_true is not None and p_true[1].should_quote is True
