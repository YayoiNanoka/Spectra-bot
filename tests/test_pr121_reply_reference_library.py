"""Comprehensive tests for PR #121: Situational Reply Reference / Meme Library."""

from __future__ import annotations

import json
import random
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from spectra.bot import SpectraBot
from spectra.config import AppConfig, WebUIConfig
from spectra.db import Database
from spectra.director import DirectorDecision, DirectorResult, ReplyBrief
from spectra.embedding import EmbeddingResult, pack_normalized_vector
from spectra.gate import GateDecision
from spectra.llm import AgentResult, LLMResponse, TokenUsage
from spectra.messages import MessageStore
from spectra.napcat import InboundMessage
from spectra.reply_refs import (
    MAX_IMPORT_ITEMS,
    ReplyRefStore,
    format_reply_refs_critic_hint,
    format_reply_refs_reminder,
    render_variant,
    validate_reply_ref_payload,
)
from spectra.sessions import format_director_dynamic_reminder
from spectra.trace import TracePayloadStore
from spectra.webui import create_webui_app

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WEBUI_JS = _REPO_ROOT / "spectra" / "static" / "webui.js"
_WEBUI_HTML = _REPO_ROOT / "spectra" / "static" / "webui.html"


def _unit_vec(
    dim: int, hot_idx: int, secondary: tuple[int, float] | None = None
) -> tuple[bytes, np.ndarray]:
    arr = np.zeros(dim, dtype=np.float32)
    arr[hot_idx] = 1.0
    if secondary is not None:
        arr[secondary[0]] = secondary[1]
    arr = arr / np.linalg.norm(arr)
    blob, _ = pack_normalized_vector(arr.tolist())
    return blob, arr


def _make_fake_embedding_client(
    vec_by_substr: dict[str, bytes] | None = None, default_blob: bytes | None = None
) -> Any:
    client = MagicMock()
    client.is_configured = True
    client._closed = False
    mapping = vec_by_substr or {}
    fallback = default_blob or _unit_vec(512, 0)[0]

    async def _embed_one(
        text: str,
        *,
        scene: str = "embedding",
        text_type: str | None = None,
        dimensions: int | None = None,
    ) -> EmbeddingResult:
        for k, b in mapping.items():
            if k in text:
                return EmbeddingResult(
                    blob=b, dimension=len(b) // 4, model_tag="fake-emb:512"
                )
        return EmbeddingResult(
            blob=fallback, dimension=len(fallback) // 4, model_tag="fake-emb:512"
        )

    async def _embed_texts(
        texts: list[str],
        *,
        scene: str = "embedding",
        text_type: str | None = None,
        dimensions: int | None = None,
    ) -> list[EmbeddingResult]:
        return [
            await _embed_one(t, scene=scene, text_type=text_type, dimensions=dimensions)
            for t in texts
        ]

    client.embed_one = AsyncMock(side_effect=_embed_one)
    client.embed_texts = AsyncMock(side_effect=_embed_texts)
    return client


# ---------------------------------------------------------------------------
# 1. Placeholder rendering & validation
# ---------------------------------------------------------------------------


def test_render_variant_safe_placeholders_and_unknown_braces() -> None:
    tpl = (
        "DOMO {user_name}=SAN，我是{bot_name}，主人是{owner_name}！"
        "保留{unknown}和{0}和{未闭合"
    )
    rendered = render_variant(
        tpl,
        bot_name="小星",
        user_name="测试群友",
        owner_name="星主",
    )
    assert (
        rendered
        == "DOMO 测试群友=SAN，我是小星，主人是星主！保留{unknown}和{0}和{未闭合"
    )

    # Single-pass substitution: user_name containing {owner_name} must NOT double-expand
    rendered2 = render_variant(
        "hi {user_name} from {owner_name}",
        user_name="{owner_name}",
        owner_name="REAL_OWNER",
    )
    assert rendered2 == "hi {owner_name} from REAL_OWNER"


def test_validate_reply_ref_payload_rules() -> None:
    valid = validate_reply_ref_payload(
        {
            "title": " 自我介绍 ",
            "situation": " 有人问你是谁 ",
            "keywords": ["你是谁", "你是谁", "  哪位  ", ""],
            "variants": ["我是{bot_name}", "DOMO {user_name}=SAN"],
            "mode": "prefer",
            "probability": 0.75,
            "cooldown_seconds": 30,
        }
    )
    assert valid["title"] == "自我介绍"
    assert valid["keywords"] == ("你是谁", "哪位")
    assert valid["mode"] == "prefer"
    assert valid["probability"] == 0.75
    assert valid["cooldown_seconds"] == 30

    with pytest.raises(ValueError):
        validate_reply_ref_payload({"title": "", "situation": "x", "variants": ["a"]})
    with pytest.raises(ValueError):
        validate_reply_ref_payload({"title": "t", "situation": "x", "variants": []})
    with pytest.raises(ValueError):
        validate_reply_ref_payload(
            {"title": "t", "situation": "x", "variants": ["a"], "mode": "hard"}
        )
    with pytest.raises(ValueError):
        validate_reply_ref_payload(
            {"title": "t", "situation": "x", "variants": ["a"], "probability": 1.5}
        )
    with pytest.raises(ValueError):
        validate_reply_ref_payload(
            {"title": "t", "situation": "x", "variants": ["a"], "cooldown_seconds": -1}
        )


# ---------------------------------------------------------------------------
# 2. SQLite idempotency & read-only missing table fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sqlite_idempotent_init_and_readonly_missing_table_fallback(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "legacy_replay.db"
    # Create a legacy SQLite DB without reply_references table
    raw_conn = sqlite3.connect(db_file)
    try:
        raw_conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, content TEXT)")
        raw_conn.commit()
    finally:
        raw_conn.close()

    ro_db = Database(db_file, read_only=True)
    await ro_db.connect()
    try:
        store = ReplyRefStore(ro_db)
        await store.init()
        assert await store.list_refs() == []
        assert await store.get_ref(1) is None
        assert await store.recall("你是谁", session_key="group:1001") == []
        await store.close()
    finally:
        await ro_db.close()

    # Writable DB: idempotent init twice
    rw_db = Database(":memory:")
    await rw_db.connect()
    try:
        store = ReplyRefStore(rw_db)
        await store.init()
        await store.init()
        created = await store.create_ref(
            {
                "title": "打招呼",
                "situation": "群友打招呼",
                "keywords": ["早安"],
                "variants": ["早呀 {user_name}"],
            }
        )
        assert created.id > 0
        await store.close()
    finally:
        await rw_db.close()


# ---------------------------------------------------------------------------
# 3. Dual-track recall: keyword fast path, 512d vector fallback, persona,
#    probability lottery, cooldown, variant sampling & formatting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dual_track_recall_keyword_and_precomputed_vector_zero_api_cost() -> None:
    db = Database(":memory:")
    await db.connect()
    try:
        blob_intro, vec_intro = _unit_vec(512, 1)
        blob_sleep, _ = _unit_vec(512, 2)
        emb_client = _make_fake_embedding_client()
        store = ReplyRefStore(db, embedding_client=emb_client)
        await store.init()

        r_kw = await store.create_ref(
            {
                "title": "自我介绍",
                "situation": "被问你是谁",
                "keywords": ["WhoAreYou", "你是谁"],
                "variants": [
                    "DOMO {user_name}=SAN，我是{bot_name} DESU",
                    "我是{owner_name}家的{bot_name}",
                    "话术3",
                    "话术4",
                    "话术5",
                ],
                "mode": "prefer",
            }
        )
        r_vec = await store.create_ref(
            {
                "title": "深夜催睡",
                "situation": "群友凌晨还在熬夜不睡觉",
                "keywords": [],
                "variants": ["快去睡觉啦 {user_name}！"],
                "mode": "soft",
            }
        )
        # Wait for any bg tasks then overwrite deterministic embeddings
        await store.set_embedding(r_kw.id, blob_intro, model_tag="fake-emb:512")
        await store.set_embedding(r_vec.id, blob_sleep, model_tag="fake-emb:512")
        emb_client.embed_one.reset_mock()

        # Case A: Keyword fast path (case-insensitive) -> 0 embed API calls!
        hits_kw = await store.recall(
            "请问 whoareyou 呀？",
            session_key="group:1001",
            bot_name="小星",
            user_name="群友甲",
            owner_name="星主",
            rng=random.Random(42),
        )
        assert len(hits_kw) == 1
        assert hits_kw[0].ref.id == r_kw.id
        assert hits_kw[0].match_source == "keyword"
        assert len(hits_kw[0].rendered_variants) == 3  # capped at 3 when > 3 variants
        assert emb_client.embed_one.await_count == 0

        # Case B: Precomputed 512d vector fallback -> 0 embed API calls!
        # Construct query vector with cosine ~0.80 to blob_sleep
        _, q_sleep_close = _unit_vec(
            512, 2, secondary=(3, 0.75)
        )  # cos = 1/sqrt(1+0.5625) = 0.8
        hits_vec = await store.recall(
            "凌晨三点了还在肝代码",
            session_key="group:1001",
            user_name="夜猫子",
            precomputed_query_vec=q_sleep_close,
            min_vector_similarity=0.60,
        )
        assert len(hits_vec) == 1
        assert hits_vec[0].ref.id == r_vec.id
        assert hits_vec[0].match_source == "vector"
        assert hits_vec[0].score >= 0.79
        assert hits_vec[0].rendered_variants == ("快去睡觉啦 夜猫子！",)
        assert emb_client.embed_one.await_count == 0

        # Case C: Below threshold (orthogonal vector, cos=0.0 < 0.60) -> empty
        _, q_ortho = _unit_vec(512, 99)
        hits_none = await store.recall(
            "今天午饭吃什么",
            session_key="group:1001",
            precomputed_query_vec=q_ortho,
            min_vector_similarity=0.60,
        )
        assert hits_none == []
        assert emb_client.embed_one.await_count == 0

        # Case D: No precomputed vec + no keyword hit -> on-demand embed_one fallback
        emb_client.embed_one = AsyncMock(
            return_value=EmbeddingResult(
                blob=blob_sleep, dimension=512, model_tag="fake-emb:512"
            )
        )
        hits_fallback = await store.recall(
            "太晚了还不睡",
            session_key="group:1002",
            user_name="群友乙",
        )
        assert len(hits_fallback) == 1
        assert hits_fallback[0].ref.id == r_vec.id
        assert hits_fallback[0].match_source == "vector"
        assert emb_client.embed_one.await_count == 1

        # Formatting checks
        reminder = format_reply_refs_reminder([hits_kw[0], hits_vec[0]], wrap_tag=True)
        assert reminder.startswith("<system-reminder>")
        assert "【优先回复 / 玩梗参考" in reminder
        assert "【可选回复 / 玩梗参考" in reminder
        assert format_reply_refs_reminder([]) == ""

        critic_hint = format_reply_refs_critic_hint([hits_kw[0]])
        assert "【授权玩梗/参考话术提示】" in critic_hint
        assert "自我介绍" in critic_hint
        assert "\n" not in critic_hint
        assert format_reply_refs_critic_hint([]) == ""

        await store.close()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_persona_scoping_ranking_probability_and_cooldown() -> None:
    db = Database(":memory:")
    await db.connect()
    try:
        now_box = [1000.0]
        store = ReplyRefStore(db, time_fn=lambda: now_box[0])
        await store.init()

        r_global = await store.create_ref(
            {
                "title": "全局自我介绍",
                "situation": "自我介绍",
                "keywords": ["你是谁"],
                "variants": ["全局回复"],
                "persona_id": "",
                "cooldown_seconds": 60,
            }
        )
        r_persona = await store.create_ref(
            {
                "title": "猫娘自我介绍",
                "situation": "自我介绍",
                "keywords": ["你是谁"],
                "variants": ["喵~ 我是猫娘"],
                "persona_id": "catgirl",
                "cooldown_seconds": 60,
            }
        )
        await store.create_ref(
            {
                "title": "其他人设",
                "situation": "自我介绍",
                "keywords": ["你是谁"],
                "variants": ["机甲回复"],
                "persona_id": "mecha",
            }
        )
        await store.create_ref(
            {
                "title": "零概率条目",
                "situation": "自我介绍",
                "keywords": ["你是谁"],
                "variants": ["永不触发"],
                "probability": 0.0,
            }
        )

        # Persona "catgirl": persona > global; "mecha" & prob=0 excluded
        hits = await store.recall(
            "你是谁", persona_id="catgirl", session_key="group:1", max_items=2
        )
        assert [h.ref.id for h in hits] == [r_persona.id, r_global.id]

        # Same session within 60s cooldown -> empty
        now_box[0] = 1030.0
        assert (
            await store.recall("你是谁", persona_id="catgirl", session_key="group:1")
            == []
        )

        # Different session -> not in cooldown!
        hits_other = await store.recall(
            "你是谁", persona_id="catgirl", session_key="group:2"
        )
        assert [h.ref.id for h in hits_other] == [r_persona.id, r_global.id]

        # After cooldown expires (t=1061.0) -> triggers again
        now_box[0] = 1061.0
        hits_after = await store.recall(
            "你是谁", persona_id="catgirl", session_key="group:1"
        )
        assert [h.ref.id for h in hits_after] == [r_persona.id, r_global.id]

        await store.close()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. SpectraBot integration: group (Speaker-only, Director clean, Critic Gate
#    hint, Trace metadata) & private chat trailing <system-reminder>
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bot_group_and_private_reply_refs_integration(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot_pr121.db"
    cfg.director.critic_gate_enabled = True
    cfg.memory.enabled = False
    cfg.kb.enabled = False
    cfg.stickers.enabled = False

    db = Database(cfg.db.path)
    await db.connect()

    emb_client = _make_fake_embedding_client()
    reply_ref_store = ReplyRefStore(db, embedding_client=emb_client)
    await reply_ref_store.init()
    blob_meme, _ = _unit_vec(512, 7)
    ref = await reply_ref_store.create_ref(
        {
            "title": "忍者杀手自我介绍",
            "situation": "群友要求自我介绍或问你是谁",
            "keywords": [],
            "variants": ["DOMO，{user_name}=SAN，我是{bot_name} DESU！"],
            "mode": "prefer",
        }
    )
    await reply_ref_store.set_embedding(ref.id, blob_meme, model_tag="fake-emb:512")
    emb_client.embed_one.reset_mock()

    captured_speaker_msgs: list[list[dict[str, Any]]] = []
    captured_critic_msgs: list[list[dict[str, Any]]] = []

    llm_client = MagicMock()
    llm_client.config = cfg.llm

    async def _run_tool_loop(
        messages: list[dict[str, Any]], **kwargs: Any
    ) -> AgentResult:
        captured_speaker_msgs.append(list(messages))
        return AgentResult(
            content="DOMO，群友甲=SAN，我是Spectra DESU！",
            messages=list(messages),
            usage=TokenUsage(),
            steps=1,
        )

    async def _complete(messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        if kwargs.get("scene") == "critic_gate":
            captured_critic_msgs.append(list(messages))
            return LLMResponse(
                content='{"verdict": "PASS", "reason": "授权玩梗自然合群"}',
                usage=TokenUsage(),
            )
        return LLMResponse(content="PASS", usage=TokenUsage())

    llm_client.run_tool_loop = AsyncMock(side_effect=_run_tool_loop)
    llm_client.complete = AsyncMock(side_effect=_complete)

    adapter = MagicMock()
    adapter.send_reply = AsyncMock(return_value=101)
    adapter.shutdown = AsyncMock()
    adapter.consume_unmute_anchor = MagicMock(return_value=None)

    bot = SpectraBot(
        cfg,
        db=db,
        llm_client=llm_client,
        adapter=adapter,
        embedding_client=emb_client,
        reply_ref_store=reply_ref_store,
        disable_background_schedulers=True,
    )
    await bot.start()
    try:
        # --- Group chat turn (Director decided reply, initiation) ---
        msg_store: MessageStore = bot._message_store  # type: ignore[assignment]
        msg_id = await msg_store.append_message(
            group_id="10001",
            user_id="20001",
            role="user",
            content="请问你是哪位呀",
            sender_name="群友甲",
            created_at=1700000100,
        )
        inbound = InboundMessage(
            db_id=msg_id,
            message_id="m1",
            self_id="99999",
            group_id="10001",
            user_id="20001",
            sender_name="群友甲",
            content="请问你是哪位呀",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=1700000100,
        )
        dir_res = DirectorResult(
            message_updates=[],
            decision=DirectorDecision(
                action="reply",
                target_msg_id=msg_id,
                reply_brief=ReplyBrief(intent="humor", focus="自我介绍"),
            ),
            latency_ms=10.0,
            degraded=False,
        )
        decision = GateDecision(
            session_key="group:10001",
            group_id="10001",
            user_id="20001",
            self_id="99999",
            messages=(inbound,),
            should_reply=True,
            reason="director_reply",
            effort="low",
            reply_to_msg_id="m1",
            batch_mentioned=False,
            shadow=False,
        )
        await bot._handle_trigger_locked(
            decision,
            director_ctx={
                "target_msg": inbound,
                "dir_res": dir_res,
                "director_payload": {"action": "reply"},
                "recalled_memories": (),
                "recalled_memory_hits": (),
                "should_quote": False,
                "reply_kind": "initiation",
                "would_backoff": False,
                "kb_recall": None,
                "focus_query_vec": blob_meme,  # reused from memory recall!
                "mentioned_other_names": [],
                "active_other_bots": [],
                "target_is_bot": False,
            },
        )

        # 1. Zero extra embedding calls because focus_query_vec was reused
        assert emb_client.embed_one.await_count == 0
        # 2. Injected ONLY in trailing <system-reminder>, NOT in system prompt
        assert len(captured_speaker_msgs) == 1
        spk_msgs = captured_speaker_msgs[0]
        assert "DOMO，群友甲=SAN" not in spk_msgs[0]["content"]
        last_user = spk_msgs[-1]["content"]
        assert "<system-reminder>" in last_user
        assert "【优先回复 / 玩梗参考" in last_user
        assert "DOMO，群友甲=SAN" in last_user

        # 3. Critic Gate received the 1-line anti-false-positive hint
        assert len(captured_critic_msgs) == 1
        critic_user = captured_critic_msgs[0][-1]["content"]
        assert "【授权玩梗/参考话术提示】" in critic_user
        assert "忍者杀手自我介绍" in critic_user

        # 4. Trace payload recorded delivery.reply_refs_matched
        tp_store: TracePayloadStore = bot._trace_payload_store  # type: ignore[assignment]
        summaries = await tp_store.list_summaries_for_session_range(
            "group:10001", min_msg_id=0, max_msg_id=999999
        )
        assert len(summaries) >= 1
        trace_payload = await tp_store.get_payload(summaries[-1]["trace_id"])
        assert trace_payload is not None
        matched = trace_payload["payload"]["delivery"]["reply_refs_matched"]
        assert len(matched) == 1
        assert matched[0]["title"] == "忍者杀手自我介绍"
        assert matched[0]["match_source"] == "vector"
        assert matched[0]["mode"] == "prefer"

        # --- Private chat turn (keyword match) ---
        await reply_ref_store.create_ref(
            {
                "title": "私聊早安",
                "situation": "私聊说早安",
                "keywords": ["早安"],
                "variants": ["早安呀 {user_name}！"],
                "mode": "soft",
            }
        )
        p_msg_id = await msg_store.append_message(
            group_id=None,
            user_id="30001",
            role="user",
            content="早安呀",
            sender_name="好友乙",
            created_at=1700000200,
        )
        p_inbound = InboundMessage(
            db_id=p_msg_id,
            message_id="pm1",
            self_id="99999",
            group_id=None,
            user_id="30001",
            sender_name="好友乙",
            content="早安呀",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=1700000200,
        )
        p_dec = GateDecision(
            session_key="private:30001",
            group_id=None,
            user_id="30001",
            self_id="99999",
            messages=(p_inbound,),
            should_reply=True,
            reason="private",
            effort="low",
            reply_to_msg_id="pm1",
            batch_mentioned=True,
            shadow=False,
        )
        await bot._handle_trigger_locked(p_dec, director_ctx=None)
        assert len(captured_speaker_msgs) == 2
        priv_msgs = captured_speaker_msgs[1]
        assert "早安呀 好友乙" not in priv_msgs[0]["content"]
        assert "<system-reminder>" in priv_msgs[-1]["content"]
        assert "【可选回复 / 玩梗参考" in priv_msgs[-1]["content"]
        assert "早安呀 好友乙！" in priv_msgs[-1]["content"]

        # --- Director batch evaluation must NOT inject reply refs into Director ---
        captured_director_kwargs: list[dict[str, Any]] = []
        fake_director = MagicMock()

        async def _fake_evaluate(*args: Any, **kwargs: Any) -> DirectorResult:
            captured_director_kwargs.append(dict(kwargs))
            return DirectorResult(
                message_updates=[],
                decision=DirectorDecision(action="ignore"),
                latency_ms=5.0,
                degraded=False,
            )

        fake_director.evaluate = AsyncMock(side_effect=_fake_evaluate)
        fake_director.close = AsyncMock()
        bot._director_client = fake_director
        msg_id2 = await msg_store.append_message(
            group_id="10001",
            user_id="20001",
            role="user",
            content="早安大家",
            sender_name="群友甲",
            created_at=1700000300,
        )
        inbound2 = InboundMessage(
            db_id=msg_id2,
            message_id="m2",
            self_id="99999",
            group_id="10001",
            user_id="20001",
            sender_name="群友甲",
            content="早安大家",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=1700000300,
        )
        await bot._process_director_batch("10001", [inbound2])
        assert len(captured_director_kwargs) == 1
        assert "早安呀" not in json.dumps(
            captured_director_kwargs[0], default=str, ensure_ascii=False
        )
        assert "玩梗参考" not in json.dumps(
            captured_director_kwargs[0], default=str, ensure_ascii=False
        )
    finally:
        await bot.close()
        await db.close()


def test_format_director_dynamic_reminder_includes_reply_refs() -> None:
    block = format_director_dynamic_reminder(
        include_datetime=False,
        reply_refs_text="【可选回复 / 玩梗参考】\n- 「打招呼」：哈喽",
    )
    assert block.startswith("<system-reminder>")
    assert "【可选回复 / 玩梗参考】" in block
    assert block.endswith("</system-reminder>")


# ---------------------------------------------------------------------------
# 5. WebUI API: CRUD, filtering, import/export, auth/CSRF & replay 403
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_webui_reply_refs_crud_import_export_and_guards(tmp_path: Path) -> None:
    db = Database(tmp_path / "webui_rr.db")
    await db.connect()
    store = ReplyRefStore(db)
    await store.init()

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text("{}", encoding="utf-8")
    app = create_webui_app(
        WebUIConfig(auth_token="secret-token"),
        config_path=cfg_path,
        reply_ref_store=store,
    )
    client = app.test_client()
    auth_headers = {
        "Authorization": "Bearer secret-token",
        "Origin": "http://localhost",
    }

    try:
        # Unauthenticated -> 401
        r_unauth = await client.get("/api/reply-refs")
        assert r_unauth.status_code == 401

        # Cross-origin CSRF -> 403
        r_csrf = await client.post(
            "/api/reply-refs",
            headers={
                "Authorization": "Bearer secret-token",
                "Origin": "https://evil.example",
            },
            json={"title": "x", "situation": "y", "variants": ["z"]},
        )
        assert r_csrf.status_code == 403

        # Replay read-only write -> 403
        r_replay = await client.post(
            "/api/reply-refs?run_id=replay_001",
            headers=auth_headers,
            json={"title": "x", "situation": "y", "variants": ["z"]},
        )
        assert r_replay.status_code == 403

        # POST create
        r_create = await client.post(
            "/api/reply-refs",
            headers=auth_headers,
            json={
                "title": "被问你是谁",
                "situation": "有人问机器人身份",
                "keywords": ["你是谁", "自我介绍"],
                "variants": ["我是{bot_name}！"],
                "persona_id": "",
                "mode": "prefer",
                "probability": 0.9,
                "cooldown_seconds": 15,
            },
        )
        assert r_create.status_code == 201
        item = (await r_create.get_json())["item"]
        ref_id = item["id"]
        assert item["title"] == "被问你是谁"
        assert item["mode"] == "prefer"

        # POST persona-scoped item
        r_create2 = await client.post(
            "/api/reply-refs",
            headers=auth_headers,
            json={
                "title": "猫娘打招呼",
                "situation": "猫娘专用问候",
                "keywords": ["喵"],
                "variants": ["喵呜 {user_name}"],
                "persona_id": "catgirl",
            },
        )
        assert r_create2.status_code == 201

        # GET list & filters
        r_all = await client.get("/api/reply-refs", headers=auth_headers)
        assert r_all.status_code == 200
        assert (await r_all.get_json())["total"] == 2

        r_global = await client.get(
            "/api/reply-refs?persona_id=__global__", headers=auth_headers
        )
        assert (await r_global.get_json())["total"] == 1

        r_cat = await client.get(
            "/api/reply-refs?persona_id=catgirl", headers=auth_headers
        )
        assert (await r_cat.get_json())["total"] == 1

        r_search = await client.get(
            "/api/reply-refs", query_string={"q": "猫娘"}, headers=auth_headers
        )
        assert (await r_search.get_json())["total"] == 1

        # PUT update
        r_put = await client.put(
            f"/api/reply-refs/{ref_id}",
            headers=auth_headers,
            json={"enabled": False, "title": "自我介绍（更新）"},
        )
        assert r_put.status_code == 200
        updated = (await r_put.get_json())["item"]
        assert updated["enabled"] is False
        assert updated["title"] == "自我介绍（更新）"

        # GET export
        r_exp = await client.get("/api/reply-refs/export", headers=auth_headers)
        assert r_exp.status_code == 200
        exp_data = await r_exp.get_json()
        assert exp_data["version"] == 1
        assert exp_data["count"] == 2

        # POST import (array & over-limit check)
        r_imp = await client.post(
            "/api/reply-refs/import",
            headers=auth_headers,
            json=[
                {
                    "title": "批量导入1",
                    "situation": "测试批量导入场景",
                    "keywords": ["测试导入"],
                    "variants": ["收到 {user_name}"],
                }
            ],
        )
        assert r_imp.status_code == 201
        assert (await r_imp.get_json())["imported"] == 1

        too_many = [
            {"title": f"t{i}", "situation": f"s{i}", "variants": ["v"]}
            for i in range(MAX_IMPORT_ITEMS + 1)
        ]
        r_too_many = await client.post(
            "/api/reply-refs/import",
            headers=auth_headers,
            json=too_many,
        )
        assert r_too_many.status_code == 400

        # DELETE
        r_del = await client.delete(f"/api/reply-refs/{ref_id}", headers=auth_headers)
        assert r_del.status_code == 200
        assert (await r_del.get_json())["deleted"] is True

        r_del_missing = await client.delete(
            "/api/reply-refs/999999", headers=auth_headers
        )
        assert r_del_missing.status_code == 404
    finally:
        await store.close()
        await db.close()


# ---------------------------------------------------------------------------
# 6. Frontend Node ESM tests & zero-innerHTML guard
# ---------------------------------------------------------------------------


def test_webui_reply_refs_html_and_node_esm() -> None:
    html_src = _WEBUI_HTML.read_text(encoding="utf-8")
    js_src = _WEBUI_JS.read_text(encoding="utf-8")

    # Security: strictly zero innerHTML anywhere in webui.js
    assert "innerHTML" not in js_src

    # Required DOM elements in webui.html
    for elem_id in (
        'id="reply-refs-panel"',
        'id="reply-refs-filter-persona"',
        'id="reply-refs-search"',
        'id="btn-reply-refs-import"',
        'id="btn-reply-refs-export"',
        'id="btn-reply-refs-new"',
        'id="reply-refs-list"',
        'id="reply-ref-modal"',
        'id="rr-field-title"',
        'id="rr-field-situation"',
        'id="rr-field-keywords"',
        'id="rr-field-variants"',
        'id="rr-field-persona"',
        'id="rr-field-mode"',
        'id="rr-field-probability"',
        'id="rr-field-cooldown"',
        'id="rr-field-enabled"',
    ):
        assert elem_id in html_src

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required for WebUI ESM tests"

    esm_script = f"""
import assert from "node:assert/strict";
import {{
  parseReplyRefKeywords,
  parseReplyRefVariants,
  formatReplyRefMatchLabel,
}} from {json.dumps(_WEBUI_JS.as_uri())};

assert.deepEqual(
  parseReplyRefKeywords("你是谁, 自我介绍，哪位、你是谁\\n  WHO  "),
  ["你是谁", "自我介绍", "哪位", "WHO"]
);
assert.deepEqual(parseReplyRefKeywords(""), []);

assert.deepEqual(
  parseReplyRefVariants("  第一条  \\n\\n第二条\\r\\n  第三条 "),
  ["第一条", "第二条", "第三条"]
);

assert.equal(
  formatReplyRefMatchLabel({{
    id: 1,
    title: "自我介绍",
    match_source: "keyword",
    score: 1.0,
    mode: "prefer",
  }}),
  "「自我介绍」· 关键词 · 优先"
);
assert.equal(
  formatReplyRefMatchLabel({{
    id: 2,
    title: "深夜催睡",
    match_source: "vector",
    score: 0.8123,
    mode: "soft",
  }}),
  "「深夜催睡」· 向量 0.81 · 软参考"
);
console.log("ESM_OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", esm_script],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, (
        f"Node ESM failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert "ESM_OK" in proc.stdout
