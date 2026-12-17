"""Regression tests for PR #78 (stability, identity, stickers, bubbles, web_cache)."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import time
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image

from spectra.bot import (
    _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT,
    _collect_active_other_members,
    _compute_mentioned_other_names,
    _compute_mentions_bot_name,
    trim_initiation_tail_bubbles,
)
from spectra.config import (
    DEFAULT_DIRECTOR_PERSONA_CARD,
    DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    DEFAULT_DIRECTOR_SYSTEM_PROMPT,
    HOT_RELOAD_NAPCAT_FIELDS,
    AppConfig,
    EmbeddingConfig,
    MemoryConfig,
    NapCatConfig,
    SegmentedReplyConfig,
    StickerConfig,
    config_change_requires_restart,
    render_bot_identity_placeholders,
)
from spectra.db import Database
from spectra.director import build_director_system_prompt, build_director_user_payload
from spectra.embedding import EmbeddingResult, pack_normalized_vector
from spectra.gate import EntryGate
from spectra.memory import MemoryStore
from spectra.messages import MessageRecord, MessageStore
from spectra.model_calls import ModelCallStore
from spectra.model_transport import ModelCallEvent, TokenUsage
from spectra.napcat import (
    InboundMessage,
    resolve_outbound_reply_segments,
    split_reply_segments,
)
from spectra.sessions import format_director_dynamic_reminder
from spectra.stickers import StickerStore
from spectra.web_search import (
    _CACHEABLE_SEARCH_TOOLS,
    WebCache,
    is_time_sensitive_query,
    norm,
    norm_web_query,
)


def _make_event(**kw: Any) -> ModelCallEvent:
    defaults: dict[str, Any] = {
        "scene": "chat_reply",
        "role_label": "speaker",
        "protocol": "openai_chat",
        "provider_host": "api.example.invalid",
        "endpoint_path": "/v1/chat/completions",
        "model": "test-model",
        "status": "ok",
        "http_status": 200,
        "started_at": time.time(),
        "latency_ms": 12.5,
        "usage": TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
        "request_payload": {"messages": [{"role": "user", "content": "hi"}]},
        "response_payload": {"choices": [{"message": {"content": "hello"}}]},
        "reasoning_content": "",
        "output_text": "hello",
        "tool_calls": None,
        "error_code": "",
        "error_body": "",
        "trace_id": "trace-1",
        "session_key": "group:100",
    }
    defaults.update(kw)
    return ModelCallEvent(**defaults)


def _make_msg(
    db_id: int,
    content: str,
    *,
    user_id: str = "20001",
    sender_name: str = "Alice",
    self_id: str = "10000",
    is_mentioned_bot: bool = False,
    starts_with_at_other: bool = False,
) -> InboundMessage:
    return InboundMessage(
        db_id=db_id,
        message_id=str(db_id),
        group_id="100",
        user_id=user_id,
        self_id=self_id,
        sender_name=sender_name,
        content=content,
        timestamp=1_700_000_000 + db_id,
        is_mentioned_bot=is_mentioned_bot,
        starts_with_at_other=starts_with_at_other,
        reply_to_message_id=None,
    )


def _png_bytes(pattern: int = 0) -> bytes:
    img = Image.new("RGB", (16, 16))
    px = img.load()
    assert px is not None
    for y in range(16):
        for x in range(16):
            if pattern == 0:
                v = 255 if x < 8 else 0
            else:
                v = 255 if (x + y) % 2 == 0 else 0
            px[x, y] = (v, (v + pattern * 60) % 256, 255 - v)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. P0-1: ModelCallStore async writer & deadlock regression
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_call_store_does_not_deadlock_event_loop(tmp_path: Path) -> None:
    db_path = tmp_path / "deadlock.db"
    db = Database(db_path)
    await db.connect()
    await db.execute("CREATE TABLE IF NOT EXISTS dummy (id INTEGER PRIMARY KEY)")

    store = ModelCallStore(db_path)
    assert store._busy_timeout_ms <= 2000

    max_gap = 0.0
    stop_hb = False

    async def _heartbeat() -> None:
        nonlocal max_gap
        prev = time.monotonic()
        while not stop_hb:
            await asyncio.sleep(0.02)
            now = time.monotonic()
            max_gap = max(max_gap, now - prev)
            prev = now

    hb_task = asyncio.create_task(_heartbeat())
    try:
        async with db.transaction() as tx:
            await tx.execute("INSERT INTO dummy (id) VALUES (1)")
            # Trigger many concurrent sync record() calls while BEGIN IMMEDIATE is held.
            for i in range(20):
                cid = store.record(_make_event(trace_id=f"t-{i}"))
                assert isinstance(cid, int) and cid > 0
            await asyncio.sleep(0.4)
        # Wait for writer thread to flush after tx commits.
        assert await asyncio.to_thread(store.flush, 3.0)
    finally:
        stop_hb = True
        await hb_task
        store.close()
        await db.close()

    assert max_gap < 0.5, f"Event loop blocked for {max_gap:.3f}s"

    # Re-open to verify rows persisted cleanly.
    verify = ModelCallStore(db_path)
    try:
        rows = verify.list_calls(limit=50)
        assert len(rows) == 20
    finally:
        verify.close()


def test_model_call_store_drops_when_queue_full_and_closes_without_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db_path = tmp_path / "full.db"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        store = ModelCallStore(db_path, queue_maxsize=2, busy_timeout_ms=500)
        # Block the writer thread by holding _lock.
        with store._lock:
            store.record(_make_event(scene="s1"))
            store.record(_make_event(scene="s2"))
            # Give writer thread a tiny moment to dequeue s1 and wait on _lock.
            time.sleep(0.05)
            with caplog.at_level(logging.WARNING, logger="spectra.model_calls"):
                results = [
                    store.record(_make_event(scene=f"drop-{i}")) for i in range(10)
                ]
            assert any(r is None for r in results)
            assert any("queue full" in rec.message for rec in caplog.records)
        store.close()
        assert not store._writer_thread.is_alive()

    res_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert res_warnings == []


# ---------------------------------------------------------------------------
# 2. Identity config & generic anti-collision
# ---------------------------------------------------------------------------


def test_identity_config_hot_reload_and_zero_hardcoded_names() -> None:
    cfg = AppConfig()
    assert isinstance(cfg.napcat, NapCatConfig)
    assert cfg.napcat.bot_aliases == []
    assert "bot_aliases" in HOT_RELOAD_NAPCAT_FIELDS

    updated = cfg.model_copy(deep=True)
    updated.napcat.bot_aliases = ["AliasOne", "AliasTwo"]
    assert config_change_requires_restart(cfg, updated) is False

    assert "鲸团" not in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    assert "大肥鱼" not in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "小鲸鱼" not in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "D指导" not in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "{bot_name}" in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "{bot_aliases}" in DEFAULT_DIRECTOR_PERSONA_CARD
    assert "被直接问到正事时靠谱" in DEFAULT_DIRECTOR_PERSONA_CARD

    # Honesty boundary for video & unfetched links in both Director and Speaker.
    assert (
        "视频" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
        and "链接" in DEFAULT_DIRECTOR_SYSTEM_PROMPT
    )
    assert (
        "视频" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
        and "链接" in _GROUP_SPEAKER_NO_EMPTY_TALK_PROMPT
    )

    # Maintain PR #63 zero-standalone-bot-word invariant.
    for blob in (
        DEFAULT_DIRECTOR_PERSONA_CARD,
        DEFAULT_DIRECTOR_SYSTEM_PROMPT,
        DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
    ):
        assert re.search(r"\bbot\b", blob, flags=re.IGNORECASE) is None


def test_render_bot_identity_placeholders_safe_and_director_prompt() -> None:
    tpl = '我是{bot_name}（别名：{bot_aliases}），JSON示例={"k": "{unknown}"}'
    rendered = render_bot_identity_placeholders(
        tpl, bot_name="StarBot", bot_aliases=["星宝", "STARBOT", "小星"]
    )
    assert '我是StarBot（别名：星宝 / 小星），JSON示例={"k": "{unknown}"}' == rendered

    rendered_empty = render_bot_identity_placeholders(
        "{bot_name} / {bot_aliases}", bot_name="StarBot", bot_aliases=[]
    )
    assert rendered_empty == "StarBot / 无"

    sys_prompt = build_director_system_prompt(
        bot_name="StarBot", bot_aliases=["星宝", "小星"]
    )
    assert "StarBot" in sys_prompt
    assert "星宝 / 小星" in sys_prompt
    assert "{bot_name}" not in sys_prompt
    assert "{bot_aliases}" not in sys_prompt

    payload = build_director_user_payload(active_other_members=["Alpha", "Beta"])
    assert payload["active_other_members"] == ["Alpha", "Beta"]


def test_anti_collision_helpers_and_bystander_continuation() -> None:
    history = [
        MessageRecord(1, "100", "20001", "Starry", "user", "hi", 100),
        MessageRecord(2, "100", "20002", "A", "user", "short", 101),
        MessageRecord(3, "100", "10000", "StarBot", "assistant", "hey", 102),
        MessageRecord(4, "100", "20003", "starbot", "user", "imposter", 103),
        MessageRecord(5, "100", "20004", "星宝", "user", "alias clash", 104),
    ]
    batch = [
        _make_msg(6, "Starry 今天打得不错", user_id="20005", sender_name="Charlie"),
    ]
    others = _collect_active_other_members(
        history, batch, self_id="10000", bot_name="StarBot", bot_aliases=["星宝", "星"]
    )
    assert others == ["Starry", "Charlie"]

    # mentions_bot_name: exact bot_name or len>=2 alias, not starts_with_at_other.
    assert _compute_mentions_bot_name(
        _make_msg(7, "星宝在吗"), bot_name="StarBot", bot_aliases=["星宝", "星"]
    )
    assert not _compute_mentions_bot_name(
        _make_msg(8, "星星真亮"), bot_name="StarBot", bot_aliases=["星"]
    )
    assert not _compute_mentions_bot_name(
        _make_msg(9, "@Starry 星宝", starts_with_at_other=True),
        bot_name="StarBot",
        bot_aliases=["星宝"],
    )
    assert not _compute_mentions_bot_name(
        _make_msg(10, "Starry 厉害"), bot_name="StarBot", bot_aliases=["星宝"]
    )

    # mentioned_other_names: only when not @Bot and not mentions_bot_name.
    assert _compute_mentioned_other_names(
        _make_msg(10, "Starry 厉害"),
        mentions_bot_name=False,
        active_other_members=others,
    ) == ["Starry"]
    assert (
        _compute_mentioned_other_names(
            _make_msg(11, "Starry 厉害", is_mentioned_bot=True),
            mentions_bot_name=False,
            active_other_members=others,
        )
        == []
    )
    assert (
        _compute_mentioned_other_names(
            _make_msg(12, "Starry 找星宝"),
            mentions_bot_name=True,
            active_other_members=others,
        )
        == []
    )

    # Gate: 60s bystander window treats mentions_bot_name=True as continuation
    # even when is_to_self=False.
    now = 1000.0
    gate = EntryGate(AppConfig(), MagicMock(spec=MessageStore), clock_fn=lambda: now)
    gate.record_group_reply(
        "100", reply_kind="initiation", target_user_id="20001", now=now
    )

    assert (
        gate.classify_group_reply_kind(
            "100",
            batch_mentioned=False,
            is_to_self=False,
            target_user_id="20005",
            intervening_other_messages=0,
            mentions_bot_name=True,
            now=now + 30.0,
        )
        == "continuation"
    )
    # Outside 60s bystander window -> initiation.
    assert (
        gate.classify_group_reply_kind(
            "100",
            batch_mentioned=False,
            is_to_self=False,
            target_user_id="20005",
            intervening_other_messages=0,
            mentions_bot_name=True,
            now=now + 75.0,
        )
        == "initiation"
    )


@pytest.mark.asyncio
async def test_user_profile_alias_deconfliction(tmp_path: Path) -> None:
    db = Database(tmp_path / "mem.db")
    await db.connect()
    try:
        store = MemoryStore(db, MemoryConfig(enabled=True))
        await store.init()
        await store.patch_user_profile(
            "20001",
            aliases=["StarBot", "星宝", "阿明"],
            interaction_style="爱玩RPG的群友",
        )
        await store.patch_user_profile(
            "20002",
            aliases=["starbot"],
            interaction_style="只撞名的群友",
        )
        excluded = ("StarBot", "星宝")

        entry1 = await store.get_public_user_brief_entry(
            "20001", fallback_name="路人甲", excluded_aliases=excluded
        )
        assert entry1 is not None and entry1[0] == "阿明(20001)"

        entry2 = await store.get_public_user_brief_entry(
            "20002", fallback_name="真实昵称", excluded_aliases=excluded
        )
        assert entry2 is not None and entry2[0] == "真实昵称(20002)"

        hint = await store.render_public_user_hint("20001", excluded_aliases=excluded)
        assert "阿明" in hint and "StarBot" not in hint and "星宝" not in hint

        priv = await store.render_private_profile("20001", excluded_aliases=excluded)
        assert "阿明" in priv and "StarBot" not in priv and "星宝" not in priv

        snap, _ = await store.render_group_snapshot_with_top_users(
            "100", ["20001", "20002"], excluded_aliases=excluded
        )
        assert "阿明(20001)" in snap and "StarBot" not in snap
        await store.close()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. P1-1: Sticker 512d asymmetric re-embed & query alignment
# ---------------------------------------------------------------------------


class _AsymEmbedder:
    def __init__(
        self, *, dim: int = 512, tag: str = "text-embedding-v4:512:asym"
    ) -> None:
        self._config = EmbeddingConfig(
            api_key="sk-test",
            base_url="https://api.example.invalid/v1",
            model="text-embedding-v4",
            dimensions=dim,
        )
        self.dim = dim
        self.tag = tag
        self.doc_calls: list[tuple[list[str], str | None, int | None]] = []
        self.query_calls: list[tuple[str, str | None, int | None]] = []
        self.on_doc_call: Any = None

    def resolve_target_model_tag(self, *, asymmetric: bool = False) -> str:
        return self.tag if asymmetric else f"text-embedding-v4:{self.dim}"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        if "开心" in text or "哈哈" in text:
            v[0] = 1.0
        else:
            v[1] = 1.0
        return v

    async def embed_texts(
        self,
        texts: list[str],
        *,
        scene: str = "",
        text_type: str | None = None,
        dimensions: int | None = None,
    ) -> list[EmbeddingResult]:
        _ = scene
        self.doc_calls.append((list(texts), text_type, dimensions))
        if self.on_doc_call is not None:
            await self.on_doc_call()
        out = []
        for t in texts:
            blob, d = pack_normalized_vector(self._vec(t))
            out.append(EmbeddingResult(blob=blob, dimension=d, model_tag=self.tag))
        return out

    async def embed_one(
        self,
        text: str,
        *,
        scene: str = "",
        text_type: str | None = None,
        dimensions: int | None = None,
    ) -> EmbeddingResult:
        _ = scene
        self.query_calls.append((text, text_type, dimensions))
        blob, d = pack_normalized_vector(self._vec(text))
        return EmbeddingResult(blob=blob, dimension=d, model_tag=self.tag)


@pytest.mark.asyncio
async def test_sticker_reembed_cas_and_query_alignment(tmp_path: Path) -> None:
    db = Database(tmp_path / "stickers.db")
    await db.connect()
    try:
        embedder = _AsymEmbedder()
        cfg = StickerConfig(
            enabled=True, storage_dir=tmp_path / "img", min_similarity=0.5
        )
        store = StickerStore(db, cfg, embedding_client=embedder)  # type: ignore[arg-type]
        await store.init()

        rec1, _ = await store.add_sticker_bytes(
            _png_bytes(0),
            description="开心大笑的猫猫",
            use_vlm=False,
            now=100,
        )
        rec2, _ = await store.add_sticker_bytes(
            _png_bytes(1),
            description="委屈流泪的猫猫",
            use_vlm=False,
            now=101,
        )
        assert rec1 is not None and rec2 is not None

        # Downgrade both rows to legacy 1024d tag.
        old_blob, _ = pack_normalized_vector([1.0] * 1024)
        await db.execute(
            "UPDATE stickers SET embedding = ?, "
            "embedding_model = 'text-embedding-v4:1024'",
            (old_blob,),
        )

        # Simulate concurrent CAS change on rec2 while embed_texts runs outside tx.
        async def _concurrent_update() -> None:
            await db.execute(
                "UPDATE stickers SET embedding_model = 'concurrent-new:512:asym' "
                "WHERE id = ?",
                (rec2.id,),
            )

        embedder.on_doc_call = _concurrent_update
        updated, failed = await store.reembed_stale_stickers(
            batch_size=10, max_concurrency=2
        )
        assert updated == 1 and failed == 0
        assert embedder.doc_calls[-1][1] == "document"
        assert embedder.doc_calls[-1][2] == 512

        r1 = await store.get_sticker(rec1.id)
        r2 = await store.get_sticker(rec2.id)
        assert r1 is not None and r1.embedding_model == "text-embedding-v4:512:asym"
        assert r2 is not None and r2.embedding_model == "concurrent-new:512:asym"

        # Query side passes text_type="query" and dimensions=512 and finds rec1.
        hits = await store.search_stickers("哈哈", group_id="100", user_id="u1")
        assert embedder.query_calls[-1] == ("哈哈", "query", 512)
        assert hits and hits[0].record.id == rec1.id

        await store.close()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. P1-8 + P2-7: Newline-first bubble splitting & trimmer
# ---------------------------------------------------------------------------


def test_newline_first_bubble_splitting_and_trimmer_p2_7() -> None:
    seg = SegmentedReplyConfig()

    # Newlines always split into separate bubbles (re.DOTALL no longer swallows them).
    pairs = split_reply_segments("躺着晃尾巴呢\n趴桌子上发呆", seg)
    assert [c for _, c in pairs] == ["躺着晃尾巴呢", "趴桌子上发呆"]

    # Empty lines skipped; intra-line punctuation still splits.
    pairs2 = split_reply_segments("又三点？你是猫头鹰吧\n\n快睡吧", seg)
    assert [c for _, c in pairs2] == ["又三点？", "你是猫头鹰吧", "快睡吧"]

    # resolve_outbound_reply_segments respects enable and words_count_threshold.
    disabled = SegmentedReplyConfig(enable=False)
    assert len(resolve_outbound_reply_segments("第一行\n第二行", disabled)) == 1
    short_cap = SegmentedReplyConfig(words_count_threshold=5)
    assert (
        len(resolve_outbound_reply_segments("第一行很长\n第二行很长", short_cap)) == 1
    )
    assert len(resolve_outbound_reply_segments("看代码\n```py\nx=1\n```", seg)) == 1

    # Trimmer sees newline-separated tail without punctuation and preserves newlines.
    out, trimmed, _ = trim_initiation_tail_bubbles(
        "第一行\n第二行\n要不要我帮你看看", intent="react", seg_cfg=seg
    )
    assert out == "第一行\n第二行"
    assert trimmed == ["要不要我帮你看看"]

    # Trimmer honors enable=False and words_count_threshold.
    out_d, trimmed_d, _ = trim_initiation_tail_bubbles(
        "第一行\n要不要我帮你看看", intent="react", seg_cfg=disabled
    )
    assert trimmed_d == [] and out_d == "第一行\n要不要我帮你看看"

    # P2-7 false positive fixes.
    for safe_tail in ("要不是你提醒我都忘了", "还不如睡觉", "想多了的话会难受"):
        _, tr, _ = trim_initiation_tail_bubbles(
            f"哈哈确实。{safe_tail}", intent="react", seg_cfg=seg
        )
        assert tr == [], f"Unexpectedly trimmed: {safe_tail}"

    _, tr_start, _ = trim_initiation_tail_bubbles(
        "今天好累。不如早点睡吧", intent="react", seg_cfg=seg
    )
    assert tr_start == ["不如早点睡吧"]


# ---------------------------------------------------------------------------
# 5. P1-7: web_cache freshness, count key, and C#/C++ collision fix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_cache_freshness_count_and_norm_web_query(tmp_path: Path) -> None:
    assert "news_search_serpapi" not in _CACHEABLE_SEARCH_TOOLS

    assert norm_web_query("C# 教程") != norm_web_query("C 教程")
    assert norm_web_query("C++ 入门") != norm_web_query("C 入门")
    # Shared KB norm() stays unchanged.
    assert norm("C# 教程") == norm("C 教程")

    for volatile in (
        "今天北京天气",
        "现在股价多少",
        "最新比分",
        "2026年5月新闻",
        "实时汇率",
    ):
        assert is_time_sensitive_query(volatile) is True
    assert is_time_sensitive_query("Python asyncio 原理") is False

    db = Database(tmp_path / "wc.db")
    await db.connect()
    try:
        cache = WebCache(db, wall_clock_fn=lambda: 1000.0)
        await cache.init()

        calls = 0

        async def _fetch(label: str) -> str:
            nonlocal calls
            calls += 1
            return f"res:{label}:{calls}"

        # Volatile query bypasses cache read and write.
        r1 = await cache.get_or_fetch("tavily", "今天天气", lambda: _fetch("w1"))
        r2 = await cache.get_or_fetch("tavily", "今天天气", lambda: _fetch("w2"))
        assert r1 != r2 and calls == 2

        # count is part of the cache key.
        c3a = await cache.get_or_fetch(
            "tavily", "Python asyncio", lambda: _fetch("c3"), count=3
        )
        c3b = await cache.get_or_fetch(
            "tavily", "Python asyncio", lambda: _fetch("c3b"), count=3
        )
        c10 = await cache.get_or_fetch(
            "tavily", "Python asyncio", lambda: _fetch("c10"), count=10
        )
        assert c3a == c3b and c3a != c10 and calls == 4

        # C# vs C do not collide.
        cs = await cache.get_or_fetch("tavily", "C# 教程", lambda: _fetch("cs"))
        cc = await cache.get_or_fetch("tavily", "C 教程", lambda: _fetch("c"))
        assert cs != cc and calls == 6
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. P2-5 & P2-10
# ---------------------------------------------------------------------------


def test_gate_hydrate_backfills_last_proactive_at_and_p2_10_reminder() -> None:
    mono = 5000.0
    gate = EntryGate(AppConfig(), MagicMock(spec=MessageStore), clock_fn=lambda: mono)
    gate.hydrate_hourly_reply_timestamps(
        {"100": [1000.0, 1500.0, 1900.0]},
        wall_now=2000.0,
    )
    assert gate._last_proactive_at["100"] == pytest.approx(mono - 100.0)

    # P2-10: Director degraded + mentioned must NOT inject 1-bubble/no-question line.
    rem_deg = format_director_dynamic_reminder(
        reply_kind="mentioned",
        director_degraded=True,
        mentioned_other_names=["Starry"],
    )
    assert "1 条气泡为主" not in rem_deg
    assert "Starry" in rem_deg and "严禁认领其身份" in rem_deg

    # Non-degraded without help intent still injects 1-bubble line.
    rem_ok = format_director_dynamic_reminder(
        reply_kind="mentioned",
        director_degraded=False,
    )
    assert "1 条气泡为主" in rem_ok
