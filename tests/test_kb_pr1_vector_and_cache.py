"""Tests for KB PR1: VectorIndex, asymmetric embeddings, re-embed, recall, web_cache."""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from tenacity import wait_none

from spectra.bot import _recall_hit_sort_key, _select_recall_queries
from spectra.config import (
    AppConfig,
    EmbeddingConfig,
    MemoryConfig,
    WebSearchConfig,
)
from spectra.db import Database
from spectra.embedding import (
    EmbeddingClient,
    EmbeddingResult,
    format_embedding_model_tag,
    pack_normalized_vector,
)
from spectra.memory import MemorySearchHit, MemoryStore
from spectra.napcat import InboundMessage
from spectra.providers import should_send_embedding_text_type
from spectra.vector_index import VectorIndex
from spectra.web_search import (
    DEFAULT_WEB_CACHE_RETENTION_SEC,
    DEFAULT_WEB_CACHE_TTL_SEC,
    WebCache,
    WebSearchToolkit,
    norm,
)


def _emb_resp(vectors: list[list[float]]) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": vec}
            for i, vec in enumerate(vectors)
        ],
        "usage": {"prompt_tokens": len(vectors) * 4, "total_tokens": len(vectors) * 4},
    }


def _mk_msg(
    db_id: int,
    user_id: str,
    content: str,
    *,
    reply_to: str | None = None,
    is_pure_sticker: bool = False,
) -> InboundMessage:
    return InboundMessage(
        db_id=db_id,
        message_id=f"m-{db_id}",
        self_id="999",
        group_id="100",
        user_id=user_id,
        sender_name=f"user_{user_id}",
        content=content,
        is_mentioned_bot=False,
        starts_with_at_other=False,
        timestamp=1700000000 + db_id,
        reply_to_message_id=reply_to,
        is_pure_sticker=is_pure_sticker,
    )


# ---------------------------------------------------------------------------
# 1. VectorIndex
# ---------------------------------------------------------------------------


async def test_vector_index_rebuild_normalize_and_filter() -> None:
    b1, _ = pack_normalized_vector([3.0, 4.0, 0.0])  # [0.6, 0.8, 0.0]
    nan_blob = struct.pack("<3f", float("nan"), 1.0, 0.0)
    zero_blob = struct.pack("<3f", 0.0, 0.0, 0.0)

    idx = VectorIndex()
    assert idx.is_dirty is True
    assert idx.version == 0
    assert idx.built_version == -1

    count = idx.rebuild(
        [
            (1, b1),
            (2, [0.0, 1.0, 0.0]),
            (3, nan_blob),
            (4, zero_blob),
            (5, [1.0, 0.0]),  # dim mismatch
        ],
        model_tag="m:3",
    )
    assert count == 2
    assert idx.is_dirty is False
    assert idx.model_tag == "m:3"
    assert idx.dimension == 3
    assert idx.ids == (1, 2)
    assert idx.matrix.dtype == np.float32
    assert idx.invalid_ids == frozenset({3, 4, 5})
    assert 1 in idx and 3 not in idx

    hits = await idx.search([0.0, 1.0, 0.0], top_k=2, min_score=0.5)
    assert [h[0] for h in hits] == [2, 1]
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert hits[1][1] == pytest.approx(0.8, abs=1e-5)

    # allowed_ids restriction
    hits_allowed = idx.search_sync([0.0, 1.0, 0.0], allowed_ids={1})
    assert [h[0] for h in hits_allowed] == [1]

    # boolean mask restriction
    mask = np.array([True, False], dtype=bool)
    hits_mask = idx.search_sync([0.0, 1.0, 0.0], mask=mask)
    assert [h[0] for h in hits_mask] == [1]

    with pytest.raises(ValueError, match="at most one"):
        idx.search_sync([1.0, 0.0, 0.0], allowed_ids={1}, mask=mask)


async def test_vector_index_lazy_rebuild_coalesce_and_concurrent_invalidation() -> None:
    calls = 0
    gate = asyncio.Event()

    async def loader() -> list[tuple[int, list[float]]]:
        nonlocal calls
        calls += 1
        await gate.wait()
        return [(10, [1.0, 0.0])]

    idx = VectorIndex(loader=loader, offload_threshold=1)

    # Concurrent callers without invalidation coalesce into a single rebuild.
    t1 = asyncio.create_task(idx.search([1.0, 0.0], model_tag="t:2"))
    t2 = asyncio.create_task(idx.search([1.0, 0.0], model_tag="t:2"))
    await asyncio.sleep(0.01)
    gate.set()

    r1, r2 = await asyncio.gather(t1, t2)
    assert calls == 1
    assert r1[0][0] == 10 and r2[0][0] == 10
    assert idx.is_dirty is False

    # Subsequent search without invalidate reuses matrix.
    await idx.search([1.0, 0.0], model_tag="t:2")
    assert calls == 1

    # Invalidate while loader is in flight -> index stays dirty after rebuild.
    gate.clear()
    idx.invalidate()
    t3 = asyncio.create_task(idx.search([1.0, 0.0], model_tag="t:2"))
    await asyncio.sleep(0.01)
    idx.invalidate()
    gate.set()
    await t3
    assert calls == 2
    assert idx.is_dirty is True

    # Next search rebuilds once more and becomes clean.
    await idx.search([1.0, 0.0], model_tag="t:2")
    assert calls == 3
    assert idx.is_dirty is False


def test_vector_index_upsert_and_remove() -> None:
    idx = VectorIndex()
    idx.rebuild([(1, [1.0, 0.0])], model_tag="t:2")

    assert idx.upsert(2, [0.0, 2.0], model_tag="t:2") is True
    assert len(idx) == 2 and not idx.is_dirty
    assert idx.upsert(1, [0.0, 1.0], model_tag="t:2") is True
    assert len(idx) == 2

    # Mismatched model_tag invalidates.
    assert idx.upsert(3, [1.0, 0.0], model_tag="other:2") is False
    assert idx.is_dirty is True

    idx.rebuild([(1, [1.0, 0.0]), (2, [0.0, 1.0])], model_tag="t:2")
    assert idx.remove(1) is True
    assert idx.ids == (2,)
    assert idx.remove(999) is False
    assert idx.remove(2) is True
    assert len(idx) == 0


# ---------------------------------------------------------------------------
# 2. Asymmetric text_type & dimensions=512
# ---------------------------------------------------------------------------


def test_embedding_config_defaults_and_tag() -> None:
    cfg = EmbeddingConfig()
    assert cfg.dimensions == 512
    assert cfg.text_type_mode == "auto"

    assert (
        format_embedding_model_tag("text-embedding-v4", 512) == "text-embedding-v4:512"
    )
    assert (
        format_embedding_model_tag("text-embedding-v4", 512, asymmetric=True)
        == "text-embedding-v4:512:asym"
    )
    assert should_send_embedding_text_type("text-embedding-v4", "auto") is True
    assert should_send_embedding_text_type("text-embedding-v3", "auto") is True
    assert should_send_embedding_text_type("text-embedding-3-small", "auto") is False
    assert should_send_embedding_text_type("bge-m3", "auto") is False
    assert should_send_embedding_text_type("bge-m3", "always") is True
    assert should_send_embedding_text_type("text-embedding-v4", "never") is False


async def test_embedding_client_asymmetric_payload_and_compat() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        return httpx.Response(200, json=_emb_resp([[1.0, 0.0] for _ in body["input"]]))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        dash = EmbeddingClient(
            EmbeddingConfig(model="text-embedding-v4", api_key="sk-x"),
            http_client=http,
            retry_wait=wait_none(),
        )
        assert (
            dash.resolve_target_model_tag(asymmetric=True)
            == "text-embedding-v4:512:asym"
        )
        doc_res = await dash.embed_one("doc", text_type="document")
        qry_res = await dash.embed_one("qry", text_type="query")
        sym_res = await dash.embed_one("sym")

        assert doc_res is not None and qry_res is not None and sym_res is not None
        assert seen[0]["dimensions"] == 512
        assert seen[0]["text_type"] == "document"
        assert seen[1]["text_type"] == "query"
        assert "text_type" not in seen[2]
        assert doc_res.model_tag == "text-embedding-v4:2:asym"
        assert qry_res.model_tag == "text-embedding-v4:2:asym"
        assert sym_res.model_tag == "text-embedding-v4:2"

        with pytest.raises(ValueError, match="text_type"):
            await dash.embed_one("bad", text_type="invalid")  # type: ignore[arg-type]

        # Non-DashScope OpenAI-compatible model omits text_type in auto mode.
        openai_client = EmbeddingClient(
            EmbeddingConfig(
                base_url="https://api.openai.com/v1",
                model="text-embedding-3-small",
                api_key="sk-o",
                dimensions=256,
            ),
            http_client=http,
            retry_wait=wait_none(),
        )
        o_res = await openai_client.embed_one("hello", text_type="query")
        assert o_res is not None
        assert seen[3]["dimensions"] == 256
        assert "text_type" not in seen[3]
        assert o_res.model_tag == "text-embedding-3-small:2"


# ---------------------------------------------------------------------------
# 3. Safe startup background re-embedding (concurrency=2, CAS, outside tx)
# ---------------------------------------------------------------------------


async def test_reembed_stale_memories_cas_concurrency_and_partial_failure(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "mem.db")
    await db.connect()

    active = 0
    max_active = 0
    batch_num = 0
    first_batch_entered = asyncio.Event()
    release_first_batch = asyncio.Event()
    seen_text_types: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_text_types.append(body.get("text_type"))
        return httpx.Response(200, json=_emb_resp([[0.0, 1.0] for _ in body["input"]]))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = EmbeddingClient(
            EmbeddingConfig(
                model="text-embedding-v4",
                api_key="sk-x",
                dimensions=2,
                max_retries=0,
            ),
            http_client=http,
            retry_wait=wait_none(),
        )
        orig_embed_texts = client.embed_texts

        async def traced_embed_texts(
            texts: Any, *, scene: str = "embedding", text_type: Any = None, **kw: Any
        ) -> Any:
            nonlocal active, max_active, batch_num
            batch_num += 1
            cur_batch = batch_num
            active += 1
            max_active = max(max_active, active)
            try:
                if cur_batch == 1:
                    first_batch_entered.set()
                    await release_first_batch.wait()
                elif cur_batch == 2:
                    # Simulate a transient failure on batch 2.
                    return [None] * len(texts)
                else:
                    await asyncio.sleep(0.02)
                return await orig_embed_texts(
                    texts, scene=scene, text_type=text_type, **kw
                )
            finally:
                active -= 1

        client.embed_texts = traced_embed_texts  # type: ignore[method-assign]

        store = MemoryStore(db, MemoryConfig(), embedding_client=client)
        await store.init()

        old_blob, old_dim = pack_normalized_vector([1.0, 0.0])
        old_emb = EmbeddingResult(old_blob, old_dim, "text-embedding-v4:1024")
        ids: list[int] = []
        for i in range(25):
            mid = await store.add_memory(
                kind="fact",
                content=f"memory item {i}",
                visibility="group_only",
                source_group_id="100",
                embedding=old_emb,
            )
            ids.append(mid)
        # Clear embedding for last 5 to simulate NULL embedding rows.
        await db.execute(
            f"UPDATE memory_items SET embedding = NULL, embedding_model = NULL "
            f"WHERE id IN ({','.join(str(x) for x in ids[20:])})"
        )

        # Warm the vector index before re-embedding to verify incremental refresh.
        store.vector_index.rebuild([], model_tag="text-embedding-v4:2:asym")
        assert store.vector_index.model_tag == "text-embedding-v4:2:asym"
        assert len(store.vector_index) == 0

        task = store.start_reembed_task(batch_size=10, max_concurrency=2)
        assert task is not None
        assert store.start_reembed_task() is task  # idempotent

        await first_batch_entered.wait()
        # DB must remain writable while HTTP is in flight (HTTP outside tx).
        concurrent_id = ids[0]
        await db.execute(
            "UPDATE memory_items SET content = 'updated concurrently' WHERE id = ?",
            (concurrent_id,),
        )
        release_first_batch.set()

        updated, failed = await task
        assert max_active <= 2
        assert failed == 10  # batch 2 failed
        # Batch 1 had 10 (1 skipped by CAS -> 9), batch 3 had 5 -> 14 updated.
        assert updated == 14
        assert all(tt == "document" for tt in seen_text_types)

        # CAS-protected row kept its new content and old tag (not overwritten).
        row0 = await store.get_memory(concurrent_id)
        assert row0 is not None
        assert row0.content == "updated concurrently"
        assert row0.embedding_model == "text-embedding-v4:1024"

        # Failed batch 2 rows kept their old tag and intact content.
        row10 = await store.get_memory(ids[10])
        assert row10 is not None
        assert row10.content == "memory item 10"
        assert row10.embedding_model == "text-embedding-v4:1024"

        # Updated row got the new asymmetric tag and was refreshed in VectorIndex.
        row1 = await store.get_memory(ids[1])
        assert row1 is not None
        assert row1.embedding_model == "text-embedding-v4:2:asym"
        assert ids[1] in store.vector_index

        await store.close()
    await db.close()


# ---------------------------------------------------------------------------
# 4. Multi-topic recall fix + vector reuse + LRU cache
# ---------------------------------------------------------------------------


def test_select_recall_queries_focus_and_secondary() -> None:
    m1 = _mk_msg(1, "u1", "topic alpha question")
    m2 = _mk_msg(2, "u2", "topic beta discussion")
    m3 = _mk_msg(3, "u3", "[sticker]", is_pure_sticker=True)
    m4 = _mk_msg(4, "u1", "topic alpha followup")

    queries = _select_recall_queries(m4, (m1, m2, m3, m4))
    assert queries == ["topic alpha followup", "topic beta discussion"]

    # Single speaker same thread -> only focus.
    single = _select_recall_queries(m4, (m1, m4))
    assert single == ["topic alpha followup"]

    # Different reply thread preferred over plain different speaker.
    m5 = _mk_msg(5, "u4", "replying to old thread", reply_to="m-old")
    queries_reply = _select_recall_queries(m4, (m1, m5, m2, m4))
    assert queries_reply == ["topic alpha followup", "replying to old thread"]


async def test_search_memories_lru_cache_and_precomputed_embedding(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "recall.db")
    await db.connect()

    api_calls: list[dict[str, Any]] = []
    vec_map = {
        "coffee": [1.0, 0.0],
        "linux": [0.0, 1.0],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        api_calls.append(body)
        vecs = [vec_map.get(t, [0.5, 0.5]) for t in body["input"]]
        return httpx.Response(200, json=_emb_resp(vecs))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = EmbeddingClient(
            EmbeddingConfig(model="text-embedding-v4", api_key="sk-x", dimensions=2),
            http_client=http,
            retry_wait=wait_none(),
        )
        store = MemoryStore(
            db,
            MemoryConfig(min_vector_similarity=0.5),
            embedding_client=client,
        )
        await store.init()

        b_coffee, _ = pack_normalized_vector([1.0, 0.0])
        b_linux, _ = pack_normalized_vector([0.0, 1.0])
        id_coffee = await store.add_memory(
            kind="preference",
            content="likes espresso coffee",
            visibility="group_only",
            source_group_id="100",
            embedding=EmbeddingResult(b_coffee, 2, "text-embedding-v4:2:asym"),
        )
        id_linux = await store.add_memory(
            kind="fact",
            content="runs arch linux",
            visibility="group_only",
            source_group_id="100",
            embedding=EmbeddingResult(b_linux, 2, "text-embedding-v4:2:asym"),
        )
        assert len(api_calls) == 0

        # Single batched call for 2 distinct queries.
        embs = await store.embed_query_texts(["coffee", "linux"])
        assert len(api_calls) == 1
        assert api_calls[0]["input"] == ["coffee", "linux"]
        assert api_calls[0]["text_type"] == "query"

        # Reuse precomputed embeddings -> 0 additional API calls.
        merged: dict[int, MemorySearchHit] = {}
        for rq, emb in zip(["coffee", "linux"], embs, strict=True):
            for h in await store.search_memories(
                rq,
                group_id="100",
                query_embedding=emb,
                allow_embed_fetch=False,
            ):
                prev = merged.get(h.item.id)
                if prev is None or _recall_hit_sort_key(h) > _recall_hit_sort_key(prev):
                    merged[h.item.id] = h
        assert set(merged.keys()) == {id_coffee, id_linux}
        assert len(api_calls) == 1

        # Repeating search_memories("coffee") hits LRU cache -> still 1 API call.
        cached_hits = await store.search_memories("coffee", group_id="100")
        assert [h.item.id for h in cached_hits] == [id_coffee]
        assert len(api_calls) == 1

        # Passing raw Sequence[float] also skips API call.
        raw_hits = await store.search_memories(
            "anything",
            group_id="100",
            query_embedding=[0.0, 1.0],
        )
        assert [h.item.id for h in raw_hits] == [id_linux]
        assert len(api_calls) == 1

        # When allow_embed_fetch=False and query_embedding=None, falls back to lexical.
        lex_hits = await store.search_memories(
            "espresso",
            group_id="100",
            query_embedding=None,
            allow_embed_fetch=False,
        )
        assert [h.item.id for h in lex_hits] == [id_coffee]
        assert len(api_calls) == 1

    await db.close()


# ---------------------------------------------------------------------------
# 5. web_cache, norm(), single-flight lock, no subject param
# ---------------------------------------------------------------------------


def test_norm_helper() -> None:
    assert norm("  Hello,   World! ") == "helloworld"
    assert norm("ＨＥＬＬＯ　世界。") == "hello世界"
    assert norm("C++") != norm("C#")
    assert norm("") == ""


async def test_web_cache_ttl_cas_cleanup_and_single_flight(tmp_path: Path) -> None:
    db = Database(tmp_path / "cache.db")
    await db.connect()

    now_box = [1_000_000]
    cache = WebCache(db, wall_clock_fn=lambda: float(now_box[0]))
    await cache.init()

    # Verify only web_cache (no kb_* tables) exists.
    tables = {
        str(r["name"])
        for r in await db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert "web_cache" in tables
    assert not any(t.startswith("kb_") for t in tables)

    assert await cache.put("anysearch", "Hello, World!", '{"results": [1]}') is True
    assert await cache.get("anysearch", "hello world") == '{"results": [1]}'

    # Stale or equal fetched_at must NOT overwrite newer row.
    assert (
        await cache.put(
            "anysearch", "hello world", '{"results": [0]}', fetched_at=now_box[0] - 10
        )
        is False
    )
    assert (
        await cache.put(
            "anysearch", "hello world", '{"results": [0]}', fetched_at=now_box[0]
        )
        is False
    )
    assert await cache.get("anysearch", "hello world") == '{"results": [1]}'

    # Strictly newer fetched_at overwrites.
    assert (
        await cache.put(
            "anysearch", "hello world", '{"results": [2]}', fetched_at=now_box[0] + 5
        )
        is True
    )
    assert await cache.get("anysearch", "hello world") == '{"results": [2]}'

    # TTL expiry (7 days).
    assert (
        await cache.get(
            "anysearch",
            "hello world",
            now=now_box[0] + 5 + DEFAULT_WEB_CACHE_TTL_SEC + 1,
        )
        is None
    )

    # Single-flight lock coalesces concurrent misses.
    fetch_calls = 0
    gate = asyncio.Event()

    async def fetcher() -> str:
        nonlocal fetch_calls
        fetch_calls += 1
        await gate.wait()
        return '{"results": ["sf"]}'

    variants = ["  Foo Bar! ", "foo, bar", "ＦＯＯ　ＢＡＲ", "foobar?", "FOOBAR"]
    tasks = [
        asyncio.create_task(cache.get_or_fetch("anysearch", q, fetcher))
        for q in variants
    ]
    await asyncio.sleep(0.01)
    gate.set()
    results = await asyncio.gather(*tasks)
    assert fetch_calls == 1
    assert all(r == '{"results": ["sf"]}' for r in results)
    assert cache._locks == {}

    # Cleanup removes rows older than 30 days.
    removed = await cache.cleanup(
        now=now_box[0] + 5 + DEFAULT_WEB_CACHE_RETENTION_SEC + 10
    )
    assert removed == 2
    await db.close()


async def test_web_search_toolkit_cache_and_no_subject_param(tmp_path: Path) -> None:
    db = Database(tmp_path / "ws.db")
    await db.connect()

    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": {
                    "results": [
                        {
                            "title": "Example",
                            "url": "https://example.com",
                            "snippet": "desc",
                        }
                    ]
                },
            },
        )

    cfg = WebSearchConfig(enabled=True, provider="anysearch", anysearch_keys=["k1"])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        tk = WebSearchToolkit(cfg, http_client=http, db=db)
        await tk.init()

        tools = tk.build_tools()
        assert len(tools) == 1
        for spec in tools:
            assert "subject" in spec.parameters.get("properties", {})
            assert "subject" in spec.parameters.get("required", [])

        # First call via search() populates cache.
        r1 = await tk.search("What is Rust?")
        assert "Example" in r1
        assert http_calls == 1

        # Second call via tool handler with matching count/case hits cache.
        r2 = await tools[0].handler(query="what is rust", max_results=5)
        assert r2 == r1
        assert http_calls == 1

        # Extra filter param bypasses cache.
        await tools[0].handler(query="what is rust", zone="intl")
        assert http_calls == 2

    await db.close()


def test_app_config_embedding_defaults() -> None:
    cfg = AppConfig()
    assert cfg.embedding.dimensions == 512
    assert cfg.embedding.text_type_mode == "auto"


async def test_vector_index_immutable_snapshot_and_concurrent_offload() -> None:
    idx = VectorIndex(offload_threshold=1)
    assert idx.matrix.flags.writeable is False

    idx.rebuild([(i, [float(i), 1.0]) for i in range(1, 20)], model_tag="m:2")
    assert idx.matrix.flags.writeable is False
    snap_before = idx.matrix

    idx.upsert(1, [0.0, 1.0], model_tag="m:2")
    assert idx.matrix is not snap_before
    assert idx.matrix.flags.writeable is False

    idx.remove(2)
    assert idx.matrix.flags.writeable is False
    assert idx.matrix.base is None  # copy released old buffer

    async def _search_loop() -> None:
        for _ in range(40):
            res = await idx.search([1.0, 0.0], top_k=5)
            assert all(isinstance(r[0], int) for r in res)

    async def _mutate_loop() -> None:
        for step in range(40):
            idx.upsert(100 + step, [1.0, float(step)], model_tag="m:2")
            idx.remove(100 + step)
            await asyncio.sleep(0)

    await asyncio.gather(_search_loop(), _mutate_loop())


def test_vector_index_allowed_ids_dedup_prevents_bypass() -> None:
    idx = VectorIndex()
    idx.rebuild([(1, [1.0, 0.0]), (2, [0.99, 0.01])], model_tag="m:2")

    # Duplicate allowed_ids=[1, 1] has len == n_rows but must NOT expose id 2.
    hits = idx.search_sync([1.0, 0.0], top_k=5, allowed_ids=[1, 1])
    assert [h[0] for h in hits] == [1]

    # Larger index: duplicates must not produce duplicate hits.
    idx.rebuild([(1, [1.0, 0.0]), (2, [0.9, 0.1]), (3, [0.0, 1.0])], model_tag="m:2")
    hits2 = idx.search_sync([1.0, 0.0], top_k=5, allowed_ids=[1, 1, 1])
    assert [h[0] for h in hits2] == [1]


async def test_memory_lru_cache_scoped_by_model_and_dimensions(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "lru_scope.db")
    await db.connect()

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        dim = int(body.get("dimensions") or 2)
        return httpx.Response(
            200,
            json=_emb_resp([[1.0] + [0.0] * (dim - 1) for _ in body["input"]]),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        cfg_a = EmbeddingConfig(model="text-embedding-v4", api_key="sk", dimensions=2)
        client_a = EmbeddingClient(cfg_a, http_client=http, retry_wait=wait_none())
        store = MemoryStore(db, MemoryConfig(), embedding_client=client_a)
        await store.init()

        r1 = await store.embed_query_texts(["hello"])
        assert calls == 1
        assert r1[0] is not None and r1[0].model_tag == "text-embedding-v4:2:asym"

        # Same config hits LRU.
        await store.embed_query_texts(["hello"])
        assert calls == 1

        # Switching dimensions misses LRU.
        cfg_b = EmbeddingConfig(model="text-embedding-v4", api_key="sk", dimensions=3)
        store._embedding_client = EmbeddingClient(
            cfg_b, http_client=http, retry_wait=wait_none()
        )
        r2 = await store.embed_query_texts(["hello"])
        assert calls == 2
        assert r2[0] is not None and r2[0].model_tag == "text-embedding-v4:3:asym"

        # Switching text_type_mode misses LRU.
        cfg_c = EmbeddingConfig(
            model="text-embedding-v4",
            api_key="sk",
            dimensions=3,
            text_type_mode="never",
        )
        store._embedding_client = EmbeddingClient(
            cfg_c, http_client=http, retry_wait=wait_none()
        )
        r3 = await store.embed_query_texts(["hello"])
        assert calls == 3
        assert r3[0] is not None and r3[0].model_tag == "text-embedding-v4:3"

        # P2-2: Raw Sequence[float] with q_dim != cfg.dimensions matches by length.
        b2, _ = pack_normalized_vector([1.0, 0.0])
        mid = await store.add_memory(
            kind="fact",
            content="two dim fact",
            visibility="group_only",
            source_group_id="100",
            embedding=EmbeddingResult(b2, 2, "legacy:2"),
        )
        hits = await store.search_memories(
            "unrelated",
            group_id="100",
            query_embedding=[1.0, 0.0],
        )
        assert [h.item.id for h in hits] == [mid]
        assert calls == 3

    await db.close()


async def test_web_cache_error_punctuation_exception_and_no_finance_cache(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "ws_edge.db")
    await db.connect()

    cache = WebCache(db)
    await cache.init()

    # Error: (with leading whitespace) is never cached.
    err_calls = 0

    async def err_fetcher() -> str:
        nonlocal err_calls
        err_calls += 1
        return "  Error: upstream timeout"

    assert (
        (await cache.get_or_fetch("anysearch", "q-err", err_fetcher))
        .lstrip()
        .startswith("Error:")
    )
    assert (
        (await cache.get_or_fetch("anysearch", "q-err", err_fetcher))
        .lstrip()
        .startswith("Error:")
    )
    assert err_calls == 2
    assert await cache.get("anysearch", "q-err") is None

    # Punctuation-only query normalizes to "" and bypasses cache.
    punct_calls = 0

    async def punct_fetcher() -> str:
        nonlocal punct_calls
        punct_calls += 1
        return '{"results": []}'

    await cache.get_or_fetch("anysearch", "！！！???", punct_fetcher)
    await cache.get_or_fetch("anysearch", "   ", punct_fetcher)
    assert punct_calls == 2

    # Exception in fetcher releases single-flight lock and leaves _locks empty.
    async def boom_fetcher() -> str:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await cache.get_or_fetch("anysearch", "q-boom", boom_fetcher)
    assert cache._locks == {}

    # Subsequent call after exception succeeds cleanly.
    async def ok_fetcher() -> str:
        return '{"results": ["ok"]}'

    assert (
        await cache.get_or_fetch("anysearch", "q-boom", ok_fetcher)
        == '{"results": ["ok"]}'
    )
    assert cache._locks == {}

    # finance_search_serpapi (real-time quotes) is NOT cached.
    from spectra.web_search import _CACHEABLE_SEARCH_TOOLS

    assert "finance_search_serpapi" not in _CACHEABLE_SEARCH_TOOLS

    await db.close()
