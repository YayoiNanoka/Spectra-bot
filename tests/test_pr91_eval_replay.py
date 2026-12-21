"""Unit and end-to-end tests for PR #91 (offline eval dataset & DES replay engine)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from spectra.config import AppConfig
from spectra.db import Database
from spectra.director import DirectorDecision, DirectorMessageUpdate, DirectorResult
from spectra.eval_replay import (
    BatchExecutionResult,
    DatasetEvent,
    GroupDESState,
    LatencyModel,
    build_nightly_boundaries,
    export_dataset,
    inspect_run,
    list_datasets,
    list_runs,
    resolve_eval_subdir,
    run_group_des_simulation,
    run_replay,
    validate_eval_id,
)
from spectra.eval_replay import main as eval_cli_main
from spectra.gate import EntryGate
from spectra.llm import AgentResult, LLMResponse, TokenUsage
from spectra.messages import MessageStore
from spectra.model_calls import ModelCallStore
from spectra.model_transport import ModelCallEvent
from spectra.model_transport import TokenUsage as TransportTokenUsage
from spectra.napcat import InboundMessage
from spectra.stickers import StickerStore
from spectra.trace import TraceEntry, TracePayloadStore

# ---------------------------------------------------------------------------
# 1. Infrastructure hooks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gate_shadow_backoff_only_exposes_signal_without_hard_blocking(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.gate.unanswered_backoff_threshold = 2
    cfg.gate.unanswered_backoff_minutes = 30
    cfg.gate.proactive_cooldown_sec = 0.0
    cfg.gate.proactive_max_per_hour = 20
    cfg.gate.density_limit_enabled = False

    now = [1000.0]
    db = Database(tmp_path / "gate.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()

        gate = EntryGate(
            cfg,
            msg_store,
            clock_fn=lambda: now[0],
            shadow_backoff_only=True,
        )
        # Trigger 2 consecutive proactive initiations (dry_run=False in formal replay)
        gate.record_group_reply(
            "g1", reply_kind="initiation", target_user_id="u1", dry_run=False
        )
        gate.record_group_reply(
            "g1", reply_kind="initiation", target_user_id="u2", dry_run=False
        )

        # Backoff signal MUST be visible to Director via rate snapshot / rhythm
        snap = gate.get_group_rate_snapshot("g1", dry_run=False)
        assert snap["in_unanswered_backoff"] is True
        assert snap["backoff_remaining_sec"] > 0
        assert gate.would_unanswered_backoff("g1") is True

        # Guardrails MUST NOT hard-block with filtered_unanswered_backoff
        msg = InboundMessage(
            db_id=1,
            message_id="m1",
            self_id="bot",
            group_id="g1",
            user_id="u3",
            sender_name="Alice",
            content="hello everyone",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=1010,
        )
        block = gate.check_director_guardrails(
            "g1",
            (msg,),
            batch_mentioned=False,
            target_user_id="u3",
            affinity=None,
            reply_kind="initiation",
        )
        assert block is None

        # Default shadow_backoff_only=False still hard-blocks as before
        prod_gate = EntryGate(cfg, msg_store, clock_fn=lambda: now[0])
        prod_gate.record_group_reply(
            "g1", reply_kind="initiation", target_user_id="u1", dry_run=False
        )
        prod_gate.record_group_reply(
            "g1", reply_kind="initiation", target_user_id="u2", dry_run=False
        )
        prod_block = prod_gate.check_director_guardrails(
            "g1",
            (msg,),
            batch_mentioned=False,
            target_user_id="u3",
            affinity=None,
            reply_kind="initiation",
        )
        assert prod_block == "filtered_unanswered_backoff"
        await gate.close()
        await prod_gate.close()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_sticker_store_virtual_time_cooldown(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.stickers.enabled = True
    cfg.stickers.storage_dir = tmp_path / "stickers"
    cfg.stickers.cooldown_seconds = 3600
    cfg.stickers.cooldown_min_factor = 0.2
    cfg.stickers.min_similarity = 0.01

    vtime = [1_700_000_000.0]
    db = Database(tmp_path / "stk.db")
    await db.connect()
    try:
        store = StickerStore(db, cfg.stickers, time_fn=lambda: vtime[0])
        await store.init()

        # Minimal valid 1x1 PNG bytes
        png_bytes = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
            b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        rec, status = await store.add_sticker_bytes(
            png_bytes,
            scope="global",
            hint="开心点赞",
            use_vlm=False,
            trusted=True,
        )
        assert status == "added" and rec is not None
        assert rec.created_at == 1_700_000_000

        # Record used at virtual t0
        await store.record_used([rec.id])
        used_rec = await store.get_sticker(rec.id)
        assert used_rec is not None
        assert used_rec.last_used_at == 1_700_000_000

        # Immediate search at t0 -> strong cooldown penalty (0.2)
        hits_now = await store.search_stickers("开心点赞", group_id="g1", user_id="u1")
        assert len(hits_now) == 1
        assert hits_now[0].cooldown_factor == pytest.approx(0.2, abs=1e-3)

        # Advance virtual time by 1800s (half cooldown) -> 0.6
        vtime[0] += 1800.0
        hits_mid = await store.search_stickers("开心点赞", group_id="g1", user_id="u1")
        assert hits_mid[0].cooldown_factor == pytest.approx(0.6, abs=1e-3)

        # Advance past full cooldown -> 1.0
        vtime[0] += 2000.0
        hits_full = await store.search_stickers("开心点赞", group_id="g1", user_id="u1")
        assert hits_full[0].cooldown_factor == pytest.approx(1.0, abs=1e-3)
        await store.close()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_trace_payload_and_model_call_store_unlimited_retention(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "unlimited.db"
    db = Database(db_path)
    await db.connect()
    try:
        tp_store = TracePayloadStore(db, time_fn=lambda: 1_700_000_123.0)
        await tp_store.init()
        for i in range(6):
            entry = TraceEntry(
                timestamp="2026-01-01T00:00:00Z",
                session_key="group:g1",
                group_id="g1",
                user_id="u1",
                batch_size=1,
                batch_db_ids=[i + 1],
                batch_mentioned=False,
                should_reply=False,
                shadow=False,
                reason="director_ignore",
                effort="default",
                decision_latency_ms=1.0,
                trace_id=f"tid_{i}",
            )
            await tp_store.save_payload(entry, {"idx": i}, max_rows=0)
        row = await db.fetchone("SELECT COUNT(*) AS c FROM trace_payloads")
        assert row is not None and int(row["c"]) == 6
    finally:
        await db.close()

    mc_store = ModelCallStore(db_path, max_rows=0, prune_every=2)
    try:
        for i in range(6):
            mc_store.record(
                ModelCallEvent(
                    trace_id=f"tid_{i}",
                    session_key="group:g1",
                    scene="director",
                    role_label="director",
                    protocol="openai_chat",
                    provider_host="api.example.com",
                    endpoint_path="/v1/chat/completions",
                    model="test-model",
                    status="ok",
                    http_status=200,
                    started_at=1_700_000_000.0 + i,
                    latency_ms=12.0,
                    usage=TransportTokenUsage(input_tokens=10, output_tokens=5),
                    request_payload={"messages": []},
                    response_payload={"choices": []},
                    reasoning_content="",
                    output_text="ok",
                    error_code="",
                    error_body="",
                )
            )
        assert mc_store.flush(timeout=5.0)
    finally:
        mc_store.close()

    conn = sqlite3.connect(str(db_path))
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0]
        assert int(cnt) == 6
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2. Safe ID & path traversal validation
# ---------------------------------------------------------------------------


def test_validate_eval_id_and_resolve_eval_subdir(tmp_path: Path) -> None:
    assert validate_eval_id("week_2026-04-01_v1") == "week_2026-04-01_v1"
    for bad in ("", " ", "../evil", "a/b", "a\\b", "id with space", "x" * 65, "."):
        with pytest.raises(ValueError):
            validate_eval_id(bad)

    ds_path = resolve_eval_subdir(tmp_path, "datasets", "ds_01")
    assert ds_path == (tmp_path.resolve() / "datasets" / "ds_01")
    run_path = resolve_eval_subdir(tmp_path, "runs", "run-01")
    assert run_path == (tmp_path.resolve() / "runs" / "run-01")

    with pytest.raises(ValueError):
        resolve_eval_subdir(tmp_path, "datasets", "../escape")
    with pytest.raises(ValueError):
        resolve_eval_subdir(tmp_path, "invalid", "ok")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Dataset exporter (zero future leak, anchors, members, manifest)
# ---------------------------------------------------------------------------


def _seed_source_db(src_path: Path, *, start_ts: int, end_ts: int) -> None:
    conn = sqlite3.connect(str(src_path))
    conn.executescript(
        """
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            group_id TEXT,
            user_id TEXT NOT NULL,
            sender_name TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            platform_message_id TEXT,
            reply_to_message_id TEXT,
            media_json TEXT NOT NULL DEFAULT '[]',
            is_dry_run INTEGER NOT NULL DEFAULT 0,
            recalled INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE user_profiles (
            user_id TEXT PRIMARY KEY,
            aliases TEXT NOT NULL DEFAULT '[]',
            interaction_style TEXT NOT NULL DEFAULT '',
            topic_preferences TEXT NOT NULL DEFAULT '',
            relationship TEXT NOT NULL DEFAULT '',
            recent_focus TEXT NOT NULL DEFAULT '',
            private_notes TEXT NOT NULL DEFAULT '',
            updated_at INTEGER NOT NULL,
            brief_profile TEXT NOT NULL DEFAULT '',
            brief_last_msg_id INTEGER NOT NULL DEFAULT 0,
            detailed_profile TEXT NOT NULL DEFAULT '',
            detailed_last_msg_id INTEGER NOT NULL DEFAULT 0,
            affinity_score INTEGER NOT NULL DEFAULT 20,
            affinity_locked INTEGER NOT NULL DEFAULT 0,
            affinity_updated_at REAL,
            is_bot INTEGER NOT NULL DEFAULT 0,
            bot_evidence_count INTEGER NOT NULL DEFAULT 0,
            is_bot_reason TEXT NOT NULL DEFAULT '',
            is_bot_locked INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE memory_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL,
            content TEXT NOT NULL,
            owner_user_id TEXT,
            source_group_id TEXT,
            visibility TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        """
    )
    # Pre-window anchor message
    conn.execute(
        "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
        "created_at, platform_message_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("g1", "u1", "Alice", "user", "old anchor msg", start_ts - 600, "p_anchor_1"),
    )
    # Pre-window assistant message (so bot_user_ids is auto-detected)
    conn.execute(
        "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
        "created_at, platform_message_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("g1", "9999", "Bot", "assistant", "hi there", start_ts - 300, "p_bot_1"),
    )
    # Window messages (one quoting anchor, one @bot, one recalled, one future)
    conn.execute(
        "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
        "created_at, platform_message_id, reply_to_message_id) VALUES "
        "(?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "g1",
            "u2",
            "Bob",
            "user",
            "replying to anchor",
            start_ts + 10,
            "p_w1",
            "p_anchor_1",
        ),
    )
    conn.execute(
        "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
        "created_at, platform_message_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "g1",
            "u_robot",
            "OfficialBot",
            "user",
            "@Bot(9999) ping",
            start_ts + 20,
            "p_w2",
        ),
    )
    conn.execute(
        "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
        "created_at, platform_message_id, recalled) VALUES (?, ?, ?, ?, ?, ?, ?, 1)",
        ("g1", "u1", "Alice", "user", "should be excluded", start_ts + 30, "p_w3"),
    )
    conn.execute(
        "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
        "created_at, platform_message_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("g1", "u1", "Alice", "user", "after window", end_ts + 100, "p_future"),
    )
    # Profiles: official robot + heuristic bot + future profile
    conn.execute(
        "INSERT INTO user_profiles (user_id, updated_at, is_bot, is_bot_reason) "
        "VALUES (?, ?, 1, 'napcat_is_robot=true')",
        ("u_robot", start_ts - 100),
    )
    conn.execute(
        "INSERT INTO user_profiles (user_id, updated_at, is_bot, is_bot_reason) "
        "VALUES (?, ?, 1, 'heuristic_llm_detected')",
        ("u2", start_ts - 100),
    )
    conn.execute(
        "INSERT INTO user_profiles (user_id, updated_at, brief_profile) "
        "VALUES (?, ?, 'future secret')",
        ("u_future", start_ts + 50),
    )
    # Memories: one pre-window, one future
    conn.execute(
        "INSERT INTO memory_items (kind, content, source_group_id, visibility, "
        "created_at, updated_at) "
        "VALUES ('fact', 'past fact', 'g1', 'group_only', ?, ?)",
        (start_ts - 100, start_ts - 100),
    )
    conn.execute(
        "INSERT INTO memory_items (kind, content, source_group_id, visibility, "
        "created_at, updated_at) "
        "VALUES ('fact', 'future fact', 'g1', 'group_only', ?, ?)",
        (start_ts + 50, start_ts + 50),
    )
    conn.commit()
    conn.close()


def test_export_dataset_strict_window_and_zero_future_leak(tmp_path: Path) -> None:
    src_db = tmp_path / "prod.db"
    eval_dir = tmp_path / "eval"
    start_ts = 1_700_100_000
    end_ts = start_ts + 3600
    _seed_source_db(src_db, start_ts=start_ts, end_ts=end_ts)

    manifest = export_dataset(
        source_db=src_db,
        dataset_id="ds_test_1",
        eval_dir=eval_dir,
        start_ts=start_ts,
        end_ts=end_ts,
    )
    assert manifest["dataset_id"] == "ds_test_1"
    assert manifest["total_events"] == 2
    assert manifest["reply_events"] == 1
    assert manifest["quoted_anchors"] == 1
    assert len(manifest["sha256"]) == 64

    ds_db = eval_dir / "datasets" / "ds_test_1" / "dataset.db"
    conn = sqlite3.connect(str(ds_db))
    conn.row_factory = sqlite3.Row
    try:
        evs = conn.execute(
            "SELECT * FROM dataset_events ORDER BY created_at ASC, orig_msg_id ASC"
        ).fetchall()
        assert [e["content"] for e in evs] == ["replying to anchor", "@Bot(9999) ping"]
        assert evs[1]["is_mentioned_bot"] == 1

        anchors = conn.execute("SELECT * FROM dataset_quoted_anchors").fetchall()
        assert len(anchors) == 1
        assert anchors[0]["platform_message_id"] == "p_anchor_1"

        members = {
            r["user_id"]: int(r["is_robot"])
            for r in conn.execute(
                "SELECT user_id, is_robot FROM dataset_members"
            ).fetchall()
        }
        # Official robot preserved; heuristic bot reset to 0 for real replay detection
        assert members["u_robot"] == 1
        assert members["u2"] == 0

        # Baseline tables strictly < start_ts
        mems = conn.execute("SELECT content FROM baseline_memory_items").fetchall()
        assert [m["content"] for m in mems] == ["past fact"]
        profs = conn.execute("SELECT user_id FROM baseline_user_profiles").fetchall()
        assert "u_future" not in {p["user_id"] for p in profs}
    finally:
        conn.close()

    # Discovery helper
    listed = list_datasets(eval_dir)
    assert len(listed) == 1 and listed[0]["dataset_id"] == "ds_test_1"


# ---------------------------------------------------------------------------
# 4. Deterministic DES batch scheduler (3-layer batching & director_wait)
# ---------------------------------------------------------------------------


def _mk_event(oid: int, ts: int, content: str) -> DatasetEvent:
    return DatasetEvent(
        orig_msg_id=oid,
        group_id="g1",
        user_id="u1",
        sender_name="Alice",
        content=content,
        created_at=ts,
        platform_message_id=f"p{oid}",
        reply_to_message_id=None,
        media_json="[]",
        is_mentioned_bot=False,
        starts_with_at_other=False,
        is_pure_sticker=False,
    )


@pytest.mark.asyncio
async def test_des_scheduler_debounce_max_wait_and_busy_coalescing() -> None:
    # Events:
    # t=100, 102, 104, 106 -> debounce=3s, max_wait=5s => batch 1 dispatches at t=105
    # (100,102,104; t=106 arrives while worker is busy during [105, 111.5])
    # t=109 also arrives while busy => coalesced with t=106, dispatches at t=111.5
    events = [
        _mk_event(1, 100, "m1"),
        _mk_event(2, 102, "m2"),
        _mk_event(3, 104, "m3"),
        _mk_event(4, 106, "m4"),
        _mk_event(5, 109, "m5"),
    ]
    state = GroupDESState(group_id="g1", events=events)
    dispatched: list[tuple[float, list[str], str | None]] = []

    async def ingest(ev: DatasetEvent) -> InboundMessage:
        return InboundMessage(
            db_id=ev.orig_msg_id,
            message_id=ev.platform_message_id or str(ev.orig_msg_id),
            self_id="bot",
            group_id=ev.group_id,
            user_id=ev.user_id,
            sender_name=ev.sender_name,
            content=ev.content,
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=ev.created_at,
        )

    async def execute(
        gid: str,
        batch: tuple[InboundMessage, ...],
        wctx: str | None,
        exec_ts: float,
    ) -> BatchExecutionResult:
        del gid
        dispatched.append((exec_ts, [m.content for m in batch], wctx))
        # First batch: director + speaker (2.5 + 4.0 = 6.5s => worker_free_at = 111.5)
        return BatchExecutionResult(
            should_hold=False,
            ran_director=True,
            ran_speaker=(len(dispatched) == 1),
        )

    count = await run_group_des_simulation(
        state,
        debounce_sec=3.0,
        max_wait_sec=5.0,
        latency_model=LatencyModel(vision_sec=0.0, director_sec=2.5, speaker_sec=4.0),
        ingest_fn=ingest,
        execute_batch_fn=execute,
    )
    assert count == 2
    assert dispatched[0] == (105.0, ["m1", "m2", "m3"], None)
    # m4 arrived at 106 (max_deadline=111), m5 at 109 (deadline=min(111,112)=111)
    # worker_free_at=111.5 >= 111 -> dispatches immediately at 111.5!
    assert dispatched[1] == (111.5, ["m4", "m5"], None)


@pytest.mark.asyncio
async def test_des_scheduler_director_wait_resumed_vs_timeout_at_most_once() -> None:
    # Case A: director returns wait, next message arrives within 15s -> resumed,
    # even if director returns should_hold=True again it MUST NOT re-hold.
    events_a = [_mk_event(1, 200, "first"), _mk_event(2, 210, "second")]
    state_a = GroupDESState(group_id="g1", events=events_a)
    calls_a: list[tuple[float, list[str], str | None]] = []

    async def ingest(ev: DatasetEvent) -> InboundMessage:
        return InboundMessage(
            db_id=ev.orig_msg_id,
            message_id=str(ev.orig_msg_id),
            self_id="bot",
            group_id="g1",
            user_id="u1",
            sender_name="Alice",
            content=ev.content,
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=ev.created_at,
        )

    async def exec_a(
        gid: str,
        batch: tuple[InboundMessage, ...],
        wctx: str | None,
        exec_ts: float,
    ) -> BatchExecutionResult:
        del gid
        calls_a.append((exec_ts, [m.content for m in batch], wctx))
        # Always ask to hold; scheduler must only hold once (when wctx is None).
        return BatchExecutionResult(should_hold=True, ran_director=True)

    await run_group_des_simulation(
        state_a,
        debounce_sec=2.0,
        max_wait_sec=5.0,
        wait_timeout_sec=15.0,
        latency_model=LatencyModel(director_sec=2.0, speaker_sec=0.0),
        ingest_fn=ingest,
        execute_batch_fn=exec_a,
    )
    assert len(calls_a) == 2
    assert calls_a[0] == (202.0, ["first"], None)
    assert calls_a[1] == (212.0, ["first", "second"], "resumed")

    # Case B: director returns wait, no message in 15s -> timeout at worker_free_at+15
    events_b = [_mk_event(1, 300, "solo")]
    state_b = GroupDESState(group_id="g1", events=events_b)
    calls_b: list[tuple[float, list[str], str | None]] = []

    async def exec_b(
        gid: str,
        batch: tuple[InboundMessage, ...],
        wctx: str | None,
        exec_ts: float,
    ) -> BatchExecutionResult:
        del gid
        calls_b.append((exec_ts, [m.content for m in batch], wctx))
        return BatchExecutionResult(should_hold=True, ran_director=True)

    await run_group_des_simulation(
        state_b,
        debounce_sec=2.0,
        max_wait_sec=5.0,
        wait_timeout_sec=15.0,
        latency_model=LatencyModel(director_sec=2.5, speaker_sec=0.0),
        ingest_fn=ingest,
        execute_batch_fn=exec_b,
    )
    assert len(calls_b) == 2
    assert calls_b[0] == (302.0, ["solo"], None)
    # worker_free_at = 302.0 + 2.5 = 304.5; timeout fires at 304.5 + 15.0 = 319.5
    assert calls_b[1] == (319.5, ["solo"], "timeout")


# ---------------------------------------------------------------------------
# 5. End-to-end offline replay across virtual midnight (03:45 / 04:00)
# ---------------------------------------------------------------------------


class _FakeDirectorClient:
    """Deterministic Director double that verifies zero future peeking."""

    def __init__(self, *, future_marker: str) -> None:
        self.future_marker = future_marker
        self.calls: list[dict[str, Any]] = []

    async def evaluate(self, **kwargs: Any) -> DirectorResult:
        history = kwargs.get("history_messages") or []
        # Before the Day 2 batch arrives, future messages MUST NEVER be visible!
        if len(self.calls) < 2:
            for item in history:
                assert self.future_marker not in str(item.get("content", ""))
        self.calls.append(dict(kwargs))

        # Reply to the latest message in history
        latest = history[-1] if history else {}
        target_id = latest.get("id")
        return DirectorResult(
            message_updates=(
                [
                    DirectorMessageUpdate(
                        msg_id=int(target_id),
                        topic_op="create",
                        title="晚间闲聊",
                        summary="大家在聊日常",
                        addressee="to_self",
                    )
                ]
                if target_id is not None
                else []
            ),
            decision=DirectorDecision(
                action="reply",
                target_msg_id=int(target_id) if target_id is not None else None,
                should_quote=False,
                effort="default",
                reason="test_reply",
                addressee="to_self",
            ),
            model="fake-director",
            input_tokens=100,
            cached_tokens=40,
            output_tokens=20,
        )

    async def close(self) -> None:
        return None


class _FakeLLMClient:
    """Deterministic LLM double handling Speaker, consolidation, profile, and diary."""

    def __init__(self) -> None:
        self.calls = 0

    async def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> AgentResult:
        del kwargs
        self.calls += 1
        return AgentResult(
            content="收到啦！",
            steps=1,
            usage=TokenUsage(input_other=80, input_cached=20, output=10),
            messages=[*messages, {"role": "assistant", "content": "收到啦！"}],
            model="fake-llm",
        )

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        del kwargs
        self.calls += 1
        joined = "\n".join(str(m.get("content") or "") for m in messages)
        # Return valid JSON when called by consolidation / profile / diary pipelines
        if "JSON" in joined or "json" in joined:
            if "diary" in joined.lower() or "日记" in joined:
                payload = {
                    "title": "充实的一天",
                    "mood": "开心",
                    "tier": "normal",
                    "public_diary": "今天大家聊得很开心。",
                    "private_diary": "记录下今天的群聊点滴。",
                    "owner_brief": "今日群聊平稳。",
                    "worth_score": 0.8,
                    "summary": "群友晚间聊天。",
                    "highlights": ["一起聊天"],
                    "unspoken_thought": "挺热闹的",
                    "owner_watch_item": "",
                }
                return LLMResponse(
                    content=json.dumps(payload, ensure_ascii=False),
                    model="fake-llm",
                    usage=TokenUsage(input_other=50, input_cached=10, output=30),
                )
            return LLMResponse(
                content=json.dumps(
                    {
                        "memories": [],
                        "jargon": [],
                        "profile_observations": [],
                        "external_bot_candidates": [],
                    },
                    ensure_ascii=False,
                ),
                model="fake-llm",
                usage=TokenUsage(input_other=50, input_cached=10, output=20),
            )
        return LLMResponse(
            content="收到啦！",
            model="fake-llm",
            usage=TokenUsage(input_other=80, input_cached=20, output=10),
        )

    async def close(self) -> None:
        return None


class _FakeJevClient:
    async def evaluate(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return None

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_end_to_end_offline_replay_across_virtual_midnight(
    tmp_path: Path,
) -> None:
    tz = ZoneInfo("Asia/Shanghai")
    # Day 1 23:00 -> Day 2 05:00 (crosses 03:45 nightly reset and 04:00 synthesis/diary)
    t_day1_2300 = int(datetime(2026, 4, 1, 23, 0, 0, tzinfo=tz).timestamp())
    t_day1_2320 = t_day1_2300 + 1200  # >15m recent_share, <60m unanswered_backoff
    t_day2_0500 = int(datetime(2026, 4, 2, 5, 0, 0, tzinfo=tz).timestamp())

    # Verify nightly boundaries helper detects both 03:45 and 04:00
    boundaries = build_nightly_boundaries(
        start_ts=t_day1_2300,
        end_ts=t_day2_0500,
        tz_name="Asia/Shanghai",
        reset_hhmm="03:45",
        diary_hour=4,
        diary_minute=0,
    )
    assert [b.kind for b in boundaries] == [
        "nightly_reset",
        "nightly_synthesis_and_diary",
    ]

    # Build source DB and export dataset
    src_db = tmp_path / "source.db"
    conn = sqlite3.connect(str(src_db))
    conn.executescript(
        """
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            group_id TEXT,
            user_id TEXT NOT NULL,
            sender_name TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            platform_message_id TEXT,
            reply_to_message_id TEXT,
            media_json TEXT NOT NULL DEFAULT '[]',
            is_dry_run INTEGER NOT NULL DEFAULT 0,
            recalled INTEGER NOT NULL DEFAULT 0
        );
        """
    )
    conn.execute(
        "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
        "created_at, platform_message_id) VALUES (?, ?, ?, 'user', ?, ?, ?)",
        ("g1", "u1", "Alice", "晚上好呀大家", t_day1_2300, "pm_1"),
    )
    conn.execute(
        "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
        "created_at, platform_message_id) VALUES (?, ?, ?, 'user', ?, ?, ?)",
        ("g1", "u2", "Bob", "明天早上见", t_day1_2320, "pm_2"),
    )
    conn.execute(
        "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
        "created_at, platform_message_id) VALUES (?, ?, ?, 'user', ?, ?, ?)",
        ("g1", "u1", "Alice", "FUTURE_LEAK_TOKEN 早安", t_day2_0500, "pm_3"),
    )
    conn.commit()
    conn.close()

    eval_dir = tmp_path / "eval"
    export_dataset(
        source_db=src_db,
        dataset_id="ds_e2e",
        eval_dir=eval_dir,
        start_ts=t_day1_2300,
        end_ts=t_day2_0500,
    )

    cfg = AppConfig()
    cfg.sleep.enabled = False
    cfg.session.timezone = "Asia/Shanghai"
    cfg.sleep.nightly_context_reset_enabled = True
    cfg.sleep.nightly_context_reset_time = "03:45"
    cfg.gate.group_debounce_sec = 2.0
    cfg.gate.max_batch_wait_sec = 5.0
    cfg.gate.proactive_cooldown_sec = 0.0
    cfg.gate.proactive_max_per_hour = 20
    cfg.gate.unanswered_backoff_threshold = 1
    cfg.gate.unanswered_backoff_minutes = 60
    cfg.gate.density_limit_enabled = False
    cfg.memory.enabled = True
    cfg.memory.consolidation_enabled = True
    cfg.memory.profile_synthesis_enabled = True
    cfg.diary.enabled = True
    cfg.diary.settle_hour = 4
    cfg.diary.settle_minute = 0
    cfg.proactive.enabled = False
    cfg.vision.enabled = False
    cfg.web_search.enabled = False
    cfg.stickers.enabled = False

    fake_director = _FakeDirectorClient(future_marker="FUTURE_LEAK_TOKEN")
    fake_llm = _FakeLLMClient()
    fake_jev = _FakeJevClient()

    meta = await run_replay(
        dataset_id="ds_e2e",
        run_id="run_e2e_01",
        config=cfg,
        eval_dir=eval_dir,
        mode="cold",
        include_nightly=True,
        group_parallelism=1,
        director_client=fake_director,
        llm_client=fake_llm,
        jev_client=fake_jev,
    )

    assert meta["status"] == "completed"
    assert meta["processed_events"] == 3
    assert meta["total_events"] == 3
    assert meta["total_batches"] == 3

    kpis = meta["kpis"]
    assert kpis["total_user_messages"] == 3
    assert kpis["total_batches"] == 3
    # Shadow unanswered backoff (threshold=1) exposed signal without hard-locking!
    assert fake_director.calls[1]["group_rhythm"]["in_unanswered_backoff"] is True
    assert kpis["total_replies"] == 3
    assert kpis["reply_rate_pct"] == 100.0
    assert kpis["reply_len_median"] == 4.0
    assert kpis["reply_le_10_pct"] == 100.0
    assert kpis["error_count"] == 0
    assert kpis["db_locked_count"] == 0

    # Verify nightly_cleanup_log was executed at virtual 03:45
    replay_db = eval_dir / "runs" / "run_e2e_01" / "replay.db"
    rconn = sqlite3.connect(str(replay_db))
    try:
        cleanup_rows = rconn.execute(
            "SELECT cleanup_date FROM nightly_cleanup_log"
        ).fetchall()
        assert "2026-04-02" in {r[0] for r in cleanup_rows}
    finally:
        rconn.close()

    # Verify list-runs and inspect-run helpers & CLI
    runs = list_runs(eval_dir)
    assert len(runs) == 1 and runs[0]["run_id"] == "run_e2e_01"
    inspected = inspect_run("run_e2e_01", eval_dir=eval_dir)
    assert inspected["kpis"]["total_replies"] == 3

    assert eval_cli_main(["list-datasets", "--eval-dir", str(eval_dir)]) == 0
    assert eval_cli_main(["list-runs", "--eval-dir", str(eval_dir)]) == 0
    assert (
        eval_cli_main(
            ["inspect-run", "--run-id", "run_e2e_01", "--eval-dir", str(eval_dir)]
        )
        == 0
    )
