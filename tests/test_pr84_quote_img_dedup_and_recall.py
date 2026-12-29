"""Tests for PR #84: quote lookup (L1/L2), duplicate-image tags, and group_recall."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import pytest

from spectra.bot import SpectraBot, _DirectorGroupState
from spectra.config import AppConfig
from spectra.consolidation import MemoryConsolidator
from spectra.db import Database
from spectra.diary import DiaryManager
from spectra.director import DirectorDecision, DirectorResult
from spectra.gate import GateDecision
from spectra.llm import AgentResult, TokenUsage
from spectra.memory import MemoryStore
from spectra.messages import MessageRecord, MessageStore
from spectra.napcat import (
    VISION_PENDING_IMAGE_TAG,
    GroupRecallEvent,
    InboundMessage,
    NapCatAdapter,
)
from spectra.personas import PersonaStore
from spectra.sessions import (
    ClosedEpisode,
    SessionStore,
    format_content_with_duplicate_image_tags,
)
from spectra.topics import TopicStore
from spectra.trace import TraceLogger, TracePayloadStore
from spectra.vision import ImageCaptioner, ImageCaptionResult


def _make_config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "pr84.db"
    cfg.access.group_mode = "whitelist"
    cfg.access.group_whitelist = ["10001", "10002"]
    cfg.napcat.bot_name = "Spectra"
    cfg.trace.enabled = True
    cfg.trace.path = tmp_path / "trace.jsonl"
    cfg.trace.capture_payloads = True
    cfg.director.natural_batch_debounce_sec = 0.0
    cfg.vision.enabled = True
    cfg.vision.api_key = "test-key"
    return cfg


# ---------------------------------------------------------------------------
# 1. Quote Image Lookup (L1 local DB + L2 get_msg & image_cache, zero VLM)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_quote_l1_local_lookup_restores_image_strips_nesting_and_hides_recalled(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        adapter = NapCatAdapter(cfg, msg_store)

        get_msg_calls: list[dict[str, Any]] = []

        async def _fake_call_action(action: str, **params: Any) -> Any:
            if action == "get_msg":
                get_msg_calls.append(params)
                return {
                    "sender": {"user_id": "2001", "nickname": "Alice"},
                    "message": [
                        {"type": "text", "data": {"text": "fallback_from_get_msg"}}
                    ],
                }
            return {}

        adapter._call_action = _fake_call_action  # type: ignore[method-assign]

        # 1a. Normal captioned image message with nested [回复 ...] prefix
        await msg_store.append_message(
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            role="user",
            content="[回复 Bob: [图片: 旧图]] [图片: 一只橘猫趴在键盘上打盹]",
            created_at=1000,
            platform_message_id="pm_img_1",
        )
        # 1b. Bot's own message (verifies is_reply_to_bot via role == 'assistant')
        await msg_store.append_message(
            group_id="10001",
            user_id="9999",
            sender_name="Spectra",
            role="assistant",
            content="这是我刚发的长消息" + "测试" * 120,
            created_at=1001,
            platform_message_id="pm_bot_1",
        )
        # 1c. Recalled message (must NEVER leak original content)
        await msg_store.append_message(
            group_id="10001",
            user_id="2002",
            sender_name="Bob",
            role="user",
            content="绝密隐私内容不应该被看到",
            created_at=1002,
            platform_message_id="pm_secret_1",
        )
        await msg_store.mark_message_recalled("pm_secret_1", group_id="10001")
        # 1d. Message still waiting for deferred vision (must NOT leak VISION_PENDING_*)
        await msg_store.append_message(
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            role="user",
            content=f"快看 {VISION_PENDING_IMAGE_TAG}",
            created_at=1003,
            platform_message_id="pm_pending_1",
        )

        # L1 hit: restores image caption, strips nested reply prefix, 0 get_msg calls
        reply_text, is_bot = await adapter._resolve_reply_segment(
            {"id": "pm_img_1"}, "9999", {}, group_id="10001", user_id="2003"
        )
        assert reply_text == "[回复 Alice: [图片: 一只橘猫趴在键盘上打盹]]"
        assert is_bot is False
        assert len(get_msg_calls) == 0

        # L1 hit on bot message: truncates <= 180 + "..." and marks is_reply_to_bot=True
        bot_reply, is_bot2 = await adapter._resolve_reply_segment(
            {"id": "pm_bot_1"}, "9999", {}, group_id="10001", user_id="2003"
        )
        assert is_bot2 is True
        assert bot_reply.startswith("[回复 Spectra: 这是我刚发的长消息")
        assert bot_reply.endswith("...]")
        assert len(bot_reply) <= 210
        assert len(get_msg_calls) == 0

        # L1 hit on recalled message: returns [已撤回], never leaks original text
        recalled_reply, _ = await adapter._resolve_reply_segment(
            {"id": "pm_secret_1"}, "9999", {}, group_id="10001", user_id="2003"
        )
        assert recalled_reply == "[回复 Bob: [已撤回]]"
        assert "绝密隐私" not in recalled_reply
        assert len(get_msg_calls) == 0

        # L1 hit with VISION_PENDING_*: must fall back to L2 get_msg, never leak tag
        pending_reply, _ = await adapter._resolve_reply_segment(
            {"id": "pm_pending_1"}, "9999", {}, group_id="10001", user_id="2003"
        )
        assert VISION_PENDING_IMAGE_TAG not in pending_reply
        assert "fallback_from_get_msg" in pending_reply
        assert len(get_msg_calls) == 1


@pytest.mark.asyncio
async def test_quote_l2_get_msg_hits_image_cache_by_sha256_without_vlm_call(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        captioner = ImageCaptioner(db, cfg.vision)
        await captioner.init()

        img_bytes = b"\x89PNG\r\n\x1a\nfake-image-payload-for-pr84"
        digest = hashlib.sha256(img_bytes).hexdigest()
        await captioner._store_cached_typed_result(
            digest,
            ImageCaptionResult(category="other", summary="两只柴犬在草地上奔跑"),
            captioner._typed_prompt_hash(),
        )

        vlm_calls = 0

        async def _fail_if_vlm_called(*args: Any, **kwargs: Any) -> Any:
            nonlocal vlm_calls
            vlm_calls += 1
            raise AssertionError("L2 quote cache lookup must NEVER invoke remote VLM")

        captioner._analyze_loaded_bytes = _fail_if_vlm_called  # type: ignore[method-assign]
        captioner._caption_loaded_bytes = _fail_if_vlm_called  # type: ignore[method-assign]

        async def _fake_load_bytes(source: str) -> bytes:
            if source == "https://img.example/new-rkey.png":
                return img_bytes
            raise TimeoutError("simulated timeout")

        captioner._load_source_bytes = _fake_load_bytes  # type: ignore[method-assign]

        adapter = NapCatAdapter(cfg, msg_store, captioner=captioner)

        async def _fake_call_action(action: str, **params: Any) -> Any:
            if action == "get_msg" and params.get("message_id") == 777001:
                return {
                    "sender": {"user_id": "2001", "nickname": "Alice"},
                    "message": [
                        {
                            "type": "image",
                            "data": {"url": "https://img.example/new-rkey.png"},
                        }
                    ],
                }
            if action == "get_msg" and params.get("message_id") == 777002:
                return {
                    "sender": {"user_id": "2001", "nickname": "Alice"},
                    "message": [
                        {
                            "type": "image",
                            "data": {"url": "https://img.example/timeout.png"},
                        }
                    ],
                }
            return {}

        adapter._call_action = _fake_call_action  # type: ignore[method-assign]

        # Local DB miss -> L2 get_msg -> download bytes -> SHA-256 image_cache hit
        res_hit, _ = await adapter._resolve_reply_segment(
            {"id": "777001"}, "9999", {}, group_id="10001", user_id="2002"
        )
        assert res_hit == "[回复 Alice: [图片: 两只柴犬在草地上奔跑]]"
        assert vlm_calls == 0

        # Download timeout -> silently degrades to [图片] without error or VLM call
        res_miss, _ = await adapter._resolve_reply_segment(
            {"id": "777002"}, "9999", {}, group_id="10001", user_id="2002"
        )
        assert res_miss == "[回复 Alice: [图片]]"
        assert vlm_calls == 0

        await captioner.close()


# ---------------------------------------------------------------------------
# 2. Deterministic Duplicate-Image Tagging (Plan A)
# ---------------------------------------------------------------------------


def test_duplicate_image_tag_formatter_rules_and_safety() -> None:
    seen: dict[str, str] = {}
    sha_a = "a" * 64
    sha_b = "b" * 64

    # 1st occurrence: unchanged
    c1 = format_content_with_duplicate_image_tags(
        "[图片: 一张非常详细的夜景航拍照片可以看到整座城市的灯光与河流]",
        [{"kind": "image", "sha256": sha_a}],
        sender_name="Alice",
        seen_image_hashes=seen,
    )
    assert c1 == "[图片: 一张非常详细的夜景航拍照片可以看到整座城市的灯光与河流]"

    # 2nd occurrence from Bob: annotated with first sender + <=24 char summary
    c2 = format_content_with_duplicate_image_tags(
        "哈哈 [图片: 一张非常详细的夜景航拍照片可以看到整座城市的灯光与河流]",
        [{"kind": "image", "sha256": sha_a}],
        sender_name="Bob",
        seen_image_hashes=seen,
    )
    assert c2.startswith("哈哈 [图片(与前面Alice发的是同一张): ")
    assert c2.endswith("…]")

    # 3rd occurrence from Alice (same sender): says 与前面同一张, short desc kept intact
    c3 = format_content_with_duplicate_image_tags(
        "[图片: 夜景航拍]",
        [{"kind": "image", "sha256": sha_a}],
        sender_name="Alice",
        seen_image_hashes=seen,
    )
    assert c3 == "[图片(与前面同一张): 夜景航拍]"

    # Quoted [回复 Alice: [图片: ...]] must NOT be confused with message's own media
    c4 = format_content_with_duplicate_image_tags(
        "[回复 Alice: [图片: 夜景航拍]] [梗图: 新的搞笑梗图]",
        [{"kind": "meme", "sha256": sha_b}],
        sender_name="Carol",
        seen_image_hashes=seen,
    )
    assert c4 == "[回复 Alice: [图片: 夜景航拍]] [梗图: 新的搞笑梗图]"

    # Missing sha256 or mismatched counts: safely passed through untouched
    raw_mismatch = "[图片: 图一] [图片: 图二]"
    assert (
        format_content_with_duplicate_image_tags(
            raw_mismatch,
            [{"kind": "image", "sha256": sha_a}],
            sender_name="Dave",
            seen_image_hashes=seen,
        )
        == raw_mismatch
    )
    raw_no_sha = "[图片: 无哈希图]"
    assert (
        format_content_with_duplicate_image_tags(
            raw_no_sha,
            [{"kind": "image"}],
            sender_name="Dave",
            seen_image_hashes=seen,
        )
        == raw_no_sha
    )


@pytest.mark.asyncio
async def test_duplicate_image_tagging_in_sessions_preserves_db_content(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()

        sha = "c" * 64
        m1 = await msg_store.append_message(
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            role="user",
            content="[图片: 一只戴墨镜的酷猫]",
            created_at=2000,
            media=[{"kind": "image", "sha256": sha, "caption": "一只戴墨镜的酷猫"}],
        )
        m2 = await msg_store.append_message(
            group_id="10001",
            user_id="2002",
            sender_name="Bob",
            role="user",
            content="[图片: 一只戴墨镜的酷猫]",
            created_at=2005,
            media=[{"kind": "image", "sha256": sha, "caption": "一只戴墨镜的酷猫"}],
        )

        # Speaker context via build_context
        ctx = await session_store.build_context(
            session_key="group:10001",
            group_id="10001",
            user_id="2002",
            system_prompt="sys",
            up_to_id=m2,
        )
        user_blob = "\n".join(m["content"] for m in ctx if m["role"] == "user")
        assert "[Alice(2001)" in user_blob
        assert "[图片: 一只戴墨镜的酷猫]" in user_blob
        assert "[图片(与前面Alice发的是同一张): 一只戴墨镜的酷猫]" in user_blob

        # Speaker context via build_director_group_messages
        sess = await session_store.get_or_create("group:10001", now=2005)
        dir_ctx = await session_store.build_director_group_messages(
            session=sess,
            group_id="10001",
            system_prompt="sys",
            up_to_id=m2,
        )
        dir_blob = "\n".join(m["content"] for m in dir_ctx if m["role"] == "user")
        assert "[图片(与前面Alice发的是同一张): 一只戴墨镜的酷猫]" in dir_blob

        # DB original content MUST remain untouched
        rec1 = await msg_store.get_message(m1)
        rec2 = await msg_store.get_message(m2)
        assert rec1 is not None and rec1.content == "[图片: 一只戴墨镜的酷猫]"
        assert rec2 is not None and rec2.content == "[图片: 一只戴墨镜的酷猫]"


# ---------------------------------------------------------------------------
# 3. group_recall Full Pipeline
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_group_recall_db_isolation_monotonic_pointers_and_webui(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        topic_store = TopicStore(db)
        await topic_store.init()
        mem_store = MemoryStore(db, cfg.memory)
        await mem_store.init()

        # Append messages in two groups with the SAME negative platform_message_id
        neg_pid = "-123456789"
        g1_keep = await msg_store.append_message(
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            role="user",
            content="正常消息一",
            created_at=3000,
            platform_message_id="pm_keep",
        )
        g1_recall = await msg_store.append_message(
            group_id="10001",
            user_id="2002",
            sender_name="Bob",
            role="user",
            content="敏感撤回消息内容",
            created_at=3005,
            platform_message_id=neg_pid,
            media=[{"kind": "image", "sha256": "d" * 64, "caption": "敏感图片"}],
        )
        g2_same_pid = await msg_store.append_message(
            group_id="10002",
            user_id="2003",
            sender_name="Carol",
            role="user",
            content="另一个群的同名ID消息",
            created_at=3006,
            platform_message_id=neg_pid,
        )

        # Assign both group 10001 messages to a topic
        topic = await topic_store.promote_topic(
            "group:10001",
            [g1_keep, g1_recall],
            title="测试话题",
            summary="测试",
            current_seq=2,
            now=3005,
        )
        assert topic is not None

        # Mark recalled in group 10001 only
        updated = await msg_store.mark_message_recalled(neg_pid, group_id="10001")
        assert updated is not None
        assert updated.id == g1_recall
        assert updated.recalled is True
        assert updated.content == "[已撤回]"
        assert updated.media == []

        # Deferred vision race: update_message_content must NOT resurrect recalled row
        backfilled = await msg_store.update_message_content(
            g1_recall,
            content="[图片: 延迟识图不该覆盖]",
            media=[{"kind": "image", "sha256": "e" * 64}],
        )
        assert backfilled is False
        rechecked = await msg_store.get_message(g1_recall)
        assert rechecked is not None
        assert rechecked.recalled is True
        assert rechecked.content == "[已撤回]"
        assert rechecked.media == []

        # Group 10002 with same platform_message_id must NOT be affected
        g2_rec = await msg_store.get_message(g2_same_pid)
        assert g2_rec is not None
        assert g2_rec.recalled is False
        assert g2_rec.content == "另一个群的同名ID消息"

        # Fail-closed reads exclude recalled message by default
        assert [m.id for m in await msg_store.get_group_messages("10001")] == [g1_keep]
        assert [
            m.id
            for m in await msg_store.get_messages_in_range(
                group_id="10001", user_id="2001", start_id=g1_keep, end_id=g1_recall
            )
        ] == [g1_keep]
        assert [
            m.id for m in await topic_store.get_topic_messages("10001", topic.id)
        ] == [g1_keep]

        # Session context excludes recalled message
        ctx = await session_store.build_context(
            session_key="group:10001",
            group_id="10001",
            user_id="2001",
            system_prompt="sys",
            up_to_id=g1_recall,
        )
        all_text = "\n".join(m["content"] for m in ctx)
        assert "正常消息一" in all_text
        assert "敏感撤回消息内容" not in all_text
        assert "[已撤回]" not in all_text

        # Diary window fetch excludes recalled message
        diary = DiaryManager(
            db,
            cfg,
            diary_store=None,  # type: ignore[arg-type]
            message_store=msg_store,
            persona_store=None,  # type: ignore[arg-type]
            llm_client=None,  # type: ignore[arg-type]
        )
        diary_msgs = await diary._fetch_window_messages(2990, 3020)
        assert g1_recall not in [m.id for m in diary_msgs]
        assert g1_keep in [m.id for m in diary_msgs]

        # Consolidation skips recalled records even if passed directly
        consolidator = MemoryConsolidator(
            config=cfg,
            message_store=msg_store,
            session_store=session_store,
            memory_store=mem_store,
            llm_client=None,  # type: ignore[arg-type]
        )
        ep = ClosedEpisode(
            session_key="group:10001",
            group_id="10001",
            user_id="2002",
            episode_id=1,
            start_msg_id=g1_recall,
            end_msg_id=g1_recall,
            closed_at=3010,
        )
        res = await consolidator._consolidate_records_unlocked(
            ep,
            [
                MessageRecord(
                    id=g1_recall,
                    group_id="10001",
                    user_id="2002",
                    sender_name="Bob",
                    role="user",
                    content="[已撤回]",
                    created_at=3005,
                    recalled=True,
                )
            ],
            advance_cursor=False,
            topic_meta=None,
        )
        assert res.degraded is False

        # Monotonic pointer guard: _fetch_episode_bounds MUST still include g1_recall
        bounds = await session_store._fetch_episode_bounds(
            group_id="10001",
            user_id="2001",
            start_id=g1_keep,
            end_id=g1_recall,
        )
        assert bounds == (g1_keep, g1_recall)

        # WebUI browsing retains recalled message and exposes recalled=True
        page = await msg_store.get_chat_messages_page(
            group_id="10001", user_id=None, limit=20
        )
        by_id = {m["id"]: m for m in page["messages"]}
        assert g1_recall in by_id
        assert by_id[g1_recall]["recalled"] is True
        assert by_id[g1_recall]["content"] == "[已撤回]"
        assert by_id[g1_keep]["recalled"] is False


@pytest.mark.asyncio
async def test_napcat_group_recall_no_dedup_collision_and_negative_id(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        received_recalls: list[GroupRecallEvent] = []

        async def _on_recall(ev: GroupRecallEvent) -> None:
            received_recalls.append(ev)

        adapter = NapCatAdapter(cfg, msg_store, on_group_recall=_on_recall)

        # First receive inbound group message with negative message_id
        inbound = await adapter.handle_event(
            {
                "post_type": "message",
                "message_type": "group",
                "self_id": 9999,
                "group_id": 10001,
                "user_id": 2001,
                "message_id": -987654321,
                "time": 4000,
                "sender": {"nickname": "Alice"},
                "message": [{"type": "text", "data": {"text": "发错图了马上撤"}}],
            }
        )
        assert inbound is not None
        assert inbound.message_id == "-987654321"

        # Immediately receive group_recall with the SAME negative message_id
        # (including admin operator_id != user_id)
        recall_ev = await adapter.handle_group_recall_event(
            {
                "post_type": "notice",
                "notice_type": "group_recall",
                "self_id": 9999,
                "group_id": 10001,
                "user_id": 2001,
                "operator_id": 2999,
                "message_id": -987654321,
                "time": 4002,
            }
        )
        assert recall_ev is not None
        assert recall_ev.message_id == "-987654321"
        assert recall_ev.operator_id == "2999"
        assert len(received_recalls) == 1

        # Disallowed group is ignored
        ignored = await adapter.handle_group_recall_event(
            {
                "post_type": "notice",
                "notice_type": "group_recall",
                "self_id": 9999,
                "group_id": 99999,
                "user_id": 2001,
                "operator_id": 2001,
                "message_id": -1,
                "time": 4003,
            }
        )
        assert ignored is None


@pytest.mark.asyncio
async def test_bot_group_recall_purges_queues_and_cancels_inflight_reply(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    now_box = [5000.0]

    class _FakeAdapter:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []
            self._on_message = None
            self._on_poke = None
            self._on_group_recall = None
            self._on_self_connected = None

        async def send_reply(self, text: str, **kwargs: Any) -> int:
            self.sent.append({"text": text, **kwargs})
            return 999

        def is_group_muted(self, group_id: str) -> bool:
            return False

        def is_dry_run(self, group_id: str | None = None) -> bool:
            return False

        async def wait_for_group_vision(self, *args: Any, **kwargs: Any) -> None:
            return None

    class _RecallDuringSpeakerLLM:
        def __init__(self, on_call: Any) -> None:
            self._on_call = on_call
            self.calls = 0

        async def run_tool_loop(self, *args: Any, **kwargs: Any) -> AgentResult:
            self.calls += 1
            await self._on_call()
            return AgentResult(
                content="这句回复应该被发前守卫静默取消",
                model="fake-speaker",
                usage=TokenUsage(),
                messages=[],
                steps=1,
            )

    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        topic_store = TopicStore(db)
        await topic_store.init()
        trace_logger = TraceLogger(cfg.trace)
        trace_payload_store = TracePayloadStore(db)
        await trace_payload_store.init()

        fake_adapter = _FakeAdapter()
        bot_ref: list[SpectraBot] = []

        # Append two messages: one for queue purge, one for in-flight cancel
        q_db_id = await msg_store.append_message(
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            role="user",
            content="排队中的消息",
            created_at=5000,
            platform_message_id="-101",
        )
        inflight_db_id = await msg_store.append_message(
            group_id="10001",
            user_id="2002",
            sender_name="Bob",
            role="user",
            content="正在生成回复的消息",
            created_at=5001,
            platform_message_id="-202",
        )

        async def _trigger_recall_mid_generation() -> None:
            await bot_ref[0]._handle_group_recall(
                GroupRecallEvent(
                    self_id="9999",
                    group_id="10001",
                    user_id="2002",
                    operator_id="2002",
                    message_id="-202",
                    timestamp=5002,
                )
            )

        fake_llm = _RecallDuringSpeakerLLM(_trigger_recall_mid_generation)
        persona_store = PersonaStore(db, prompts_dir=tmp_path)
        await persona_store.init()
        bot = SpectraBot(
            cfg,
            db=db,
            topic_store=topic_store,
            adapter=fake_adapter,  # type: ignore[arg-type]
            llm_client=fake_llm,  # type: ignore[arg-type]
            clock_fn=lambda: now_box[0],
        )
        bot._message_store = msg_store
        bot._session_store = session_store
        bot._persona_store = persona_store
        bot._trace_logger = trace_logger
        bot._trace_payload_store = trace_payload_store
        bot_ref.append(bot)

        # 1. Queue purge + held_batch purge
        q_msg = InboundMessage(
            db_id=q_db_id,
            message_id="-101",
            self_id="9999",
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            content="排队中的消息",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=5000,
        )
        bot._director_queues["10001"] = [q_msg]
        dummy_timer = asyncio.create_task(asyncio.sleep(60))
        bot._director_states["10001"] = _DirectorGroupState(
            held_batch=(q_msg,),
            held_wait_timer=dummy_timer,
        )
        await bot._handle_group_recall(
            GroupRecallEvent(
                self_id="9999",
                group_id="10001",
                user_id="2001",
                operator_id="2001",
                message_id="-101",
                timestamp=5001,
            )
        )
        assert bot._director_queues["10001"] == []
        assert (
            "10001" not in bot._director_states
            or bot._director_states["10001"].held_batch == ()
        )
        assert await bot._is_message_recalled(
            group_id="10001", db_id=q_db_id, platform_message_id="-101"
        )
        await asyncio.sleep(0)
        assert dummy_timer.cancelled()

        # 2. In-flight Speaker generation cancelled silently by pre-send guard
        inflight_msg = InboundMessage(
            db_id=inflight_db_id,
            message_id="-202",
            self_id="9999",
            group_id="10001",
            user_id="2002",
            sender_name="Bob",
            content="正在生成回复的消息",
            is_mentioned_bot=True,
            starts_with_at_other=False,
            timestamp=5001,
        )
        decision = GateDecision(
            session_key="group:10001",
            group_id="10001",
            user_id="2002",
            self_id="9999",
            reply_to_msg_id="-202",
            messages=(inflight_msg,),
            batch_mentioned=True,
            should_reply=True,
            shadow=False,
            effort="default",
            reason="director_reply",
        )
        dir_ctx = {
            "target_msg": inflight_msg,
            "should_quote": True,
            "reply_kind": "direct_reply",
            "would_backoff": False,
            "director_payload": {},
            "dir_res": DirectorResult(
                message_updates=(),
                decision=DirectorDecision(action="reply", target_msg_id=inflight_db_id),
            ),
        }
        sent = await bot._handle_trigger_locked(decision, director_ctx=dir_ctx)
        assert sent is False
        assert fake_llm.calls == 1
        assert fake_adapter.sent == []

        # Trace top-level reason must align to cancelled_recalled
        import json

        raw_trace = await asyncio.to_thread(
            Path(cfg.trace.path).read_text, encoding="utf-8"
        )
        trace_lines = raw_trace.strip().splitlines()
        assert trace_lines
        last_trace = json.loads(trace_lines[-1])
        assert last_trace["skip_reason"] == "cancelled_recalled"
        assert last_trace["reason"] == "cancelled_recalled"

        # 3. Pre-speaker guard skips LLM completely when already recalled
        # and persists cancelled_recalled trace payload without UnboundLocalError.
        sent_again = await bot._handle_trigger_locked(decision, director_ctx=dir_ctx)
        assert sent_again is False
        assert fake_llm.calls == 1  # Speaker LLM was NOT called a second time!

        raw_trace_after = await asyncio.to_thread(
            Path(cfg.trace.path).read_text, encoding="utf-8"
        )
        trace_lines_after = raw_trace_after.strip().splitlines()
        assert len(trace_lines_after) == len(trace_lines) + 1
        pre_guard_trace = json.loads(trace_lines_after[-1])
        assert pre_guard_trace["skip_reason"] == "cancelled_recalled"
        assert pre_guard_trace["reason"] == "cancelled_recalled"
        assert pre_guard_trace["has_payload"] is True
        saved_payload = await trace_payload_store.get_payload(
            pre_guard_trace["trace_id"]
        )
        assert saved_payload is not None
        assert saved_payload["summary"]["skip_reason"] == "cancelled_recalled"
        assert saved_payload["summary"]["reason"] == "cancelled_recalled"
        assert "kb_layer_hits" not in saved_payload["payload"]["context"]
        assert "kb_vector_shadow_trace" not in saved_payload["payload"]["context"]

        # 4. 180s TTL pruning works cleanly
        now_box[0] += 181.0
        bot._prune_recalled_guards(now_box[0])
        assert ("10001", "-202") not in bot._recalled_platform_ids
        assert inflight_db_id not in bot._recalled_db_ids


@pytest.mark.asyncio
async def test_director_receives_deterministic_duplicate_image_tags(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    captured_calls: list[dict[str, Any]] = []

    class _FakeDirectorClient:
        async def evaluate(self, **kwargs: Any) -> DirectorResult:
            captured_calls.append(kwargs)
            return DirectorResult(
                message_updates=(),
                decision=DirectorDecision(action="ignore"),
            )

    class _FakeAdapter:
        def is_group_muted(self, group_id: str) -> bool:
            return False

        def is_dry_run(self, group_id: str | None = None) -> bool:
            return False

    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        session_store = SessionStore(db, msg_store, cfg.session)
        await session_store.init()
        topic_store = TopicStore(db)
        await topic_store.init()
        trace_logger = TraceLogger(cfg.trace)

        sha = "f" * 64
        await msg_store.append_message(
            group_id="10001",
            user_id="2001",
            sender_name="Alice",
            role="user",
            content="[图片: 一碗热气腾腾的拉面]",
            created_at=6000,
            media=[{"kind": "image", "sha256": sha, "caption": "一碗热气腾腾的拉面"}],
        )
        m2_id = await msg_store.append_message(
            group_id="10001",
            user_id="2002",
            sender_name="Bob",
            role="user",
            content="[图片: 一碗热气腾腾的拉面]",
            created_at=6005,
            platform_message_id="pm_dup_2",
            media=[{"kind": "image", "sha256": sha, "caption": "一碗热气腾腾的拉面"}],
        )

        persona_store = PersonaStore(db, prompts_dir=tmp_path)
        await persona_store.init()
        bot = SpectraBot(
            cfg,
            db=db,
            topic_store=topic_store,
            director_client=_FakeDirectorClient(),  # type: ignore[arg-type]
            adapter=_FakeAdapter(),  # type: ignore[arg-type]
        )
        bot._message_store = msg_store
        bot._session_store = session_store
        bot._persona_store = persona_store
        bot._trace_logger = trace_logger

        from spectra.gate import EntryGate

        bot._gate = EntryGate(cfg, msg_store, lambda _d: asyncio.sleep(0))

        m2_in = InboundMessage(
            db_id=m2_id,
            message_id="pm_dup_2",
            self_id="9999",
            group_id="10001",
            user_id="2002",
            sender_name="Bob",
            content="[图片: 一碗热气腾腾的拉面]",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=6005,
        )
        await bot._process_director_batch("10001", (m2_in,))
        assert len(captured_calls) == 1
        hist = captured_calls[0]["history_messages"]
        pend = captured_calls[0]["pending_messages"]
        assert hist[-1]["content"] == "[图片: 一碗热气腾腾的拉面]"
        assert (
            pend[0]["content"] == "[图片(与前面Alice发的是同一张): 一碗热气腾腾的拉面]"
        )
        await bot._gate.close()
