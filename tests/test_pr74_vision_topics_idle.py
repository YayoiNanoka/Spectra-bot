"""Regression tests for PR #74: P0-1 vision, still_fits, P0-4 topics, P0-5 idle."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from PIL import Image
from tenacity import wait_none

from spectra.bot import SpectraBot
from spectra.config import (
    AccessConfig,
    AppConfig,
    DirectorConfig,
    GateConfig,
    JevConfig,
    LLMConfig,
    MemoryConfig,
    NapCatConfig,
    SessionConfig,
    VisionConfig,
)
from spectra.db import Database
from spectra.director import (
    DirectorDecision,
    DirectorMessageUpdate,
    DirectorResult,
    _parse_director_json_object,
    parse_director_response,
)
from spectra.messages import MessageStore
from spectra.napcat import VISION_PENDING_IMAGE_TAG, InboundMessage
from spectra.sessions import SessionStore
from spectra.topics import TopicStore
from spectra.vision import ImageCaptioner, ImageCaptionResult


def _tiny_png_bytes(color: tuple[int, int, int] = (200, 120, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeLLM:
    def __init__(self, reply_text: str = "收到啦") -> None:
        self.reply_text = reply_text
        self.calls: list[list[dict[str, Any]]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> str:
        self.calls.append(list(messages))
        return self.reply_text

    async def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> tuple[str, list[Any]]:
        self.calls.append(list(messages))
        return self.reply_text, []

    async def close(self) -> None:
        return None


class _FakeDirector:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    @property
    def is_configured(self) -> bool:
        return True

    async def evaluate(self, **kwargs: Any) -> DirectorResult:
        self.calls.append(dict(kwargs))
        return self._handler(kwargs)

    async def close(self) -> None:
        return None


def _base_config(
    tmp_path: Path,
    *,
    debounce_sec: float = 0.02,
    max_wait_sec: float = 0.08,
    idle_no_active_hours: float = 3.0,
    idle_hard_hours: float = 6.0,
) -> AppConfig:
    cfg = AppConfig(
        access=AccessConfig(
            group_mode="whitelist",
            group_whitelist=["100"],
            owner_qq="99999",
        ),
        napcat=NapCatConfig(dry_run=True),
        llm=LLMConfig(api_key="test-key", model="test-llm"),
        jev=JevConfig(enabled=False, still_fits_enabled=False),
        director=DirectorConfig(
            enabled=True,
            api_key="test-key",
            model="test-dir",
            natural_batch_debounce_sec=debounce_sec,
        ),
        gate=GateConfig(
            proactive_mode="on",
            group_debounce_sec=debounce_sec,
            max_batch_wait_sec=max_wait_sec,
            proactive_cooldown_sec=0.0,
            proactive_max_per_hour=100,
        ),
        memory=MemoryConfig(enabled=False),
        session=SessionConfig(
            group_idle_reset_no_active_hours=idle_no_active_hours,
            group_idle_reset_hard_hours=idle_hard_hours,
        ),
        vision=VisionConfig(enabled=True, api_key="test-vision-key", model="test-vlm"),
    )
    cfg.db.path = tmp_path / "bot.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.sleep.enabled = False
    return cfg


def _group_event(
    *,
    msg_id: int,
    user_id: str,
    sender_name: str,
    timestamp: int,
    segments: list[dict[str, Any]],
    group_id: str = "100",
) -> dict[str, Any]:
    return {
        "post_type": "message",
        "message_type": "group",
        "self_id": "999",
        "group_id": group_id,
        "user_id": user_id,
        "message_id": str(msg_id),
        "time": timestamp,
        "sender": {"card": sender_name, "nickname": sender_name},
        "message": segments,
    }


# ---------------------------------------------------------------------------
# P0-1: Async placeholder + background vision + pre-batch wait & refresh
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_1_slow_vision_preserves_order_and_refreshes_batch(
    tmp_path: Path,
) -> None:
    """Slow image before text keeps db_id/group_seq order and refreshes caption."""
    cfg = _base_config(tmp_path, debounce_sec=0.04, max_wait_sec=0.12)

    class _SlowCaptioner:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def init(self) -> None:
            return None

        async def analyze_inbound_image_with_media(
            self, source: str, *, recent_works: Any = ()
        ) -> tuple[ImageCaptionResult | None, str, str]:
            self.calls.append(source)
            await asyncio.sleep(0.15)
            return (
                ImageCaptionResult(
                    category="other",
                    summary="二阶堂希罗面板截图 15攻",
                ),
                "a" * 64,
                "image/png",
            )

        async def close(self) -> None:
            return None

    def _dir_handler(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        return DirectorResult(
            [],
            DirectorDecision(
                action="reply",
                target_msg_id=int(last["id"]),
                should_quote=False,
                reason="reply_with_vision",
            ),
            model="fake-dir",
        )

    captioner = _SlowCaptioner()
    llm = _FakeLLM("希罗15攻太低了")
    director = _FakeDirector(_dir_handler)

    bot = SpectraBot(
        cfg,
        captioner=captioner,  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
        director_client=director,  # type: ignore[arg-type]
        vision_wait_timeout_sec=2.0,
    )
    async with bot:
        assert bot.adapter is not None
        assert bot.message_store is not None

        img_evt = _group_event(
            msg_id=101,
            user_id="1001",
            sender_name="Eksistere",
            timestamp=1700001000,
            segments=[{"type": "image", "data": {"url": "https://cdn.example/1.png"}}],
        )
        txt_evt = _group_event(
            msg_id=102,
            user_id="1001",
            sender_name="Eksistere",
            timestamp=1700001001,
            segments=[{"type": "text", "data": {"text": "都快结束了面板才15攻"}}],
        )

        # Send image first, then text immediately while vision is still sleeping 0.15s.
        img_task = asyncio.create_task(bot.adapter.handle_event(img_evt))
        await asyncio.sleep(0.01)
        txt_inbound = await bot.adapter.handle_event(txt_evt)
        img_inbound = await img_task

        assert img_inbound is not None and txt_inbound is not None
        # Strict arrival order: image row has smaller db_id & group_seq than text.
        assert img_inbound.db_id < txt_inbound.db_id
        assert img_inbound.content == VISION_PENDING_IMAGE_TAG

        # Drain director worker cleanly.
        for w in list(bot._director_workers.values()):
            await w

        # DB row must be backfilled with the real caption and media metadata.
        img_row = await bot.message_store.get_message(img_inbound.db_id)
        txt_row = await bot.message_store.get_message(txt_inbound.db_id)
        assert img_row is not None and txt_row is not None
        assert img_row.group_seq is not None and txt_row.group_seq is not None
        assert img_row.group_seq < txt_row.group_seq
        assert "[图片: 二阶堂希罗面板截图 15攻]" in img_row.content
        assert VISION_PENDING_IMAGE_TAG not in img_row.content
        assert img_row.media and img_row.media[0]["sha256"] == "a" * 64

        # Director must have received the real caption (NOT placeholder).
        assert len(director.calls) == 1
        pending_contents = [
            str(m["content"]) for m in director.calls[0]["pending_messages"]
        ]
        assert any("二阶堂希罗面板截图 15攻" in c for c in pending_contents)
        assert all(VISION_PENDING_IMAGE_TAG not in c for c in pending_contents)

        # Speaker must also have received the real caption (NOT placeholder).
        assert len(llm.calls) == 1
        speaker_blob = "\n".join(str(m.get("content", "")) for m in llm.calls[0])
        assert "二阶堂希罗面板截图 15攻" in speaker_blob
        assert VISION_PENDING_IMAGE_TAG not in speaker_blob


@pytest.mark.asyncio
async def test_p0_1_vision_timeout_fallback_and_clean_shutdown(tmp_path: Path) -> None:
    """Timeout degrades to [图片], errors backfill cleanly, close() is leak-free."""
    cfg = _base_config(tmp_path, debounce_sec=0.01, max_wait_sec=0.02)

    class _HangingAndFailingCaptioner:
        async def init(self) -> None:
            return None

        async def analyze_inbound_image_with_media(
            self, source: str, *, recent_works: Any = ()
        ) -> tuple[ImageCaptionResult | None, str, str]:
            if "hang" in source:
                await asyncio.sleep(5.0)
                return None, "", ""
            await asyncio.sleep(0.01)
            raise RuntimeError("upstream vlm boom")

        async def close(self) -> None:
            return None

    def _dir_handler(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        if int(last["id"]) >= 2:
            return DirectorResult(
                [],
                DirectorDecision(
                    action="reply",
                    target_msg_id=int(last["id"]),
                    reason="reply_on_hang",
                ),
                model="fake-dir",
            )
        return DirectorResult(
            [],
            DirectorDecision(action="ignore", reason="ok"),
            model="fake-dir",
        )

    director = _FakeDirector(_dir_handler)
    llm = _FakeLLM("看到图啦")
    bot = SpectraBot(
        cfg,
        captioner=_HangingAndFailingCaptioner(),  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
        director_client=director,  # type: ignore[arg-type]
        vision_wait_timeout_sec=0.05,
    )
    hang_db_id = 0
    async with bot:
        assert bot.adapter is not None
        assert bot.message_store is not None

        # 1) Failing vision -> DB backfilled to "[图片]", never stuck at "[图片识别中]".
        fail_in = await bot.adapter.handle_event(
            _group_event(
                msg_id=201,
                user_id="1001",
                sender_name="Alice",
                timestamp=1700002000,
                segments=[{"type": "image", "data": {"url": "https://cdn/fail.png"}}],
            )
        )
        assert fail_in is not None
        for w in list(bot._director_workers.values()):
            await w
        fail_row = await bot.message_store.get_message(fail_in.db_id)
        assert fail_row is not None
        assert fail_row.content == "[图片]"

        # 2) Hanging vision -> Director & Speaker wait <=0.05s and see "[图片]".
        hang_in = await bot.adapter.handle_event(
            _group_event(
                msg_id=202,
                user_id="1001",
                sender_name="Alice",
                timestamp=1700002005,
                segments=[{"type": "image", "data": {"url": "https://cdn/hang.png"}}],
            )
        )
        assert hang_in is not None
        hang_db_id = hang_in.db_id
        for w in list(bot._director_workers.values()):
            await w
        assert len(director.calls) == 2
        hang_pending = str(director.calls[1]["pending_messages"][0]["content"])
        assert hang_pending == "[图片]"
        assert VISION_PENDING_IMAGE_TAG not in hang_pending
        assert len(llm.calls) == 1
        speaker_blob = "\n".join(str(m.get("content", "")) for m in llm.calls[0])
        assert "[图片]" in speaker_blob
        assert VISION_PENDING_IMAGE_TAG not in speaker_blob
        # Exiting `async with bot` cancels the hanging task with 0 ResourceWarning.

    # After close(), cancelled in-flight vision row must be degraded to "[图片]" in DB.
    check_db = Database(cfg.db.path)
    await check_db.connect()
    try:
        ms = MessageStore(check_db)
        hang_row = await ms.get_message(hang_db_id)
        assert hang_row is not None
        assert hang_row.content == "[图片]"
        assert VISION_PENDING_IMAGE_TAG not in hang_row.content
    finally:
        await check_db.close()


@pytest.mark.asyncio
async def test_p0_1_vision_timeout_retry_capped_at_two_attempts(tmp_path: Path) -> None:
    """ImageCaptioner retries APITimeoutError at most once (2 total attempts)."""
    db = Database(tmp_path / "vision.db")
    await db.connect()
    try:
        attempts = 0

        class _TimeoutCompletions:
            async def create(self, **kwargs: Any) -> Any:
                nonlocal attempts
                attempts += 1
                raise openai.APITimeoutError(
                    request=httpx.Request("POST", "https://api.example/v1/chat")
                )

        class _FakeOpenAI:
            chat = type("Chat", (), {"completions": _TimeoutCompletions()})()

        cap = ImageCaptioner(
            db,
            VisionConfig(enabled=True, api_key="k", model="vlm", timeout_sec=1.0),
            openai_client=_FakeOpenAI(),  # type: ignore[arg-type]
            retry_wait=wait_none(),
        )
        await cap.init()
        src = "base64://" + base64.b64encode(_tiny_png_bytes()).decode("ascii")
        res = await cap.caption(src)
        assert res is None
        assert attempts == 2
        await cap.close()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Item 2: still_fits_enabled defaults to False
# ---------------------------------------------------------------------------


def test_still_fits_enabled_defaults_false_and_can_be_enabled() -> None:
    assert JevConfig().still_fits_enabled is False
    assert AppConfig().jev.still_fits_enabled is False
    assert JevConfig(still_fits_enabled=True).still_fits_enabled is True

    example_path = Path(__file__).resolve().parent.parent / "config.example.json"
    example_data = json.loads(example_path.read_text(encoding="utf-8"))
    assert example_data["jev"]["still_fits_enabled"] is False


# ---------------------------------------------------------------------------
# P0-4: Topic state machine fixes
# ---------------------------------------------------------------------------


def test_p0_4_duplicate_json_keys_preserve_non_empty_title_and_summary() -> None:
    raw = (
        '{"message_updates":[{"msg_id":8965,"topic_op":"promote_new",'
        '"topic_id":null,"summary_update":null,"title":"塔理开阿尔局",'
        '"summary":"塔理在星趴开新对局","seed_msg_ids":[8965,8966,8967],'
        '"title":null,"summary":null,"seed_msg_ids":[]}],'
        '"decision":{"addressee":"open_to_group","action":"ignore","reason":"ok"}}'
    )
    parsed = _parse_director_json_object(raw)
    assert parsed is not None
    norm = parse_director_response(parsed)
    assert norm is not None
    updates, decision = norm
    assert decision.action == "ignore"
    assert len(updates) == 1
    assert updates[0].title == "塔理开阿尔局"
    assert updates[0].summary == "塔理在星趴开新对局"
    assert updates[0].seed_msg_ids == (8965, 8966, 8967)

    # Empty string/list/dict do not overwrite; False and 0 are preserved, not empty.
    raw2 = (
        '{"title":"真标题","title":"   ","summary":null,"summary":"后置摘要",'
        '"meta":{"a":1},"meta":{},"should_quote":false,"should_quote":null,'
        '"flag":true,"flag":false,"count":0,"count":""}'
    )
    parsed2 = _parse_director_json_object(raw2)
    assert parsed2 == {
        "title": "真标题",
        "summary": "后置摘要",
        "meta": {"a": 1},
        "should_quote": False,
        "flag": False,
        "count": 0,
    }


@pytest.mark.asyncio
async def test_p0_4_topic_empty_title_seed_tolerance_and_assistant_filter(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "topics.db")
    await db.connect()
    try:
        ms = MessageStore(db)
        ts = TopicStore(db)
        await ms.init()
        await ts.init()

        m1, _ = await ms.append_message_with_seq(
            group_id="100",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="旧消息",
            created_at=1000,
        )
        m2, _ = await ms.append_message_with_seq(
            group_id="100",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="聊怪猎1",
            created_at=50000,
        )
        m3, _ = await ms.append_message_with_seq(
            group_id="100",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="聊怪猎2",
            created_at=50010,
        )
        m4, _ = await ms.append_message_with_seq(
            group_id="100",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="聊怪猎3",
            created_at=50020,
        )
        m_bot, _ = await ms.append_message_with_seq(
            group_id="100",
            user_id="999",
            sender_name="Spectra",
            role="assistant",
            content="机器人回复",
            created_at=50025,
        )

        # 1) list_unassigned_messages MUST NOT return role='assistant'.
        unassigned = await ts.list_unassigned_messages("100", limit=20)
        assert all(r.role == "user" for r in unassigned)
        assert m_bot not in [r.id for r in unassigned]

        # 2) promote_topic rejects empty/whitespace title (no "未命名话题").
        assert (
            await ts.promote_topic(
                "group:100",
                [m2, m3, m4],
                title="",
                summary="s",
                current_seq=5,
                min_messages=3,
                now=50030,
            )
            is None
        )
        assert (
            await ts.promote_topic(
                "group:100",
                [m2, m3, m4],
                title="   ",
                summary="s",
                current_seq=5,
                min_messages=3,
                now=50030,
            )
            is None
        )
        assert await ts.list_active_topics("group:100") == []

        # 3) First create an existing topic owning m1, then promote [m1, m2, m3, m4]
        # with min_messages=3 -> m1 is filtered out, remaining 3 unassigned succeed!
        t_old = await ts.promote_topic(
            "group:100",
            [m1],
            title="已有旧话题",
            summary="old",
            current_seq=5,
            min_messages=1,
            now=1000,
        )
        assert t_old is not None

        t_new = await ts.promote_topic(
            "group:100",
            [m1, m2, m3, m4],
            title="怪猎联机",
            summary="一起打怪猎",
            current_seq=5,
            min_messages=3,
            now=50030,
        )
        assert t_new is not None
        assert t_new.title == "怪猎联机"
        assert t_new.msg_count == 3

        # 4) apply_director_updates rejects assistant or stale/unallowed old msgs.
        m_stale, _ = await ms.append_message_with_seq(
            group_id="100",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="跨天很老的消息",
            created_at=100,
        )
        res = await ts.apply_director_updates(
            "group:100",
            [
                DirectorMessageUpdate(
                    msg_id=m_bot, topic_op="assign", topic_id=t_new.id
                ),
                DirectorMessageUpdate(
                    msg_id=m_stale, topic_op="assign", topic_id=t_new.id
                ),
            ],
            current_seq=6,
            allowed_assign_msg_ids={m2, m3, m4},
            min_assign_ts=40000,
            now=50040,
        )
        assert res.assigned_msg_ids == []
        assert res.ignored_updates == 2
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# P0-5: Topic OR 3h expiry + unified 3h/6h idle reset synced across Director & Speaker
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_5_topic_expires_after_3h_even_under_50_messages(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "expire.db")
    await db.connect()
    try:
        ms = MessageStore(db)
        ts = TopicStore(db)
        await ms.init()
        await ts.init()

        m1, _ = await ms.append_message_with_seq(
            group_id="100",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="话题1",
            created_at=10000,
        )
        t1 = await ts.promote_topic(
            "group:100",
            [m1],
            title="短话题",
            summary="sum",
            current_seq=1,
            min_messages=1,
            now=10000,
        )
        assert t1 is not None

        # Only 5 messages passed (< 50), but 3h (10800s) elapsed -> inactive_timeout.
        archived = await ts.expire_stale_topics(
            "group:100",
            current_seq=6,
            expire_after=50,
            expire_after_sec=10800,
            now=10000 + 10800,
        )
        assert len(archived) == 1
        assert archived[0].id == t1.id
        assert archived[0].end_reason == "inactive_timeout"
        assert await ts.list_active_topics("group:100") == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p0_5_idle_4h_with_ignored_first_msg_syncs_director_and_speaker(
    tmp_path: Path,
) -> None:
    """4h idle + ignored msg#2 + msg#3 42s later -> idle_no_active & synced."""
    cfg = _base_config(
        tmp_path,
        debounce_sec=0.0,
        max_wait_sec=0.0,
        idle_no_active_hours=3.0,
        idle_hard_hours=6.0,
    )
    t0 = 1700000000
    wall_now = [t0]

    def _dir_handler(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        content = str(last["content"])
        mid = int(last["id"])
        if "第一轮" in content:
            return DirectorResult(
                [
                    DirectorMessageUpdate(
                        msg_id=mid,
                        topic_op="promote_new",
                        title="上午话题",
                        summary="上午聊的",
                        seed_msg_ids=(mid,),
                    )
                ],
                DirectorDecision(
                    action="reply",
                    target_msg_id=mid,
                    reason="reply_1",
                ),
                model="fake-dir",
            )
        if "冷场后路过" in content:
            return DirectorResult(
                [],
                DirectorDecision(action="ignore", reason="ignore_first_after_idle"),
                model="fake-dir",
            )
        return DirectorResult(
            [],
            DirectorDecision(action="reply", target_msg_id=mid, reason="reply_2"),
            model="fake-dir",
        )

    director = _FakeDirector(_dir_handler)
    llm = _FakeLLM("回你啦")
    cfg.director.topic_promote_min_messages = 1

    bot = SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        director_client=director,  # type: ignore[arg-type]
        wall_clock_fn=lambda: float(wall_now[0]),
    )
    async with bot:
        assert bot.adapter is not None
        assert bot.topic_store is not None
        assert bot.session_store is not None

        # Round 1 at t0: creates active topic and replies.
        m1 = await bot.adapter.handle_event(
            _group_event(
                msg_id=301,
                user_id="1001",
                sender_name="Alice",
                timestamp=t0,
                segments=[{"type": "text", "data": {"text": "第一轮聊上午的事"}}],
            )
        )
        assert m1 is not None
        for w in list(bot._director_workers.values()):
            await w
        assert len(await bot.topic_store.list_active_topics("group:100")) == 1

        # 4 hours later: m2 arrives and is ignored by Director.
        t_4h = t0 + 4 * 3600
        wall_now[0] = t_4h
        m2 = await bot.adapter.handle_event(
            _group_event(
                msg_id=302,
                user_id="1002",
                sender_name="Bob",
                timestamp=t_4h,
                segments=[{"type": "text", "data": {"text": "冷场后路过一句"}}],
            )
        )
        assert m2 is not None
        for w in list(bot._director_workers.values()):
            await w

        # Active topic expired as inactive_timeout; windows synced to m2.db_id.
        assert await bot.topic_store.list_active_topics("group:100") == []
        assert bot._director_window_start_id["100"] == m2.db_id
        sess_after_m2 = await bot.session_store.get_or_create("group:100")
        assert sess_after_m2.window_start_id == m2.db_id

        # 42 seconds later: m3 arrives and triggers Speaker.
        t_4h_42 = t_4h + 42
        wall_now[0] = t_4h_42
        m3 = await bot.adapter.handle_event(
            _group_event(
                msg_id=303,
                user_id="1002",
                sender_name="Bob",
                timestamp=t_4h_42,
                segments=[{"type": "text", "data": {"text": "下午好呀大家在吗"}}],
            )
        )
        assert m3 is not None
        for w in list(bot._director_workers.values()):
            await w

        # Director saw ONLY m2 in history (not m1 from 4h ago).
        dir_hist_ids = [int(h["id"]) for h in director.calls[-1]["history_messages"]]
        assert dir_hist_ids == [m2.db_id]

        # Speaker saw m2 & m3 (not m1 from 4h ago), and trace recorded idle_no_active!
        speaker_blob = "\n".join(str(m.get("content", "")) for m in llm.calls[-1])
        assert "冷场后路过一句" in speaker_blob
        assert "下午好呀大家在吗" in speaker_blob
        assert "第一轮聊上午的事" not in speaker_blob

        sess_after_m3 = await bot.session_store.get_or_create("group:100")
        assert sess_after_m3.window_start_id == m2.db_id

        raw_trace = await asyncio.to_thread(
            Path(cfg.trace.path).read_text, encoding="utf-8"
        )
        trace_lines = [
            json.loads(line) for line in raw_trace.splitlines() if line.strip()
        ]
        replied_traces = [
            t
            for t in trace_lines
            if t.get("reply_sent") is True or t.get("should_reply") is True
        ]
        assert replied_traces[-1]["continuity_reason"] == "idle_no_active"


@pytest.mark.asyncio
async def test_p0_5_idle_6h_triggers_idle_hard_atomic_sync(tmp_path: Path) -> None:
    """After 6h idle, idle_hard resets Director & Speaker windows atomically."""
    cfg = _base_config(
        tmp_path,
        debounce_sec=0.0,
        max_wait_sec=0.0,
        idle_no_active_hours=3.0,
        idle_hard_hours=6.0,
    )
    cfg.director.topic_promote_min_messages = 1
    t0 = 1700010000
    wall_now = [t0]

    def _dir_handler(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        mid = int(last["id"])
        updates = (
            [
                DirectorMessageUpdate(
                    msg_id=mid,
                    topic_op="promote_new",
                    title="持久话题",
                    summary="讨论中",
                    seed_msg_ids=(mid,),
                )
            ]
            if "早班" in str(last["content"])
            else []
        )
        return DirectorResult(
            updates,
            DirectorDecision(action="reply", target_msg_id=mid, reason="reply"),
            model="fake-dir",
        )

    director = _FakeDirector(_dir_handler)
    llm = _FakeLLM("晚上好")
    bot = SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        director_client=director,  # type: ignore[arg-type]
        wall_clock_fn=lambda: float(wall_now[0]),
    )
    async with bot:
        assert bot.adapter is not None
        assert bot.session_store is not None

        m1 = await bot.adapter.handle_event(
            _group_event(
                msg_id=401,
                user_id="1001",
                sender_name="Alice",
                timestamp=t0,
                segments=[{"type": "text", "data": {"text": "早班打卡开始干活了"}}],
            )
        )
        assert m1 is not None
        for w in list(bot._director_workers.values()):
            await w

        t_6h = t0 + 6 * 3600 + 30
        wall_now[0] = t_6h
        m2 = await bot.adapter.handle_event(
            _group_event(
                msg_id=402,
                user_id="1002",
                sender_name="Bob",
                timestamp=t_6h,
                segments=[{"type": "text", "data": {"text": "晚班来了大家晚上好"}}],
            )
        )
        assert m2 is not None
        for w in list(bot._director_workers.values()):
            await w

        assert bot._director_window_start_id["100"] == m2.db_id
        sess = await bot.session_store.get_or_create("group:100")
        assert sess.window_start_id == m2.db_id
        assert director.calls[-1]["history_messages"] == []

        speaker_blob = "\n".join(str(m.get("content", "")) for m in llm.calls[-1])
        assert "晚班来了大家晚上好" in speaker_blob
        assert "早班打卡开始干活了" not in speaker_blob

        raw_trace = await asyncio.to_thread(
            Path(cfg.trace.path).read_text, encoding="utf-8"
        )
        trace_lines = [
            json.loads(line) for line in raw_trace.splitlines() if line.strip()
        ]
        replied_traces = [t for t in trace_lines if t.get("should_reply") is True]
        assert replied_traces[-1]["continuity_reason"] == "idle_hard"


@pytest.mark.asyncio
async def test_p0_5_idle_reset_restart_profile_reload_and_over_max_compaction(
    tmp_path: Path,
) -> None:
    """P1-2/P1-3: restart after idle reset reloads profile; >max msgs compacts."""
    db = Database(tmp_path / "sess_idle.db")
    await db.connect()
    try:
        ms = MessageStore(db)
        await ms.init()
        ss = SessionStore(
            db,
            ms,
            SessionConfig(
                group_context_max_messages=10,
                group_context_keep_messages=4,
            ),
        )
        await ss.init()

        m1 = await ms.append_message(
            group_id="100",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="旧消息",
            created_at=1000,
        )
        m2 = await ms.append_message(
            group_id="100",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="冷场后首条",
            created_at=20000,
        )
        await ss.apply_group_idle_reset(
            session_key="group:100",
            window_start_id=m2,
            reason="idle_no_active",
            now=20000,
        )

        # Case 1: Simulated restart (pending_idle_reset_reason=None) still reloads
        # profile_snapshot because apply_group_idle_reset persisted last_message_at=0.
        m3 = await ms.append_message(
            group_id="100",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="重启后首句",
            created_at=20030,
        )
        batch_m3 = [
            InboundMessage(
                db_id=m3,
                message_id="m3",
                self_id="999",
                group_id="100",
                user_id="u2",
                sender_name="Bob",
                content="重启后首句",
                is_mentioned_bot=False,
                starts_with_at_other=False,
                timestamp=20030,
            )
        ]

        async def _profile_loader() -> str:
            return "【群画像】重启重载成功"

        ctx_restart = await ss.prepare_director_group_context(
            session_key="group:100",
            group_id="100",
            batch_messages=batch_m3,
            profile_loader=_profile_loader,
            pending_idle_reset_reason=None,
            now=20030,
        )
        assert ctx_restart.session.window_start_id == m2
        assert ctx_restart.session.profile_snapshot == "【群画像】重启重载成功"
        assert m1 < ctx_restart.session.window_start_id

        # Case 2: pending_idle_reset_reason with > group_context_max_messages compacts.
        m_start = await ms.append_message(
            group_id="100",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="二次冷场首条",
            created_at=50000,
        )
        await ss.apply_group_idle_reset(
            session_key="group:100",
            window_start_id=m_start,
            reason="idle_no_active",
            now=50000,
        )
        last_mid = m_start
        for idx in range(12):
            last_mid = await ms.append_message(
                group_id="100",
                user_id="u1",
                sender_name="Alice",
                role="user",
                content=f"忽略消息{idx}",
                created_at=50010 + idx,
            )
        ctx_compact = await ss.prepare_director_group_context(
            session_key="group:100",
            group_id="100",
            batch_messages=[
                InboundMessage(
                    db_id=last_mid,
                    message_id="mlast",
                    self_id="999",
                    group_id="100",
                    user_id="u1",
                    sender_name="Alice",
                    content="忽略消息6",
                    is_mentioned_bot=False,
                    starts_with_at_other=False,
                    timestamp=50020,
                )
            ],
            profile_loader=_profile_loader,
            pending_idle_reset_reason="idle_no_active",
            now=50020,
        )
        assert ctx_compact.reset_reason == "idle_no_active"
        assert ctx_compact.compacted is True
        assert ctx_compact.session.window_start_id > m_start
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_p0_5_nightly_reset_then_morning_ignore_then_5h_idle_syncs(
    tmp_path: Path,
) -> None:
    """P1-2: After nightly reset, 08:00 ignore + 13:00 reply syncs without split."""
    cfg = _base_config(
        tmp_path,
        debounce_sec=0.0,
        max_wait_sec=0.0,
        idle_no_active_hours=3.0,
        idle_hard_hours=6.0,
    )
    t0 = 1700020000
    wall_now = [t0]

    def _dir_handler(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        mid = int(last["id"])
        if "八点路过" in str(last["content"]):
            return DirectorResult(
                [],
                DirectorDecision(action="ignore", reason="morning_ignore"),
                model="fake-dir",
            )
        return DirectorResult(
            [],
            DirectorDecision(action="reply", target_msg_id=mid, reason="afternoon"),
            model="fake-dir",
        )

    director = _FakeDirector(_dir_handler)
    llm = _FakeLLM("下午好")
    bot = SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        director_client=director,  # type: ignore[arg-type]
        wall_clock_fn=lambda: float(wall_now[0]),
    )
    async with bot:
        assert bot.adapter is not None
        assert bot.session_store is not None

        # Seed prior session then run nightly reset (last_message_at -> 0).
        await bot.session_store.get_or_create("group:100", now=t0 - 3600)
        await bot.run_nightly_context_reset_once(now_ts=t0, force=True)

        # 08:00 message ignored by Director.
        t_8am = t0 + 60
        wall_now[0] = t_8am
        m_8am = await bot.adapter.handle_event(
            _group_event(
                msg_id=501,
                user_id="1001",
                sender_name="Alice",
                timestamp=t_8am,
                segments=[{"type": "text", "data": {"text": "八点路过一下"}}],
            )
        )
        assert m_8am is not None
        for w in list(bot._director_workers.values()):
            await w

        # 13:00 (5h later) message triggers Speaker -> must sync Director & Speaker!
        t_1pm = t_8am + 5 * 3600
        wall_now[0] = t_1pm
        m_1pm = await bot.adapter.handle_event(
            _group_event(
                msg_id=502,
                user_id="1002",
                sender_name="Bob",
                timestamp=t_1pm,
                segments=[{"type": "text", "data": {"text": "下午一点开饭了吗"}}],
            )
        )
        assert m_1pm is not None
        for w in list(bot._director_workers.values()):
            await w

        assert bot._director_window_start_id["100"] == m_1pm.db_id
        sess = await bot.session_store.get_or_create("group:100")
        assert sess.window_start_id == m_1pm.db_id
        assert director.calls[-1]["history_messages"] == []
        speaker_blob = "\n".join(str(m.get("content", "")) for m in llm.calls[-1])
        assert "下午一点开饭了吗" in speaker_blob
        assert "八点路过一下" not in speaker_blob
