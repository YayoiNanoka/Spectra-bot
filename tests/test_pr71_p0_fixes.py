"""Regression tests for PR #71: P0 bedtime goodnight crash, Jev connect retry,
and Director/Vision reasoning_effort & stale unassigned window fixes.
"""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from spectra.bot import SpectraBot
from spectra.config import (
    DEFAULT_STICKER_USAGE_PROMPT,
    AppConfig,
    DirectorConfig,
    JevConfig,
    VisionConfig,
)
from spectra.db import Database
from spectra.director import build_director_system_prompt
from spectra.jev import JevClient
from spectra.llm import LLMResponse
from spectra.messages import MessageStore
from spectra.napcat import NapCatAdapter
from spectra.stickers import StickerStore
from spectra.topics import TopicStore

TZ = ZoneInfo("Asia/Shanghai")

_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


class _FakeLLM:
    def __init__(self, reply: str = "困啦先睡了，大家晚安~") -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    async def complete(self, messages: list[dict[str, Any]], **kw: Any) -> LLMResponse:
        self.calls.append({"messages": list(messages), **kw})
        return LLMResponse(content=self.reply, model="fake-llm")

    async def close(self) -> None:
        return None


class _FakeAdapter(NapCatAdapter):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.sent_groups: list[str] = []

    async def _call_action(
        self,
        action: str,
        *,
        group_id: str | None = None,
        self_id: str | None = None,
        **params: Any,
    ) -> Any:
        _ = (self_id, params)
        if action == "send_group_msg" and group_id is not None:
            self.sent_groups.append(str(group_id))
        return {"message_id": 99001}


def _make_goodnight_config(
    tmp_path: Path, *, stickers_enabled: bool = True
) -> AppConfig:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.session.prompts_dir.mkdir(parents=True, exist_ok=True)
    (cfg.session.prompts_dir / "default.md").write_text(
        "你是温柔俏皮的小鲸鱼。", encoding="utf-8"
    )
    cfg.sleep.enabled = cfg.sleep.goodnight_enabled = True
    cfg.sleep.start_time, cfg.sleep.end_time = "03:45", "08:00"
    cfg.sleep.goodnight_lead_minutes = 3
    cfg.sleep.nightly_context_reset_enabled = False
    cfg.napcat.segmented_reply.enable = False
    cfg.memory.enabled = cfg.diary.enabled = False
    cfg.proactive.enabled = False
    cfg.stickers.enabled = stickers_enabled
    cfg.stickers.inject_system_prompt = True
    cfg.stickers.storage_dir = tmp_path / "stickers"
    return cfg


@pytest.mark.asyncio
async def test_p0_1_bedtime_goodnight_calls_real_sticker_store_signature(
    tmp_path: Path,
) -> None:
    """Exercise real StickerStore.has_enabled_stickers (no mock) during goodnight."""
    now_box = [int(datetime(2026, 4, 20, 3, 40, 0, tzinfo=TZ).timestamp())]
    now = int(datetime(2026, 4, 20, 3, 43, 0, tzinfo=TZ).timestamp())
    cfg = _make_goodnight_config(tmp_path, stickers_enabled=True)
    llm = _FakeLLM()
    bot = SpectraBot(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        wall_clock_fn=lambda: float(now_box[0]),
    )
    await bot.start()
    try:
        assert bot._db is not None and bot._message_store is not None
        assert isinstance(bot._sticker_store, StickerStore)
        adapter = _FakeAdapter(
            cfg,
            bot._message_store,
            on_message=bot._handle_inbound_message,
            wall_clock_fn=lambda: float(now_box[0]),
        )
        bot._adapter = adapter

        # Seed dual activity in two active groups: 10001 (has sticker) and 20002 (none).
        for gid in ("10001", "20002"):
            await bot._message_store.append_message(
                group_id=gid,
                user_id=f"u-{gid}",
                sender_name="群友",
                role="user",
                content="还没睡",
                created_at=now - 300,
            )
            await bot._message_store.append_message(
                group_id=gid,
                user_id="bot",
                sender_name="小鲸鱼",
                role="assistant",
                content="我也快睡了",
                created_at=now - 180,
            )

        # Add one group-scoped sticker only for group 10001.
        rec, status = await bot._sticker_store.add_sticker_bytes(
            _PNG_1X1,
            description="晚安困困",
            emotion_tags=["晚安"],
            category="sleep",
            scope="group:10001",
            use_vlm=False,
        )
        assert status == "added" and rec is not None

        # Must not raise TypeError: missing required keyword-only argument 'user_id'.
        now_box[0] = now
        report = await bot.run_bedtime_goodnight_once(now_ts=now)
        assert report is not None
        assert set(report.sent_groups) == {"10001", "20002"}
        assert len(llm.calls) == 2

        # Group 10001 gets sticker usage prompt injected; group 20002 does not.
        by_group = {
            call["session_key"]: call["messages"][0]["content"] for call in llm.calls
        }
        assert DEFAULT_STICKER_USAGE_PROMPT in by_group["group:10001"]
        assert DEFAULT_STICKER_USAGE_PROMPT not in by_group["group:20002"]
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_p0_2_jev_retries_connect_timeout_once_but_not_read_timeout_or_503() -> (
    None
):
    """Jev retries ConnectTimeout once, fails open immediately on ReadTimeout/503."""
    cfg = JevConfig(
        enabled=True,
        api_key="sk-jev-test",
        base_url="https://openrouter.ai/api/alpha/decisions",
        model="typesafe/jev-1.14",
        timeout_sec=3.0,
    )

    # 1. ConnectTimeout on attempt 1 -> recovers on attempt 2.
    connect_attempts = 0

    def _connect_then_ok(req: httpx.Request) -> httpx.Response:
        nonlocal connect_attempts
        connect_attempts += 1
        if connect_attempts == 1:
            raise httpx.ConnectTimeout("connect timed out", request=req)
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14-20261014",
                "answers": {
                    "still_fits": {"noul": 0.9},
                    "meaningful": {"noul": 0.85},
                },
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_connect_then_ok)
    ) as http:
        client = JevClient(cfg, http_client=http)
        res = await client.evaluate_post_draft(
            bot_name="小鲸鱼",
            original_batch=["测试消息"],
            draft_reply="正常回复",
            new_messages=["补充一句"],
        )
        assert connect_attempts == 2
        assert not res.degraded
        assert res.still_fits is True and res.meaningful is True

    # 2. ReadTimeout -> no retry (1 attempt), fail open.
    read_attempts = 0

    def _read_timeout(req: httpx.Request) -> httpx.Response:
        nonlocal read_attempts
        read_attempts += 1
        raise httpx.ReadTimeout("read timed out", request=req)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_read_timeout)) as http:
        client = JevClient(cfg, http_client=http)
        res = await client.evaluate_post_draft(
            bot_name="小鲸鱼",
            original_batch=["测试消息"],
            draft_reply="正常回复",
            new_messages=["补充一句"],
        )
        assert read_attempts == 1
        assert res.degraded is True
        assert res.still_fits is True and res.meaningful is True

    # 3. HTTP 503 -> no retry (1 attempt), fail open.
    http_attempts = 0

    def _http_503(_req: httpx.Request) -> httpx.Response:
        nonlocal http_attempts
        http_attempts += 1
        return httpx.Response(503, text="service unavailable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_http_503)) as http:
        client = JevClient(cfg, http_client=http)
        res = await client.evaluate_post_draft(
            bot_name="小鲸鱼",
            original_batch=["测试消息"],
            draft_reply="正常回复",
            new_messages=["补充一句"],
        )
        assert http_attempts == 1
        assert res.degraded is True


@pytest.mark.asyncio
async def test_p0_3_director_vision_defaults_and_unassigned_window_bounds(
    tmp_path: Path,
) -> None:
    """Director & Vision default reasoning_effort='none', schema forbids stale none,
    and TopicStore.list_unassigned_messages respects min_group_seq & since_ts.
    """
    assert DirectorConfig().reasoning_effort == "none"
    assert VisionConfig().reasoning_effort == "none"

    prompt = build_director_system_prompt()
    assert (
        '严禁对 `unassigned_msg_ids` 中的历史未归类消息输出 `topic_op="none"`' in prompt
    )

    async with Database(tmp_path / "topics.db") as db:
        msg_store = MessageStore(db)
        topic_store = TopicStore(db)
        await msg_store.init()
        await topic_store.init()

        now = 1_700_000_000
        # Ancient message (>1h old, old seq)
        m_old_time = await msg_store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="甲",
            role="user",
            content="三小时前的表情包",
            created_at=now - 10_800,
        )
        # Recent in time but far behind in group_seq
        m_old_seq = await msg_store.append_message(
            group_id="100",
            user_id="u2",
            sender_name="乙",
            role="user",
            content="80条前的散消息",
            created_at=now - 600,
        )
        # Fresh message within both seq and age windows
        m_fresh = await msg_store.append_message(
            group_id="100",
            user_id="u3",
            sender_name="丙",
            role="user",
            content="刚刚发的新消息",
            created_at=now - 60,
        )
        await db.execute(
            "UPDATE messages SET group_seq = 10 WHERE id = ?", (m_old_time,)
        )
        await db.execute(
            "UPDATE messages SET group_seq = 20 WHERE id = ?", (m_old_seq,)
        )
        await db.execute("UPDATE messages SET group_seq = 95 WHERE id = ?", (m_fresh,))

        unbounded = await topic_store.list_unassigned_messages("100", limit=15)
        assert [m.id for m in unbounded] == [m_old_time, m_old_seq, m_fresh]

        bounded = await topic_store.list_unassigned_messages(
            "100",
            limit=15,
            min_group_seq=50,
            since_ts=now - 3600,
        )
        assert [m.id for m in bounded] == [m_fresh]
