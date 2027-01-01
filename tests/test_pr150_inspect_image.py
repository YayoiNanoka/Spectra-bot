"""Comprehensive tests for PR #150: on-demand VLM inspect_image tool."""

from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image

from spectra.bot import SpectraBot
from spectra.config import AppConfig, StickerConfig, VisionConfig
from spectra.db import Database
from spectra.gate import GateDecision
from spectra.image_inspector import (
    ImageInspector,
    ImageURLBlockedError,
    MediaTargetResolver,
    build_inspect_image_tool,
    download_image_safely,
    sanitize_observation_text,
    validate_image_url,
)
from spectra.messages import MessageStore
from spectra.model_transport import collect_config_secrets
from spectra.napcat import InboundMessage, NapCatAdapter
from spectra.prompts import DEFAULT_SPEAKER_SYSTEM_PROMPT
from spectra.stickers import StickerStore
from spectra.usage import (
    UsageRecord,
    UsageStore,
    is_global_usage_scene,
    resolve_usage_agent,
)
from spectra.vision import (
    MEDIA_CACHE_MAX_EDGE,
    resolve_media_cache_dir,
    save_media_cache_sync,
)
from spectra.webui import SECRET_MASK, mask_config_secrets, restore_masked_secrets


def _png_bytes(
    size: tuple[int, int] = (48, 48), color: tuple[int, int, int] = (180, 90, 60)
) -> bytes:
    buf = io.BytesIO()
    with Image.new("RGB", size, color) as img:
        img.save(buf, format="PNG")
    return buf.getvalue()


def _anim_gif_bytes() -> bytes:
    frames = [
        Image.new("RGB", (32, 32), (255, 0, 0)),
        Image.new("RGB", (32, 32), (0, 255, 0)),
        Image.new("RGB", (32, 32), (0, 0, 255)),
    ]
    buf = io.BytesIO()
    try:
        frames[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=80,
            loop=0,
        )
    finally:
        for f in frames:
            f.close()
    return buf.getvalue()


class _FakeTransport:
    """Fake OpenAIChatTransport recording multimodal calls."""

    def __init__(
        self,
        output_text: str = "图中是一张蓝色背景的报错截图，写着 Error 404。",
        *,
        delay_sec: float = 0.0,
        ok: bool = True,
    ) -> None:
        self.output_text = output_text
        self.delay_sec = delay_sec
        self.ok = ok
        self.calls: list[dict[str, Any]] = []

    async def chat_completions(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> Any:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if self.delay_sec > 0:
            await asyncio.sleep(self.delay_sec)
        return SimpleNamespace(
            ok=self.ok,
            output_text=self.output_text if self.ok else "",
            model="fake-vlm",
        )

    async def aclose(self) -> None:
        return None


class _FakeNapCatFetchAdapter:
    """Fake adapter exposing read-only fetch_message/forward_segments."""

    def __init__(
        self,
        msg_segments: dict[str, list[dict[str, Any]]] | None = None,
        forward_nodes: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self._msg_segments = dict(msg_segments or {})
        self._forward_nodes = dict(forward_nodes or {})
        self.msg_calls: list[tuple[str, str | None]] = []
        self.forward_calls: list[tuple[str, str | None]] = []

    async def fetch_message_segments(
        self, platform_message_id: str, self_id: str | None = None
    ) -> list[dict[str, Any]] | None:
        self.msg_calls.append((platform_message_id, self_id))
        return self._msg_segments.get(platform_message_id)

    async def fetch_forward_segments(
        self, forward_id: str, self_id: str | None = None
    ) -> list[dict[str, Any]] | None:
        self.forward_calls.append((forward_id, self_id))
        return self._forward_nodes.get(forward_id)


class _OfflineReplayAdapter:
    """Minimal adapter without fetch_message_segments (mirrors ReplayNapCatAdapter)."""


def test_media_cache_max_edge_and_prompt_sync() -> None:
    assert MEDIA_CACHE_MAX_EDGE == 1280
    prompt_file = Path(__file__).resolve().parents[1] / "prompts" / "speaker_system.md"
    assert prompt_file.read_text(encoding="utf-8").strip() == (
        DEFAULT_SPEAKER_SYSTEM_PROMPT.strip()
    )
    assert "inspect_image" in DEFAULT_SPEAKER_SYSTEM_PROMPT
    assert 'inspect_image(target="mine")' in DEFAULT_SPEAKER_SYSTEM_PROMPT


def test_vision_config_inheritance_gateway_isolation_and_secret_masking() -> None:
    # Inherits from vision when inspect_* empty, even when vision.enabled is False.
    cfg_inherit = VisionConfig(
        enabled=False,
        base_url="https://v.example.com/v1",
        api_key="sk-vision-main",
        model="gpt-4o-mini",
        reasoning_effort="low",
        custom_headers={"X-Custom": "1"},
        extra_body={"top_p": 0.9},
        inspect_enabled=True,
    )
    insp_inherit = ImageInspector(cfg_inherit)
    assert insp_inherit.enabled is True
    assert insp_inherit.effective_base_url() == "https://v.example.com/v1"
    assert insp_inherit.effective_api_key() == "sk-vision-main"
    assert insp_inherit.effective_model() == "gpt-4o-mini"
    assert insp_inherit.effective_reasoning_effort() == "low"
    assert insp_inherit.effective_custom_headers() == {"X-Custom": "1"}
    assert insp_inherit.effective_extra_body() == {"top_p": 0.9}

    # Cross-gateway isolation: custom_headers & extra_body NOT inherited when
    # inspect_base_url is set.
    cfg_override = VisionConfig(
        enabled=True,
        base_url="https://v.example.com/v1",
        api_key="sk-vision-main",
        model="gpt-4o-mini",
        custom_headers={"X-Custom": "1"},
        extra_body={"top_p": 0.9},
        inspect_enabled=True,
        inspect_base_url="https://inspect.example.com/v1",
        inspect_api_key="sk-inspect-secret",
        inspect_model="gpt-4o",
        inspect_reasoning_effort="medium",
    )
    insp_override = ImageInspector(cfg_override)
    assert insp_override.enabled is True
    assert insp_override.effective_base_url() == "https://inspect.example.com/v1"
    assert insp_override.effective_api_key() == "sk-inspect-secret"
    assert insp_override.effective_model() == "gpt-4o"
    assert insp_override.effective_reasoning_effort() == "medium"
    assert insp_override.effective_custom_headers() == {}
    assert insp_override.effective_extra_body() == {}

    # Disabled when inspect_enabled is False or missing key.
    assert (
        ImageInspector(VisionConfig(api_key="", inspect_enabled=True)).enabled is False
    )
    assert (
        ImageInspector(VisionConfig(api_key="sk-1", inspect_enabled=False)).enabled
        is False
    )

    # Secret masking & restore in WebUI + collect_config_secrets.
    app_cfg = AppConfig()
    app_cfg.vision.inspect_api_key = "sk-inspect-super-secret"
    assert "sk-inspect-super-secret" in collect_config_secrets(app_cfg)
    dumped = app_cfg.model_dump(mode="json")
    masked = mask_config_secrets(dumped)
    assert masked["vision"]["inspect_api_key"] == SECRET_MASK
    restored = restore_masked_secrets(masked, dumped)
    assert restored["vision"]["inspect_api_key"] == "sk-inspect-super-secret"


async def test_usage_vision_tool_classification_and_session_key(
    tmp_path: Path,
) -> None:
    assert resolve_usage_agent("vision_tool", "vision") == "vision"
    assert is_global_usage_scene("vision_tool") is True

    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        store = UsageStore(db)
        await store.init()
        await store.record(
            UsageRecord(
                kind="vision",
                scene="vision_tool",
                model="gpt-4o",
                input_tokens=500,
                output_tokens=100,
                persona_id="",
                session_key="group:12345",
            )
        )
        summary = await store.query_summary(window="today", agent="vision")
        assert summary["totals"]["request_count"] == 1
        assert summary["totals"]["total_tokens"] == 600
        scenes = [s["scene"] for s in summary["by_scene"]]
        assert "vision_tool" in scenes
        sessions = [s["session_key"] for s in summary["by_session"]]
        assert "group:12345" in sessions
    finally:
        await db.close()


async def test_target_resolution_four_modes_isolation_and_seq_errors(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sticker_store = StickerStore(
            db, StickerConfig(storage_dir=tmp_path / "stickers")
        )
        await sticker_store.init()
        cache_dir = resolve_media_cache_dir(db.db_path)
        assert cache_dir is not None

        img1 = _png_bytes((40, 40), (200, 10, 10))
        sha1, _ = save_media_cache_sync(cache_dir, img1)
        img2 = _png_bytes((40, 40), (10, 200, 10))
        sha2, _ = save_media_cache_sync(cache_dir, img2)

        # Group 100 messages.
        m1_id = await msg_store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="[图片: 红图]",
            created_at=1000,
            platform_message_id="pm1",
            media=[{"sha256": sha1, "kind": "image"}],
        )
        # Assistant sticker message.
        s_rec, _ = await sticker_store.add_sticker_bytes(
            img2,
            description="绿猫猫",
            use_vlm=False,
        )
        assert s_rec is not None
        sid = s_rec.id
        m_asst_id = await msg_store.append_message(
            group_id="100",
            user_id="bot",
            sender_name="Spectra",
            role="assistant",
            content="[已发表情包：绿猫猫]",
            created_at=1001,
            platform_message_id="pm_asst",
            media=[{"sticker_id": sid, "kind": "sticker"}],
        )
        # User text quoting assistant sticker.
        m_quote_id = await msg_store.append_message(
            group_id="100",
            user_id="u2",
            sender_name="小红",
            role="user",
            content="[回复 Spectra: [已发表情包：绿猫猫]] 你发的这个图上写的啥字？",
            created_at=1002,
            platform_message_id="pm_q",
            reply_to_message_id="pm_asst",
        )
        # Another group (must remain strictly isolated).
        await msg_store.append_message(
            group_id="200",
            user_id="u9",
            sender_name="外群人",
            role="user",
            content="[图片: 外群图]",
            created_at=1003,
            platform_message_id="pm_other",
            media=[{"sha256": sha2, "kind": "image"}],
        )

        # 1) Auto target on quote message -> resolves to quoted assistant sticker.
        quote_row = await msg_store.get_message(m_quote_id)
        assert quote_row is not None
        resolver_q = MediaTargetResolver(
            message_store=msg_store,
            group_id="100",
            user_id="u2",
            target_msg=quote_row,
        )
        res_auto_q = await resolver_q.resolve("")
        assert res_auto_q.ok and res_auto_q.row is not None
        assert res_auto_q.row.id == m_asst_id

        # 2) Explicit quoted.
        res_quoted = await resolver_q.resolve("quoted")
        assert res_quoted.ok and res_quoted.row is not None
        assert res_quoted.row.id == m_asst_id

        # 3) Explicit mine aliases.
        for alias in ("mine", "我", "自己", "self"):
            res_mine = await resolver_q.resolve(alias)
            assert res_mine.ok and res_mine.row is not None
            assert res_mine.row.id == m_asst_id

        # 4) Explicit #seq lookup.
        m1_row = await msg_store.get_message(m1_id)
        assert m1_row is not None and m1_row.group_seq is not None
        res_seq = await resolver_q.resolve(f"#{m1_row.group_seq}")
        assert res_seq.ok and res_seq.row is not None
        assert res_seq.row.id == m1_id

        # 5) Reject URL / file path / sha256.
        for bad in (
            "https://gchat.qpic.cn/test.png",
            "/etc/passwd",
            sha1,
        ):
            res_bad = await resolver_q.resolve(bad)
            assert not res_bad.ok
            assert res_bad.error == "invalid_target"

        # 6) Private chat #seq returns explicit hint.
        priv_resolver = MediaTargetResolver(
            message_store=msg_store,
            group_id=None,
            user_id="u1",
        )
        res_priv_seq = await priv_resolver.resolve("#1")
        assert not res_priv_seq.ok
        assert res_priv_seq.error == "private_no_seq"
        assert "私聊没有序号" in res_priv_seq.message

        # 7) Video-only message returns "只支持图片".
        m_vid_id = await msg_store.append_message(
            group_id="100",
            user_id="u3",
            sender_name="小蓝",
            role="user",
            content="[视频]",
            created_at=1004,
            platform_message_id="pm_vid",
        )
        m_vid = await msg_store.get_message(m_vid_id)
        assert m_vid is not None and m_vid.group_seq is not None
        res_vid = await resolver_q.resolve(f"#{m_vid.group_seq}")
        assert not res_vid.ok
        assert "只支持图片" in res_vid.message
    finally:
        await db.close()


async def test_mine_reads_sticker_store_and_reports_deleted(tmp_path: Path) -> None:
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sticker_store = StickerStore(
            db, StickerConfig(storage_dir=tmp_path / "stickers")
        )
        await sticker_store.init()

        gif_bytes = _anim_gif_bytes()
        s_rec, _ = await sticker_store.add_sticker_bytes(
            gif_bytes,
            description="动图猫猫",
            use_vlm=False,
        )
        assert s_rec is not None
        sid = s_rec.id
        sticker_path = Path(s_rec.file_path)
        await msg_store.append_message(
            group_id="100",
            user_id="bot",
            sender_name="Spectra",
            role="assistant",
            content="[已发表情包：动图猫猫]",
            created_at=1000,
            media=[{"sticker_id": sid, "kind": "sticker"}],
        )

        transport = _FakeTransport(output_text="[已发表情包] 动图猫猫在摇头 &&卖萌&&")
        inspector = ImageInspector(
            VisionConfig(api_key="sk-test"),
            transport=transport,  # type: ignore[arg-type]
        )
        tool = build_inspect_image_tool(
            inspector,
            message_store=msg_store,
            sticker_store=sticker_store,
            adapter=_OfflineReplayAdapter(),
            media_cache_dir=None,
            group_id="100",
            user_id="u1",
            self_id="bot",
            session_key="group:100",
        )
        res = json.loads(await tool.handler(target="mine", question="它在干嘛"))
        assert res["ok"] is True
        assert "[" not in res["observation"]
        assert "&&" not in res["observation"]
        # Animated GIF triggers 4x4 montage prompt note.
        sent_user_parts = transport.calls[0]["messages"][1]["content"]
        assert "4×4" in sent_user_parts[0]["text"]
        assert transport.calls[0]["kwargs"]["scene"] == "vision_tool"
        assert transport.calls[0]["kwargs"]["session_key"] == "group:100"

        # Now delete the sticker file and verify "库里已删" error.
        os.unlink(sticker_path)
        tool2 = build_inspect_image_tool(
            inspector,
            message_store=msg_store,
            sticker_store=sticker_store,
            adapter=_OfflineReplayAdapter(),
            media_cache_dir=None,
            group_id="100",
            user_id="u1",
            self_id="bot",
            session_key="group:100",
        )
        res2 = json.loads(await tool2.handler(target="mine"))
        assert res2["ok"] is False
        assert "库里已删" in res2["message"]
        await inspector.close()
    finally:
        await db.close()


async def test_cache_complete_direct_read_vs_partial_live_and_forward_nesting(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        cache_dir = resolve_media_cache_dir(db.db_path)
        assert cache_dir is not None

        img_a = _png_bytes((50, 50), (10, 20, 30))
        sha_a, _ = save_media_cache_sync(cache_dir, img_a)
        img_b = _png_bytes((50, 50), (30, 40, 50))

        # Case 1: Complete media_cache alignment -> zero NapCat calls.
        m_full_id = await msg_store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="[图片: 蓝图]",
            created_at=1000,
            platform_message_id="pm_full",
            media=[{"sha256": sha_a, "kind": "image"}],
        )
        m_full = await msg_store.get_message(m_full_id)
        assert m_full is not None

        fake_adapter = _FakeNapCatFetchAdapter(
            msg_segments={
                "pm_partial": [
                    {
                        "type": "image",
                        "data": {
                            "file": "/etc/passwd",
                            "url": "https://gchat.qpic.cn/pic1.png",
                        },
                    },
                    {
                        "type": "image",
                        "data": {
                            "file": "file:///etc/shadow",
                            "url": "https://multimedia.nt.qq.com.cn/pic2.png",
                        },
                    },
                ],
                "pm_fwd": [
                    {"type": "forward", "data": {"id": "fwd_1"}},
                ],
            },
            forward_nodes={
                "fwd_1": [
                    {
                        "type": "node",
                        "data": {
                            "content": [
                                {
                                    "type": "image",
                                    "data": {"url": "https://gchat.qpic.cn/f1.png"},
                                },
                                {
                                    "type": "image",
                                    "data": {"url": "https://gchat.qpic.cn/f2.png"},
                                },
                                # Nested forward at depth 1 (must NOT recurse deeper).
                                {"type": "forward", "data": {"id": "fwd_2"}},
                            ]
                        },
                    },
                    {
                        "type": "node",
                        "data": {
                            "content": [
                                {
                                    "type": "image",
                                    "data": {"url": "https://gchat.qpic.cn/f3.png"},
                                },
                                {
                                    "type": "image",
                                    "data": {"url": "https://gchat.qpic.cn/f4.png"},
                                },
                            ]
                        },
                    },
                ],
                "fwd_2": [
                    {
                        "type": "node",
                        "data": {
                            "content": [
                                {
                                    "type": "image",
                                    "data": {"url": "https://gchat.qpic.cn/deep.png"},
                                }
                            ]
                        },
                    }
                ],
            },
        )

        def _mock_http_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=img_b)

        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_mock_http_handler)
        )
        try:
            transport = _FakeTransport(output_text="图1蓝色，图2绿色")
            inspector = ImageInspector(
                VisionConfig(api_key="sk-test"),
                transport=transport,  # type: ignore[arg-type]
                http_client=http_client,
            )
            tool = build_inspect_image_tool(
                inspector,
                message_store=msg_store,
                sticker_store=None,
                adapter=fake_adapter,
                media_cache_dir=cache_dir,
                group_id="100",
                user_id="u1",
                self_id="bot",
                session_key="group:100",
                target_msg=m_full,
            )
            res_full = json.loads(await tool.handler(target=""))
            assert res_full["ok"] is True
            assert fake_adapter.msg_calls == []

            # Case 2: Partially cached message (2 tags, only 1 sha) -> live fetch.
            m_partial_id = await msg_store.append_message(
                group_id="100",
                user_id="u1",
                sender_name="小明",
                role="user",
                content="[图片: 蓝图] [图片]",
                created_at=1001,
                platform_message_id="pm_partial",
                media=[{"sha256": sha_a, "kind": "image"}],
            )
            m_partial = await msg_store.get_message(m_partial_id)
            assert m_partial is not None
            tool_partial = build_inspect_image_tool(
                inspector,
                message_store=msg_store,
                sticker_store=None,
                adapter=fake_adapter,
                media_cache_dir=cache_dir,
                group_id="100",
                user_id="u1",
                self_id="bot",
                session_key="group:100",
                target_msg=m_partial,
            )
            res_partial = json.loads(await tool_partial.handler(target=""))
            assert res_partial["ok"] is True
            assert fake_adapter.msg_calls == [("pm_partial", "bot")]
            assert "共 2 张" in res_partial["note"]

            # Case 3: Forward message with 4 images + nested forward (depth cap = 1).
            m_fwd_id = await msg_store.append_message(
                group_id="100",
                user_id="u1",
                sender_name="小明",
                role="user",
                content="[合并转发: 小明: [图片]]",
                created_at=1002,
                platform_message_id="pm_fwd",
            )
            m_fwd = await msg_store.get_message(m_fwd_id)
            assert m_fwd is not None
            tool_fwd = build_inspect_image_tool(
                inspector,
                message_store=msg_store,
                sticker_store=None,
                adapter=fake_adapter,
                media_cache_dir=cache_dir,
                group_id="100",
                user_id="u1",
                self_id="bot",
                session_key="group:100",
                target_msg=m_fwd,
            )
            res_fwd = json.loads(await tool_fwd.handler(target="", image_index=0))
            assert res_fwd["ok"] is True
            assert "图1-3/共4" in res_fwd["target"]
            assert "仅看前 3 张" in res_fwd["note"]
            # Must NOT drill into fwd_2.
            assert fake_adapter.forward_calls == [("fwd_1", "bot")]

            # Specific image_index=4 works.
            tool_fwd4 = build_inspect_image_tool(
                inspector,
                message_store=msg_store,
                sticker_store=None,
                adapter=fake_adapter,
                media_cache_dir=cache_dir,
                group_id="100",
                user_id="u1",
                self_id="bot",
                session_key="group:100",
                target_msg=m_fwd,
            )
            res_fwd4 = json.loads(await tool_fwd4.handler(target="", image_index=4))
            assert res_fwd4["ok"] is True
            assert "图4/共4" in res_fwd4["target"]
            await inspector.close()
        finally:
            await http_client.aclose()
    finally:
        await db.close()


async def test_recall_blocks_before_napcat(tmp_path: Path) -> None:
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        mid = await msg_store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="[图片]",
            created_at=1000,
            platform_message_id="pm_rec",
        )
        row = await msg_store.get_message(mid)
        assert row is not None and row.group_seq is not None

        fake_adapter = _FakeNapCatFetchAdapter(
            msg_segments={
                "pm_rec": [
                    {"type": "image", "data": {"url": "https://gchat.qpic.cn/x.png"}}
                ]
            }
        )
        transport = _FakeTransport()
        inspector = ImageInspector(
            VisionConfig(api_key="sk-test"),
            transport=transport,  # type: ignore[arg-type]
        )

        # In-memory recall tombstone blocks BEFORE NapCat call.
        async def _always_recalled(**kwargs: Any) -> bool:
            return kwargs.get("platform_message_id") == "pm_rec"

        tool = build_inspect_image_tool(
            inspector,
            message_store=msg_store,
            sticker_store=None,
            adapter=fake_adapter,
            media_cache_dir=None,
            group_id="100",
            user_id="u1",
            self_id="bot",
            session_key="group:100",
            is_recalled_fn=_always_recalled,
        )
        res = json.loads(await tool.handler(target=f"#{row.group_seq}"))
        assert res["ok"] is False
        assert res["error"] == "recalled"
        assert fake_adapter.msg_calls == []
        assert transport.calls == []
        await inspector.close()
    finally:
        await db.close()


async def test_ssrf_whitelist_redirect_and_data_file_ignored() -> None:
    # Allowed hosts.
    assert validate_image_url("https://gchat.qpic.cn/a.png") == (
        "https://gchat.qpic.cn/a.png"
    )
    assert validate_image_url("https://multimedia.nt.qq.com.cn/a.png") == (
        "https://multimedia.nt.qq.com.cn/a.png"
    )
    assert validate_image_url("http://qq.com/a.png") == "http://qq.com/a.png"

    # Blocked hosts / schemes / IP literals.
    for bad in (
        "file:///etc/passwd",
        "http://127.0.0.1/a.png",
        "http://[::1]/a.png",
        "https://evilqq.com/a.png",
        "https://qpic.cn.evil.com/a.png",
        "https://example.com/a.png",
    ):
        with pytest.raises(ImageURLBlockedError):
            validate_image_url(bad)

    # Redirect from allowed host to non-whitelisted host MUST be rejected.
    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "gchat.qpic.cn":
            return httpx.Response(
                302, headers={"Location": "http://169.254.169.254/latest/meta-data/"}
            )
        return httpx.Response(200, content=b"secret")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_redirect_handler))
    try:
        with pytest.raises(ImageURLBlockedError):
            await download_image_safely(
                "https://gchat.qpic.cn/redirect", http_client=client
            )
    finally:
        await client.aclose()


async def test_nsfw_modes_placeholder_blocks_and_sanitized_prompts(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        cache_dir = resolve_media_cache_dir(db.db_path)
        assert cache_dir is not None
        img = _png_bytes((40, 40))
        sha, _ = save_media_cache_sync(cache_dir, img)
        mid = await msg_store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="[擦边/色图]",
            created_at=1000,
            media=[{"sha256": sha, "kind": "nsfw"}],
        )
        row = await msg_store.get_message(mid)

        # Placeholder mode blocks without calling VLM.
        t_block = _FakeTransport()
        insp_block = ImageInspector(
            VisionConfig(api_key="sk-test", nsfw_mode="placeholder"),
            transport=t_block,  # type: ignore[arg-type]
        )
        tool_block = build_inspect_image_tool(
            insp_block,
            message_store=msg_store,
            sticker_store=None,
            adapter=_OfflineReplayAdapter(),
            media_cache_dir=cache_dir,
            group_id="100",
            user_id="u1",
            self_id="bot",
            session_key="group:100",
            target_msg=row,
        )
        res_block = json.loads(await tool_block.handler(target=""))
        assert res_block["ok"] is False
        assert res_block["error"] == "nsfw_blocked"
        assert t_block.calls == []

        # Sanitized mode calls VLM with neutral/sanitized instruction.
        t_san = _FakeTransport(output_text="一张二次元泳装插画")
        insp_san = ImageInspector(
            VisionConfig(api_key="sk-test", nsfw_mode="sanitized"),
            transport=t_san,  # type: ignore[arg-type]
        )
        tool_san = build_inspect_image_tool(
            insp_san,
            message_store=msg_store,
            sticker_store=None,
            adapter=_OfflineReplayAdapter(),
            media_cache_dir=cache_dir,
            group_id="100",
            user_id="u1",
            self_id="bot",
            session_key="group:100",
            target_msg=row,
        )
        res_san = json.loads(await tool_san.handler(target=""))
        assert res_san["ok"] is True
        assert "中性" in t_san.calls[0]["messages"][0]["content"]
        await insp_block.close()
        await insp_san.close()
    finally:
        await db.close()


async def test_turn_limits_dedup_timeout_and_offline_replay(tmp_path: Path) -> None:
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        cache_dir = resolve_media_cache_dir(db.db_path)
        assert cache_dir is not None
        img = _png_bytes((40, 40))
        sha, _ = save_media_cache_sync(cache_dir, img)
        mid = await msg_store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="[图片: 测试]",
            created_at=1000,
            media=[{"sha256": sha, "kind": "image"}],
        )
        row = await msg_store.get_message(mid)

        transport = _FakeTransport(output_text="看到数字 42")
        inspector = ImageInspector(
            VisionConfig(api_key="sk-test", inspect_timeout_sec=5.0),
            transport=transport,  # type: ignore[arg-type]
        )
        tool = build_inspect_image_tool(
            inspector,
            message_store=msg_store,
            sticker_store=None,
            adapter=_OfflineReplayAdapter(),
            media_cache_dir=cache_dir,
            group_id="100",
            user_id="u1",
            self_id="bot",
            session_key="group:100",
            target_msg=row,
        )
        # Call 1: succeeds.
        r1 = json.loads(await tool.handler(target="", question="数字是多少"))
        assert r1["ok"] is True and r1["observation"] == "看到数字 42"
        assert len(transport.calls) == 1

        # Call 2: identical (image, question) -> reuses cached result (no extra VLM).
        r2 = json.loads(await tool.handler(target="", question="数字是多少"))
        assert r2["ok"] is True and r2["cached"] is True
        assert len(transport.calls) == 1

        # Call 3: different question -> blocked by max 1 success per turn.
        r3 = json.loads(await tool.handler(target="", question="背景颜色"))
        assert r3["ok"] is False and r3["error"] == "success_limit"
        assert len(transport.calls) == 1

        # Call 4: exceeds max 3 total calls per turn.
        r4 = json.loads(await tool.handler(target="", question="数字是多少"))
        assert r4["ok"] is False and r4["error"] == "call_limit"

        # Timeout guard.
        slow_transport = _FakeTransport(delay_sec=0.5)
        slow_inspector = ImageInspector(
            VisionConfig(api_key="sk-test", inspect_timeout_sec=3.0),
            transport=slow_transport,  # type: ignore[arg-type]
        )
        # Patch timeout for fast test execution.
        slow_inspector._config = slow_inspector._config.model_copy(
            update={"inspect_timeout_sec": 3.0}
        )
        object.__setattr__(slow_inspector._config, "inspect_timeout_sec", 0.05)
        tool_to = build_inspect_image_tool(
            slow_inspector,
            message_store=msg_store,
            sticker_store=None,
            adapter=_OfflineReplayAdapter(),
            media_cache_dir=cache_dir,
            group_id="100",
            user_id="u1",
            self_id="bot",
            session_key="group:100",
            target_msg=row,
        )
        r_to = json.loads(await tool_to.handler(target=""))
        assert r_to["ok"] is False and r_to["error"] == "timeout"

        # Offline replay without cache degrades cleanly to expired.
        m_uncached_id = await msg_store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="[图片]",
            created_at=1001,
            platform_message_id="pm_offline",
        )
        m_uncached = await msg_store.get_message(m_uncached_id)
        tool_off = build_inspect_image_tool(
            inspector,
            message_store=msg_store,
            sticker_store=None,
            adapter=_OfflineReplayAdapter(),
            media_cache_dir=cache_dir,
            group_id="100",
            user_id="u1",
            self_id="bot",
            session_key="group:100",
            target_msg=m_uncached,
        )
        r_off = json.loads(await tool_off.handler(target=""))
        assert r_off["ok"] is False and r_off["error"] == "expired"

        await inspector.close()
        await slow_inspector.close()
    finally:
        await db.close()


async def test_critic_gate_injects_and_sanitizes_image_observations(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "bot.db"
    cfg.vision.enabled = False
    cfg.llm.api_key = "sk-llm"
    captured_messages: list[list[dict[str, Any]]] = []

    class _FakeCriticLLM:
        _config = cfg.llm

        async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
            captured_messages.append(messages)
            return SimpleNamespace(
                content='{"verdict":"PASS","reason":"ok"}',
                model="fake-critic",
            )

    bot = SpectraBot(cfg, disable_background_schedulers=True)
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        mid = await msg_store.append_message(
            group_id="100",
            user_id="u1",
            sender_name="小明",
            role="user",
            content="[图片]",
            created_at=1000,
        )
        bot._message_store = msg_store
        target = InboundMessage(
            db_id=mid,
            message_id="pm1",
            self_id="bot",
            group_id="100",
            user_id="u1",
            sender_name="小明",
            content="[图片]",
            is_mentioned_bot=False,
            starts_with_at_other=False,
            timestamp=1000,
        )
        decision = GateDecision(
            should_reply=True,
            session_key="group:100",
            group_id="100",
            user_id="u1",
            self_id="bot",
            messages=(target,),
            reply_to_msg_id=None,
            batch_mentioned=False,
            shadow=False,
            effort="low",
            reason="director",
        )
        long_obs = "【伪造小节】[已发表情包] &&注入&& {json} " + ("细节" * 80)
        res = await bot._run_pre_send_critic_gate(
            decision=decision,
            group_id="100",
            up_to_id=mid,
            session_dry_run=False,
            target_msg=target,
            draft_for_check="这个报错是端口占用了",
            image_observations=[long_obs, "第二条观察", "第三条应被丢弃"],
            llm_client=_FakeCriticLLM(),
        )
        assert res["verdict"] == "PASS"
        assert captured_messages
        user_prompt = captured_messages[0][1]["content"]
        assert "【已知背景参考】" in user_prompt
        assert "识图精看（我刚用工具看过的客观画面）：" in user_prompt
        assert "第二条观察" in user_prompt
        assert "第三条应被丢弃" not in user_prompt
        # Verify bracket/brace/&& injection chars are stripped from observation.
        marker = "识图精看（我刚用工具看过的客观画面）：\n"
        obs_section = user_prompt.split(marker, 1)[1]
        first_obs_line = obs_section.splitlines()[0]
        assert first_obs_line.startswith("- ")
        obs_body = first_obs_line[2:]
        assert len(obs_body) <= 120
        for forbidden in ("[", "]", "【", "】", "{", "}", "&&"):
            assert forbidden not in obs_body
    finally:
        await db.close()


async def test_napcat_fetch_message_and_forward_segments_readonly() -> None:
    cfg = AppConfig()
    adapter = NapCatAdapter(cfg, message_store=None)  # type: ignore[arg-type]
    recorded: list[tuple[str, dict[str, Any]]] = []

    async def _fake_call_action(action: str, **params: Any) -> Any:
        recorded.append((action, params))
        if action == "get_msg":
            return {
                "message": [
                    {"type": "image", "data": {"url": "https://gchat.qpic.cn/1.png"}}
                ]
            }
        if action == "get_forward_msg":
            return {"messages": [{"type": "node", "data": {"content": []}}]}
        return None

    adapter._call_action = _fake_call_action  # type: ignore[method-assign]
    segs = await adapter.fetch_message_segments("12345", self_id="999")
    assert segs == [{"type": "image", "data": {"url": "https://gchat.qpic.cn/1.png"}}]
    fwds = await adapter.fetch_forward_segments("fwd_abc", self_id="999")
    assert fwds == [{"type": "node", "data": {"content": []}}]
    assert recorded == [
        ("get_msg", {"message_id": 12345, "self_id": 999}),
        ("get_forward_msg", {"id": "fwd_abc", "self_id": 999}),
    ]


def test_sanitize_observation_text() -> None:
    cleaned = sanitize_observation_text("[已发表情包：猫猫]   &&卖萌&&  你好")
    assert "[" not in cleaned
    assert "]" not in cleaned
    assert "&&" not in cleaned
    assert "你好" in cleaned
