"""Full-stack E2E tests for PR #17–#23 companion features.

Exercises all new companion subsystems wired inside :class:`spectra.bot.SpectraBot`
and :func:`spectra.webui.create_webui_app` without internal monkeypatching:

1. WebUI 4x4 animated GIF pack import (``trusted=False``), re-embedding on
   update, binary GIF fetch, inline ``&&query&&`` sticker recall + Jev
   selection, standalone sticker probability-gate bypass, and DeepSeek leak
   sanitization.
2. Bidirectional QQ poke closed-loop (reverse poke, LLM ``send_poke`` tool 1/turn
   cap, hallucinated ``[拍了拍你]`` stripping with ``[动作: 拍了拍对方]``
   persistence, mutual-poke loop guard) and group read-the-air (pure-sticker
   filter, negated refusal guard, 120s hot window, refusal cooldown, and
   sliding-window density fatigue cap).
3. ``owner_qq`` private-whitelist exemption, ``set_signature`` daily self vs
   owner quota, and proactive private check-in scheduler (quiet hours, cold
   boot, escalation to ``max_unanswered``, and inbound reply auto-reset).
4. ``04:00`` multi-session weighted diary generation -> automatic QQ signature
   sync (privacy-isolated) -> ``08:30`` owner brief -> ``read_diary`` &
   ``[近期日记印象]`` privacy firewall -> WebUI Diary API.

Only the two outermost wire edges are replaced in-memory:
- OneBot v11 RPC edge (``bot.adapter.bot.call_action``).
- HTTP transport edge (``httpx.MockTransport`` on ``LLMClient``,
  ``ImageCaptioner``, ``EmbeddingClient``, and ``JevClient``).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from helpers_director import FakeDirectorClient
from openai import AsyncOpenAI
from PIL import Image
from tenacity import wait_none

from spectra.bot import SpectraBot
from spectra.config import (
    AccessConfig,
    AppConfig,
    DatabaseConfig,
    DiaryConfig,
    EmbeddingConfig,
    GateConfig,
    JevConfig,
    LLMConfig,
    MemoryConfig,
    NapCatConfig,
    PokeConfig,
    ProactiveConfig,
    SegmentedReplyConfig,
    SessionConfig,
    SignatureConfig,
    StickerConfig,
    TraceConfig,
    VisionConfig,
    WebSearchConfig,
    WebUIConfig,
)
from spectra.db import Database
from spectra.director import DirectorDecision, DirectorResult
from spectra.embedding import EmbeddingClient
from spectra.jev import JevClient
from spectra.llm import LLMClient
from spectra.poke import (
    POKE_INBOUND_ACTION_TEXT,
    POKE_OUTBOUND_ACTION_TEXT,
    POKE_REVERSE_ACTION_TEXT,
)
from spectra.vision import ImageCaptioner
from spectra.webui import create_webui_app

BOT_SELF_ID = 99999
OWNER_UID = 88888
GROUP_ID = 80001
AZHE_UID = 10001
PASSERBY_UID = 10003
TZ = ZoneInfo("Asia/Shanghai")


def _ts(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=TZ).timestamp())


def _make_animated_gif(
    frame_colors: list[tuple[int, int, int]],
    size: tuple[int, int] = (72, 54),
) -> bytes:
    """Build a real multi-frame animated GIF in memory via Pillow."""
    frames = [Image.new("RGB", size, color) for color in frame_colors]
    try:
        buf = io.BytesIO()
        frames[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=80,
            loop=0,
        )
        return buf.getvalue()
    finally:
        for frame in frames:
            frame.close()


def _chat_completion_json(
    *,
    content: Any,
    model: str = "gpt-4o",
    finish_reason: str = "stop",
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-companion-e2e",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 20},
        },
    }


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    }


def _jev_ok(
    model: str,
    answers: dict[str, Any],
    *,
    input_tokens: int = 30,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "answers": answers,
            "usage": {"input_tokens": input_tokens},
        },
    )


def _jev_effort_default() -> dict[str, Any]:
    return {"choice": "default", "probabilities": {"default": 0.9, "high": 0.1}}


def _embedding_response(
    text: str,
    *,
    model: str = "text-embedding-3-small",
) -> dict[str, Any]:
    """Deterministic 4D embedding vector keyed on Chinese semantic cues."""
    vec = [
        1.0 if any(k in text for k in ("开心", "摇尾巴", "打招呼", "欢呼")) else 0.1,
        1.0 if any(k in text for k in ("困", "睡觉", "摸鱼", "打哈欠")) else 0.1,
        1.0 if "更新" in text else 0.2,
        0.5,
    ]
    return {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": vec}],
        "model": model,
        "usage": {"prompt_tokens": 8, "total_tokens": 8},
    }


def _make_sdk_client(
    *,
    api_key: str,
    base_url: str,
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[AsyncOpenAI, httpx.AsyncClient]:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sdk_client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        http_client=http_client,
        max_retries=0,
    )
    return sdk_client, http_client


async def _fast_sleep(delay: float) -> None:
    """Keep debounce/reply sleeps instant while long scheduler ticks stay idle."""
    if delay >= 60.0:
        await asyncio.sleep(delay)
    else:
        await asyncio.sleep(0)


class _TraceWaiter:
    """Event-driven observer wrapping ``TraceLogger.write`` for deterministic waits."""

    def __init__(self, bot: SpectraBot) -> None:
        assert bot.trace_logger is not None
        self._bot = bot
        self._real_write = bot.trace_logger.write
        self._count = 0
        self._changed = asyncio.Event()
        bot.trace_logger.write = self._wrapped_write  # type: ignore[method-assign]

    async def _wrapped_write(self, entry: Any) -> None:
        await self._real_write(entry)
        self._count += 1
        self._changed.set()

    async def wait_count(self, expected: int, *, max_wait_sec: float = 5.0) -> None:
        async with asyncio.timeout(max_wait_sec):
            while self._count < expected:
                self._changed.clear()
                await self._changed.wait()
            assert self._bot.gate is not None
            while pending := [t for t in self._bot.gate._tasks if not t.done()]:
                await asyncio.gather(*pending)


class _OneBotRpcStub:
    """In-memory OneBot v11 ``call_action`` stub recording all outbound RPCs."""

    def __init__(self) -> None:
        self._messages_by_id: dict[int, dict[str, Any]] = {}
        self._next_msg_id = 91000
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, action: str, **params: Any) -> Any:
        self.calls.append((action, params))
        if action == "get_group_member_info":
            return None
        if action == "get_msg":
            return self._messages_by_id.get(int(params["message_id"]))
        if action in {"send_group_msg", "send_private_msg"}:
            self._next_msg_id += 1
            msg_id = self._next_msg_id
            self._messages_by_id[msg_id] = {
                "message_id": msg_id,
                "user_id": BOT_SELF_ID,
                "sender": {
                    "user_id": BOT_SELF_ID,
                    "card": "Spectra",
                    "nickname": "Spectra",
                },
                "message": params.get("message", []),
            }
            return {"message_id": msg_id}
        if action in {"send_poke", "set_self_longnick"}:
            return {}
        raise AssertionError(f"Unexpected OneBot action: {action!r} ({params!r})")

    def calls_for(self, action: str) -> list[dict[str, Any]]:
        return [params for name, params in self.calls if name == action]


def _group_event(
    *,
    msg_id: int,
    user_id: int,
    sender_name: str,
    timestamp: int,
    segments: list[dict[str, Any]],
    group_id: int = GROUP_ID,
) -> dict[str, Any]:
    return {
        "post_type": "message",
        "message_type": "group",
        "self_id": BOT_SELF_ID,
        "group_id": group_id,
        "user_id": user_id,
        "message_id": msg_id,
        "time": timestamp,
        "sender": {"card": sender_name, "nickname": sender_name},
        "message": segments,
    }


def _private_event(
    *,
    msg_id: int,
    user_id: int,
    sender_name: str,
    timestamp: int,
    text: str,
) -> dict[str, Any]:
    return {
        "post_type": "message",
        "message_type": "private",
        "self_id": BOT_SELF_ID,
        "user_id": user_id,
        "message_id": msg_id,
        "time": timestamp,
        "sender": {"nickname": sender_name},
        "message": [{"type": "text", "data": {"text": text}}],
    }


def _poke_notice_event(
    *,
    user_id: int,
    target_id: int = BOT_SELF_ID,
    group_id: int | None = GROUP_ID,
    timestamp: int,
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "post_type": "notice",
        "notice_type": "notify",
        "sub_type": "poke",
        "self_id": BOT_SELF_ID,
        "user_id": user_id,
        "target_id": target_id,
        "time": timestamp,
    }
    if group_id is not None:
        ev["group_id"] = group_id
    return ev


def _extract_segments_text(segments: list[dict[str, Any]]) -> str:
    return "".join(
        str(seg.get("data", {}).get("text") or "")
        for seg in segments
        if seg.get("type") == "text"
    )


def _read_trace_entries(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _make_base_config(
    tmp_path: Path,
    *,
    access: AccessConfig | None = None,
    gate: GateConfig | None = None,
    jev: JevConfig | None = None,
    stickers: StickerConfig | None = None,
    poke: PokeConfig | None = None,
    proactive: ProactiveConfig | None = None,
    diary: DiaryConfig | None = None,
    signature: SignatureConfig | None = None,
) -> AppConfig:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    (prompts_dir / "default.md").write_text(
        "你是 Spectra，自然随和、会记住日常点滴的陪伴型好友。",
        encoding="utf-8",
    )
    return AppConfig(
        db=DatabaseConfig(path=tmp_path / "spectra_companion.db"),
        access=access or AccessConfig(),
        napcat=NapCatConfig(
            bot_name="Spectra",
            segmented_reply=SegmentedReplyConfig(enable=False),
        ),
        vision=VisionConfig(
            enabled=True,
            base_url="https://vision.example.test/v1",
            api_key="sk-vision-e2e",
            model="gpt-4o-mini-vision",
            max_size=1280,
        ),
        llm=LLMConfig(
            base_url="https://llm.example.test/v1",
            api_key="sk-llm-e2e",
            model="gpt-4o-companion",
            max_tool_steps=4,
        ),
        embedding=EmbeddingConfig(
            base_url="https://embed.example.test/v1",
            api_key="sk-embed-e2e",
            model="text-embedding-3-small",
        ),
        jev=jev
        or JevConfig(
            base_url="https://jev.example.test",
            api_key="jev-key-e2e",
            model="qwen-jev-e2e",
            reply_threshold=0.65,
        ),
        gate=gate
        or GateConfig(
            proactive_mode="on",
            private_debounce_sec=0.01,
            group_debounce_sec=0.01,
            max_batch_wait_sec=0.05,
            hot_window_sec=120.0,
            hot_window_jev_relax=0.15,
            density_limit_enabled=True,
            density_window_sec=300.0,
            density_max_replies=3,
            density_soft_ratio=0.6,
            pure_sticker_pass_prob=0.0,
            refusal_cooldown_sec=600.0,
            proactive_cooldown_sec=60.0,
        ),
        session=SessionConfig(prompts_dir=prompts_dir, timezone="Asia/Shanghai"),
        memory=MemoryConfig(enabled=False, consolidation_enabled=False),
        trace=TraceConfig(enabled=True, path=tmp_path / "traces.jsonl"),
        web_search=WebSearchConfig(enabled=False),
        stickers=stickers
        or StickerConfig(
            enabled=True,
            storage_dir=tmp_path / "stickers",
            send_probability=1.0,
            jev_select_enabled=True,
            min_similarity=0.1,
            cooldown_seconds=0,
        ),
        poke=poke
        or PokeConfig(
            enabled=True,
            reverse_poke_probability=0.25,
            llm_reply_on_poke=True,
            inbound_cooldown_sec=15.0,
            trace_ttl_sec=60.0,
            max_mutual_pokes=2,
            enable_send_poke_tool=True,
        ),
        proactive=proactive or ProactiveConfig(enabled=False, tick_interval_sec=3600.0),
        diary=diary or DiaryConfig(enabled=False, tick_interval_sec=3600.0),
        signature=signature or SignatureConfig(enabled=False),
    )


@asynccontextmanager
async def _wired_bot(
    cfg: AppConfig,
    *,
    llm_handler: Callable[[httpx.Request], httpx.Response],
    jev_handler: Callable[[httpx.Request], httpx.Response],
    vision_handler: Callable[[httpx.Request], httpx.Response] | None = None,
    embed_handler: Callable[[httpx.Request], httpx.Response] | None = None,
    director_client: Any = None,
    clock_fn: Callable[[], float],
    wall_clock_fn: Callable[[], float] | None = None,
    rand_fn: Callable[[], float] = lambda: 0.1,
) -> AsyncIterator[tuple[SpectraBot, _OneBotRpcStub, _TraceWaiter]]:
    """Start a real ``SpectraBot`` wired only at the HTTP and OneBot RPC edges."""
    cfg.director.natural_batch_debounce_sec = 0.0
    cfg.director.recall_top_k = 0
    v_handler = vision_handler or (
        lambda _: httpx.Response(200, json=_chat_completion_json(content="图"))
    )
    e_handler = embed_handler or (
        lambda req: httpx.Response(
            200,
            json=_embedding_response(
                str(json.loads(req.content.decode("utf-8")).get("input", ""))
            ),
        )
    )
    llm_sdk, llm_http = _make_sdk_client(
        api_key=cfg.llm.api_key, base_url=cfg.llm.base_url, handler=llm_handler
    )
    vision_sdk, vision_http = _make_sdk_client(
        api_key=cfg.vision.api_key, base_url=cfg.vision.base_url, handler=v_handler
    )
    embed_http = httpx.AsyncClient(transport=httpx.MockTransport(e_handler))
    jev_http = httpx.AsyncClient(transport=httpx.MockTransport(jev_handler))
    vision_dl_http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(404))
    )

    db = Database(cfg.db.path)
    captioner = ImageCaptioner(
        db,
        cfg.vision,
        openai_client=vision_sdk,
        http_client=vision_dl_http,
        retry_wait=wait_none(),
    )
    llm_client = LLMClient(cfg.llm, openai_client=llm_sdk, retry_wait=wait_none())
    embedding_client = EmbeddingClient(cfg.embedding, http_client=embed_http)
    jev_client = JevClient(cfg.jev, http_client=jev_http)
    rpc_stub = _OneBotRpcStub()

    kwargs: dict[str, Any] = {
        "db": db,
        "captioner": captioner,
        "jev_client": jev_client,
        "llm_client": llm_client,
        "director_client": (
            director_client if director_client is not None else FakeDirectorClient()
        ),
        "embedding_client": embedding_client,
        "sleep_fn": _fast_sleep,
        "clock_fn": clock_fn,
        "rand_fn": rand_fn,
    }
    if wall_clock_fn is not None:
        kwargs["wall_clock_fn"] = wall_clock_fn

    bot = SpectraBot(cfg, **kwargs)
    try:
        async with bot:
            assert bot.adapter is not None
            bot.adapter.bot.call_action = rpc_stub  # type: ignore[method-assign]
            yield bot, rpc_stub, _TraceWaiter(bot)
    finally:
        await vision_sdk.close()
        await vision_http.aclose()
        await vision_dl_http.aclose()
        await llm_sdk.close()
        await llm_http.aclose()
        await embed_http.aclose()
        await jev_http.aclose()
        await db.close()


# ============================================================================
# Scenario 1: WebUI 4x4 GIF Pack Import + Inline &&query&& Recall + Sanitizer
# ============================================================================


async def test_e2e_sticker_pack_import_inline_recall_and_sanitizer(
    tmp_path: Path,
) -> None:
    """WebUI 4x4 GIF pack import, re-embedding, inline recall, and leak sanitizer."""
    cfg = _make_base_config(tmp_path)

    pack_dir = tmp_path / "mini_pack"
    memes_dir = pack_dir / "memes" / "happy"
    memes_dir.mkdir(parents=True)
    (pack_dir / "manifest.json").write_text(
        json.dumps(
            {"pack_id": "mini-e2e-pack", "categories": {"happy": "开心日常动图"}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    gif1_colors = [(20 + i * 14, 180 - i * 8, 60 + i * 10) for i in range(16)]
    gif2_colors = [(180 - i * 9, 40 + i * 12, 200 - i * 6) for i in range(16)]
    (memes_dir / "01_tail_wag.gif").write_bytes(_make_animated_gif(gif1_colors))
    (memes_dir / "02_sleepy_cat.gif").write_bytes(_make_animated_gif(gif2_colors))

    vision_requests: list[dict[str, Any]] = []
    embed_inputs: list[str] = []
    jev_requests: list[dict[str, Any]] = []
    llm_turn = [0]

    def vision_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        vision_requests.append(body)
        payload = (
            {
                "is_sticker": True,
                "description": "开心摇尾巴的小狗动图",
                "emotion_tags": ["开心", "摇尾巴"],
                "usage_scenarios": ["打招呼", "夸奖"],
                "ocr_text": "好耶",
            }
            if len(vision_requests) == 1
            else {
                "is_sticker": True,
                "description": "犯困打哈欠的猫咪动图",
                "emotion_tags": ["困", "摸鱼"],
                "usage_scenarios": ["熬夜", "犯困"],
                "ocr_text": "困了",
            }
        )
        return httpx.Response(
            200,
            json=_chat_completion_json(
                content=json.dumps(payload, ensure_ascii=False),
                model=cfg.vision.model,
            ),
        )

    def embed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        raw = body.get("input", "")
        text = raw[0] if isinstance(raw, list) else str(raw)
        embed_inputs.append(text)
        return httpx.Response(200, json=_embedding_response(text))

    def jev_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        jev_requests.append(body)
        if "selected" in body.get("questions", {}):
            criteria = body["questions"]["selected"]["criteria"]
            chosen_key = next(
                (
                    k
                    for k, desc in criteria.items()
                    if k != "none" and "摇尾巴" in str(desc)
                ),
                "c0",
            )
            return _jev_ok(
                cfg.jev.model,
                {
                    "selected": {
                        "choice": chosen_key,
                        "probabilities": {chosen_key: 0.96, "none": 0.04},
                    }
                },
            )
        return _jev_ok(cfg.jev.model, {"effort": _jev_effort_default()})

    def llm_handler(_: httpx.Request) -> httpx.Response:
        llm_turn[0] += 1
        if llm_turn[0] == 1:
            leaked = (
                "<system_reminder>secret</system_reminder>"
                "<｜DSML｜invoke>foo</｜DSML｜invoke>"
                "User ID: 10001, Nickname: 阿哲\n"
                "给你看代码 `&&保留代码&&` 嘿嘿 &&开心摇尾巴&&"
            )
            return httpx.Response(200, json=_chat_completion_json(content=leaked))
        return httpx.Response(200, json=_chat_completion_json(content="&&开心摇尾巴&&"))

    mono_clock = [100.0]
    async with _wired_bot(
        cfg,
        llm_handler=llm_handler,
        jev_handler=jev_handler,
        vision_handler=vision_handler,
        embed_handler=embed_handler,
        clock_fn=lambda: mono_clock[0],
    ) as (bot, rpc_stub, waiter):
        assert bot.adapter is not None and bot.message_store is not None

        # 1) WebUI pack import with trusted=False + 4x4 montage verification
        app = create_webui_app(
            WebUIConfig(),
            config_path=tmp_path / "config.json",
            bot_running=True,
            persona_store=bot.persona_store,
            sticker_store=bot.sticker_store,
            adapter=bot.adapter,
        )
        client = app.test_client()

        resp = await client.post(
            "/api/stickers/import-pack",
            json={"pack_dir": str(pack_dir), "trusted": False},
        )
        assert resp.status_code == 202

        stickers_payload: dict[str, Any] = {}
        async with asyncio.timeout(5.0):
            while True:
                list_resp = await client.get("/api/stickers")
                assert list_resp.status_code == 200
                stickers_payload = await list_resp.get_json()
                if not stickers_payload["import_job"]["running"]:
                    break
                await asyncio.sleep(0.01)

        assert stickers_payload["import_job"]["error"] == ""
        assert stickers_payload["import_job"]["result"]["added"] == 2
        assert len(stickers_payload["stickers"]) == 2
        assert len(vision_requests) == 2

        # Verify ImageCaptioner sent a 4x4 JPEG montage (4*72 x 4*54 = 288x216).
        first_parts = vision_requests[0]["messages"][-1]["content"]
        img_part = next(p for p in first_parts if p["type"] == "image_url")
        data_url: str = img_part["image_url"]["url"]
        assert data_url.startswith("data:image/jpeg;base64,")
        with Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))) as img:
            assert img.size == (288, 216)
            assert img.getpixel((10, 10)) != img.getpixel((270, 200))

        assert len(embed_inputs) == 2
        assert any("开心摇尾巴" in t for t in embed_inputs)

        # Update description via PUT /api/stickers/<id> and verify re-embedding.
        wag = next(
            s for s in stickers_payload["stickers"] if "摇尾巴" in s["description"]
        )
        embed_before = len(embed_inputs)
        put_resp = await client.put(
            f"/api/stickers/{wag['id']}",
            json={"description": "超级开心摇尾巴的小狗动图（更新）"},
        )
        assert put_resp.status_code == 200
        assert len(embed_inputs) == embed_before + 1
        assert "超级开心摇尾巴" in embed_inputs[-1]

        # Fetch binary GIF via GET /api/stickers/<id>/image.
        img_resp = await client.get(f"/api/stickers/{wag['id']}/image")
        assert img_resp.status_code == 200
        assert img_resp.mimetype == "image/gif"
        assert (await img_resp.get_data()).startswith(b"GIF8")

        # 2) Group @Bot message with inbound [表情包] + leaked LLM output
        t0 = _ts(2026, 5, 9, 14, 0)
        mono_clock[0] += 1.0
        await bot.adapter.handle_event(
            _group_event(
                msg_id=2001,
                user_id=AZHE_UID,
                sender_name="阿哲",
                timestamp=t0,
                segments=[
                    {"type": "at", "data": {"qq": str(BOT_SELF_ID)}},
                    {"type": "text", "data": {"text": " 看看这个"}},
                    {"type": "image", "data": {"sub_type": 1, "summary": "[笑哭表情]"}},
                ],
            )
        )
        await waiter.wait_count(1)

        group_sends = rpc_stub.calls_for("send_group_msg")
        combined_text = "\n".join(
            t for c in group_sends if (t := _extract_segments_text(c["message"]))
        )
        assert "<system_reminder>" not in combined_text
        assert "DSML" not in combined_text
        assert "User ID:" not in combined_text
        assert "`&&保留代码&&`" in combined_text
        assert "&&开心摇尾巴&&" not in combined_text

        rows = await bot.message_store.get_group_messages(str(GROUP_ID), limit=10)
        assert any("[表情包: 笑哭表情]" in r.content for r in rows if r.role == "user")
        assistant_rows = [r for r in rows if r.role == "assistant"]
        assert len(assistant_rows) == 1
        assert "<system_reminder>" not in assistant_rows[0].content
        assert "DSML" not in assistant_rows[0].content
        assert "User ID:" not in assistant_rows[0].content
        assert "`&&保留代码&&`" in assistant_rows[0].content
        assert "&&开心摇尾巴&&" not in assistant_rows[0].content

        select_reqs = [
            req for req in jev_requests if "selected" in req.get("questions", {})
        ]
        assert len(select_reqs) == 1
        assert select_reqs[0]["questions"]["selected"]["type"] == "choice"
        assert "none" in select_reqs[0]["questions"]["selected"]["criteria"]

        sticker_segs = [
            seg
            for call in group_sends
            for seg in call["message"]
            if seg.get("type") == "image"
        ]
        assert len(sticker_segs) == 1
        assert sticker_segs[0]["data"]["sub_type"] == 1
        assert str(sticker_segs[0]["data"]["file"]).startswith("base64://")

        # 3) Standalone sticker bypasses send_probability = 0.0
        bot.config.stickers.send_probability = 0.0
        before_sends = len(rpc_stub.calls_for("send_group_msg"))
        mono_clock[0] += 5.0
        await bot.adapter.handle_event(
            _group_event(
                msg_id=2002,
                user_id=AZHE_UID,
                sender_name="阿哲",
                timestamp=t0 + 10,
                segments=[
                    {"type": "at", "data": {"qq": str(BOT_SELF_ID)}},
                    {"type": "text", "data": {"text": " 再来一张纯表情包"}},
                ],
            )
        )
        await waiter.wait_count(2)

        new_sends = rpc_stub.calls_for("send_group_msg")[before_sends:]
        assert len(new_sends) == 1
        assert _extract_segments_text(new_sends[0]["message"]) == ""
        new_img_segs = [s for s in new_sends[0]["message"] if s.get("type") == "image"]
        assert len(new_img_segs) == 1
        assert new_img_segs[0]["data"]["sub_type"] == 1
        assert str(new_img_segs[0]["data"]["file"]).startswith("base64://")


# ============================================================================
# Scenario 2: Bidirectional Poke Closed-Loop + Group Read-the-Air
# ============================================================================


async def test_e2e_poke_closed_loop_and_group_read_the_air(tmp_path: Path) -> None:
    """Poke reverse/LLM/cap/loop-guard + group read-the-air filters & hot window."""
    cfg = _make_base_config(
        tmp_path,
        stickers=StickerConfig(enabled=False, storage_dir=tmp_path / "stickers"),
    )
    llm_requests: list[dict[str, Any]] = []
    jev_requests: list[dict[str, Any]] = []
    rand_queue = iter([0.10, 0.80, 0.80, 0.80, 0.80])

    def jev_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        jev_requests.append(body)
        answers: dict[str, Any] = {"effort": _jev_effort_default()}
        if "should_reply" in body.get("questions", {}):
            # 0.55 is below normal threshold 0.65, but passes hot-window 0.50.
            answers["should_reply"] = {"noul": 0.55}
        return _jev_ok(cfg.jev.model, answers)

    def llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        llm_requests.append(body)
        last_msg = body["messages"][-1]
        if last_msg.get("role") == "tool":
            return httpx.Response(200, json=_chat_completion_json(content="[拍了拍你]"))

        last_text = str(last_msg.get("content") or "")
        if POKE_INBOUND_ACTION_TEXT in last_text:
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    content=None,
                    finish_reason="tool_calls",
                    tool_calls=[
                        _tool_call(
                            "call_poke_1", "send_poke", {"user_id": str(AZHE_UID)}
                        ),
                        _tool_call(
                            "call_poke_2", "send_poke", {"user_id": str(AZHE_UID)}
                        ),
                    ],
                ),
            )
        if "你别闭嘴" in last_text:
            return httpx.Response(
                200, json=_chat_completion_json(content="哈哈好嘞，继续接着聊！")
            )
        if "番剧太燃了" in last_text:
            return httpx.Response(
                200, json=_chat_completion_json(content="那段打戏配乐确实起鸡皮疙瘩！")
            )
        return httpx.Response(
            200, json=_chat_completion_json(content="嗯嗯没事啦，我们聊点轻松的。")
        )

    def _dir_handler(kw: dict[str, Any]) -> DirectorResult:
        last = kw["pending_messages"][-1]
        if last.get("is_mentioned_bot"):
            return DirectorResult(
                [],
                DirectorDecision(
                    "reply",
                    target_msg_id=int(last["id"]),
                    should_quote=True,
                    reason="mentioned",
                ),
            )
        if "番剧太燃了" in str(last["content"]):
            return DirectorResult(
                [],
                DirectorDecision(
                    "reply",
                    target_msg_id=int(last["id"]),
                    should_quote=False,
                    addressee="to_self",
                    reason="director_proactive",
                ),
            )
        if any(kw in str(last["content"]) for kw in ("闭嘴", "还在聊吗", "吃什么")):
            return DirectorResult(
                [],
                DirectorDecision(
                    "reply",
                    target_msg_id=int(last["id"]),
                    should_quote=False,
                    addressee="open_to_group",
                    reason="director_proactive",
                ),
            )
        return DirectorResult([], DirectorDecision("ignore", reason="director_ignore"))

    mono_clock = [1000.0]
    async with _wired_bot(
        cfg,
        llm_handler=llm_handler,
        jev_handler=jev_handler,
        director_client=FakeDirectorClient(_dir_handler),
        clock_fn=lambda: mono_clock[0],
        rand_fn=lambda: next(rand_queue, 0.8),
    ) as (bot, rpc_stub, _waiter):
        assert bot.adapter is not None and bot.message_store is not None
        t0 = _ts(2026, 5, 9, 15, 0)

        # --- Part A: Bidirectional Poke Closed-Loop ---
        # Roll 1 (< 0.25): direct reverse poke without LLM.
        await bot.adapter.handle_poke_event(
            _poke_notice_event(user_id=AZHE_UID, timestamp=t0)
        )
        assert len(rpc_stub.calls_for("send_poke")) == 1
        assert len(llm_requests) == 0
        rows = await bot.message_store.get_group_messages(str(GROUP_ID), limit=10)
        assert [r.content for r in rows] == [
            POKE_INBOUND_ACTION_TEXT,
            POKE_REVERSE_ACTION_TEXT,
        ]

        # Roll 2 (after cooldown, >= 0.25): LLM calls send_poke twice (1/turn cap)
        # and outputs [拍了拍你] (stripped) -> persists [动作: 拍了拍对方].
        mono_clock[0] += 20.0
        await bot.adapter.handle_poke_event(
            _poke_notice_event(user_id=AZHE_UID, timestamp=t0 + 20)
        )
        await bot.wait_director_idle()

        assert len(rpc_stub.calls_for("send_poke")) == 2
        assert len(rpc_stub.calls_for("send_group_msg")) == 0
        tool_msgs = [m for m in llm_requests[-1]["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 2
        assert json.loads(tool_msgs[0]["content"])["ok"] is True
        tool_res_2 = json.loads(tool_msgs[1]["content"])
        assert tool_res_2["ok"] is False
        assert "请勿重复拍一拍" in tool_res_2["error"]

        rows = await bot.message_store.get_group_messages(str(GROUP_ID), limit=10)
        assert rows[-1].role == "assistant"
        assert rows[-1].content == POKE_OUTBOUND_ACTION_TEXT

        # Roll 3 (within trace_ttl_sec, outbound trace == 2): mutual-poke loop guard.
        mono_clock[0] += 20.0
        await bot.adapter.handle_poke_event(
            _poke_notice_event(user_id=AZHE_UID, timestamp=t0 + 40)
        )
        assert len(rpc_stub.calls_for("send_poke")) == 2
        assert len(llm_requests) == 2

        # --- Part B: Group Read-the-Air ---
        # Age out poke reply past hot_window_sec (120s) and density_window_sec (300s).
        mono_clock[0] += 400.0
        jev_before_sticker = len(jev_requests)

        # 1) Unmentioned pure sticker -> skipped as low-signal before Director.
        await bot.adapter.handle_event(
            _group_event(
                msg_id=3001,
                user_id=AZHE_UID,
                sender_name="阿哲",
                timestamp=t0 + 440,
                segments=[
                    {"type": "image", "data": {"sub_type": 1, "summary": "[动画表情]"}}
                ],
            )
        )
        await bot.wait_director_idle()
        assert len(jev_requests) == jev_before_sticker
        assert _read_trace_entries(cfg.trace.path)[-1]["reason"] == "skipped_low_signal"

        # 2) Negated refusal (@Bot 你别闭嘴，继续聊) -> replies.
        mono_clock[0] += 5.0
        await bot.adapter.handle_event(
            _group_event(
                msg_id=3002,
                user_id=AZHE_UID,
                sender_name="阿哲",
                timestamp=t0 + 445,
                segments=[
                    {"type": "at", "data": {"qq": str(BOT_SELF_ID)}},
                    {"type": "text", "data": {"text": " 你别闭嘴，继续聊"}},
                ],
            )
        )
        await bot.wait_director_idle()
        last_trace = _read_trace_entries(cfg.trace.path)[-1]
        assert last_trace["reason"] == "director_mentioned"
        assert last_trace["reply_sent"] is True

        # 3) 30s later, unmentioned message triggers Director proactive reply.
        mono_clock[0] += 30.0
        await bot.adapter.handle_event(
            _group_event(
                msg_id=3003,
                user_id=AZHE_UID,
                sender_name="阿哲",
                timestamp=t0 + 475,
                segments=[{"type": "text", "data": {"text": "刚才那个番剧太燃了"}}],
            )
        )
        await bot.wait_director_idle()
        last_trace = _read_trace_entries(cfg.trace.path)[-1]
        assert last_trace["reason"] == "director_reply"
        assert last_trace["reply_sent"] is True

        # 4) Refusal inside hot window -> filtered_refusal_cooldown until @Bot.
        mono_clock[0] += 10.0
        await bot.adapter.handle_event(
            _group_event(
                msg_id=3004,
                user_id=AZHE_UID,
                sender_name="阿哲",
                timestamp=t0 + 485,
                segments=[{"type": "text", "data": {"text": "行了闭嘴吧"}}],
            )
        )
        await bot.wait_director_idle()
        assert (
            _read_trace_entries(cfg.trace.path)[-1]["reason"]
            == "filtered_refusal_cooldown"
        )

        mono_clock[0] += 10.0
        await bot.adapter.handle_event(
            _group_event(
                msg_id=3005,
                user_id=PASSERBY_UID,
                sender_name="路人",
                timestamp=t0 + 495,
                segments=[{"type": "text", "data": {"text": "大家还在聊吗"}}],
            )
        )
        await bot.wait_director_idle()
        assert (
            _read_trace_entries(cfg.trace.path)[-1]["reason"]
            == "filtered_refusal_cooldown"
        )

        # Explicit @Bot clears refusal cooldown (reply #3 in density window).
        mono_clock[0] += 10.0
        await bot.adapter.handle_event(
            _group_event(
                msg_id=3006,
                user_id=AZHE_UID,
                sender_name="阿哲",
                timestamp=t0 + 505,
                segments=[
                    {"type": "at", "data": {"qq": str(BOT_SELF_ID)}},
                    {"type": "text", "data": {"text": " 好了回来接着聊"}},
                ],
            )
        )
        await bot.wait_director_idle()
        last_trace = _read_trace_entries(cfg.trace.path)[-1]
        assert last_trace["reason"] == "director_mentioned"
        assert last_trace["reply_sent"] is True

        # 5) Unmentioned chatter hits density cap -> blocked by guardrail.
        mono_clock[0] += 5.0
        await bot.adapter.handle_event(
            _group_event(
                msg_id=3007,
                user_id=AZHE_UID,
                sender_name="阿哲",
                timestamp=t0 + 510,
                segments=[{"type": "text", "data": {"text": "晚上吃什么呀"}}],
            )
        )
        await bot.wait_director_idle()
        assert (
            _read_trace_entries(cfg.trace.path)[-1]["reason"] == "filtered_density_cap"
        )


# ============================================================================
# Scenario 3: owner_qq Exemption, set_signature Quota & Proactive Scheduler
# ============================================================================


async def test_e2e_owner_exemption_signature_quota_and_proactive_scheduler(
    tmp_path: Path,
) -> None:
    """Owner whitelist bypass, set_signature quotas, and proactive escalation."""
    cfg = _make_base_config(
        tmp_path,
        access=AccessConfig(
            owner_qq=str(OWNER_UID),
            private_mode="whitelist",
            private_whitelist=[],
            group_mode="blacklist",
            group_blacklist=[],
        ),
        proactive=ProactiveConfig(
            enabled=True,
            include_owner=True,
            quiet_hours_start=0,
            quiet_hours_end=8,
            min_interval_minutes=120,
            max_interval_minutes=120,
            idle_before_trigger_minutes=30,
            max_unanswered=2,
            tick_interval_sec=3600.0,
        ),
        signature=SignatureConfig(
            enabled=True,
            update_after_diary=False,
            enable_set_signature_tool=True,
            daily_self_limit=1,
            daily_owner_limit=3,
        ),
    )
    cfg.affinity.enabled = False

    wall_clock = [float(_ts(2026, 5, 9, 2, 0))]
    mono_clock = [500.0]
    llm_requests: list[dict[str, Any]] = []

    def jev_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "selected" in body.get("questions", {}):
            return _jev_ok(
                cfg.jev.model,
                {
                    "selected": {
                        "choice": "c0",
                        "probabilities": {"c0": 0.95, "none": 0.05},
                    }
                },
            )
        return _jev_ok(cfg.jev.model, {"effort": _jev_effort_default()})

    def llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        llm_requests.append(body)
        last_msg = body["messages"][-1]
        if last_msg.get("role") == "tool":
            res = json.loads(last_msg["content"])
            reply = (
                f"好啦，签名已经改成：{res['signature']}"
                if res.get("ok")
                else "今天改太多次签名啦，明天再换吧。"
            )
            return httpx.Response(200, json=_chat_completion_json(content=reply))

        last_text = str(last_msg.get("content") or "")
        if "当前已连续未回复次数：0 / 2" in last_text:
            return httpx.Response(
                200,
                json=_chat_completion_json(content="午安呀，在忙什么呢 &&开心打招呼&&"),
            )
        if "当前已连续未回复次数：1 / 2" in last_text:
            return httpx.Response(
                200, json=_chat_completion_json(content="看你还在忙，有空再聊哦。")
            )

        sig_map = [
            ("改成今天心情超好", "call_sig_owner_1", "今天心情超好"),
            ("换个签名吧", "call_sig_self_1", "摸鱼发呆中"),
            ("再换个签名", "call_sig_self_2", "又想换签名"),
            ("晚安好梦", "call_sig_owner_2", "晚安好梦"),
        ]
        for cue, call_id, sig_text in sig_map:
            if cue in last_text:
                return httpx.Response(
                    200,
                    json=_chat_completion_json(
                        content=None,
                        finish_reason="tool_calls",
                        tool_calls=[
                            _tool_call(
                                call_id, "set_signature", {"signature": sig_text}
                            )
                        ],
                    ),
                )
        return httpx.Response(200, json=_chat_completion_json(content="收到！"))

    async with _wired_bot(
        cfg,
        llm_handler=llm_handler,
        jev_handler=jev_handler,
        clock_fn=lambda: mono_clock[0],
        wall_clock_fn=lambda: wall_clock[0],
    ) as (bot, rpc_stub, waiter):
        assert bot.adapter is not None
        assert bot.sticker_store is not None
        assert bot.proactive_scheduler is not None
        trace_count = 0

        # Seed one enabled sticker so proactive Tick 1 can attach a real sticker.
        gif_bytes = _make_animated_gif([(250, 180, 60), (60, 180, 250)])
        rec, status = await bot.sticker_store.add_sticker_bytes(
            gif_bytes,
            description="开心打招呼的小狗动图",
            emotion_tags=["开心", "打招呼"],
            use_vlm=False,
        )
        assert status == "added" and rec is not None

        # --- Part A: Proactive Private Check-In Escalation ---
        # 1) Quiet hours (02:00 Asia/Shanghai) -> sends nothing.
        wall_clock[0] = float(_ts(2026, 5, 9, 2, 0))
        assert await bot.proactive_scheduler.run_once() == []
        assert len(rpc_stub.calls_for("send_private_msg")) == 0
        assert await bot.proactive_scheduler.get_state(str(OWNER_UID)) is None

        # 2) Cold-boot tick (10:00) -> initializes next_trigger_at without spam.
        wall_clock[0] = float(_ts(2026, 5, 9, 10, 0))
        assert await bot.proactive_scheduler.run_once() == []
        assert len(rpc_stub.calls_for("send_private_msg")) == 0
        cold = await bot.proactive_scheduler.get_state(str(OWNER_UID))
        assert cold is not None and cold.unanswered_count == 0
        assert cold.next_trigger_at == _ts(2026, 5, 9, 12, 0)

        # 3) Tick 1 (12:00) -> sends proactive message + sticker, unanswered=1.
        wall_clock[0] = float(_ts(2026, 5, 9, 12, 0))
        assert await bot.proactive_scheduler.run_once() == [str(OWNER_UID)]
        priv_sends_1 = rpc_stub.calls_for("send_private_msg")
        assert len(priv_sends_1) == 2
        assert "午安呀" in _extract_segments_text(priv_sends_1[0]["message"])
        assert priv_sends_1[1]["message"][0]["type"] == "image"
        assert priv_sends_1[1]["message"][0]["data"]["sub_type"] == 1
        st1 = await bot.proactive_scheduler.get_state(str(OWNER_UID))
        assert st1 is not None and st1.unanswered_count == 1

        # 4) Tick 2 (14:00) -> sends message #2, prompt reflects unanswered_count=1.
        wall_clock[0] = float(_ts(2026, 5, 9, 14, 0))
        assert await bot.proactive_scheduler.run_once() == [str(OWNER_UID)]
        assert "当前已连续未回复次数：1 / 2" in str(
            llm_requests[-1]["messages"][-1]["content"]
        )
        st2 = await bot.proactive_scheduler.get_state(str(OWNER_UID))
        assert st2 is not None and st2.unanswered_count == 2

        # 5) Tick 3 (16:00) -> capped at max_unanswered=2 (sends nothing).
        sends_before_cap = len(rpc_stub.calls_for("send_private_msg"))
        wall_clock[0] = float(_ts(2026, 5, 9, 16, 0))
        assert await bot.proactive_scheduler.run_once() == []
        assert len(rpc_stub.calls_for("send_private_msg")) == sends_before_cap

        # --- Part B: owner_qq Exemption + Auto-Reset + set_signature Quota ---
        wall_clock[0] = float(_ts(2026, 5, 9, 16, 30))

        # Non-owner DM is blocked by empty private_whitelist.
        blocked = await bot.adapter.handle_event(
            _private_event(
                msg_id=4000,
                user_id=PASSERBY_UID,
                sender_name="路人",
                timestamp=int(wall_clock[0]),
                text="你好呀",
            )
        )
        assert blocked is None

        # Owner DM bypasses empty whitelist, resets unanswered_count == 0,
        # and calls set_signature -> set_self_longnick.
        mono_clock[0] += 5.0
        await bot.adapter.handle_event(
            _private_event(
                msg_id=4001,
                user_id=OWNER_UID,
                sender_name="主人",
                timestamp=int(wall_clock[0]),
                text="刚忙完！顺便把个签改成今天心情超好",
            )
        )
        trace_count += 1
        await waiter.wait_count(trace_count)

        st_reset = await bot.proactive_scheduler.get_state(str(OWNER_UID))
        assert st_reset is not None and st_reset.unanswered_count == 0
        sig_calls = rpc_stub.calls_for("set_self_longnick")
        assert len(sig_calls) == 1
        assert sig_calls[0]["longNick"] == "今天心情超好"

        # Group non-owner self-initiated set_signature (daily_self_limit=1):
        # 1st succeeds, 2nd is rejected by daily self quota.
        mono_clock[0] += 5.0
        await bot.adapter.handle_event(
            _group_event(
                msg_id=4002,
                user_id=AZHE_UID,
                sender_name="阿哲",
                timestamp=int(wall_clock[0]) + 60,
                segments=[
                    {"type": "at", "data": {"qq": str(BOT_SELF_ID)}},
                    {"type": "text", "data": {"text": " 换个签名吧"}},
                ],
            )
        )
        await bot.wait_director_idle()
        assert len(rpc_stub.calls_for("set_self_longnick")) == 2
        assert rpc_stub.calls_for("set_self_longnick")[1]["longNick"] == "摸鱼发呆中"

        mono_clock[0] += 5.0
        await bot.adapter.handle_event(
            _group_event(
                msg_id=4003,
                user_id=AZHE_UID,
                sender_name="阿哲",
                timestamp=int(wall_clock[0]) + 120,
                segments=[
                    {"type": "at", "data": {"qq": str(BOT_SELF_ID)}},
                    {"type": "text", "data": {"text": " 再换个签名"}},
                ],
            )
        )
        await bot.wait_director_idle()
        assert len(rpc_stub.calls_for("set_self_longnick")) == 2
        last_tool_res = json.loads(llm_requests[-1]["messages"][-1]["content"])
        assert last_tool_res["ok"] is False
        assert "上限" in last_tool_res["error"]

        # Owner still has daily_owner_limit=3 quota remaining.
        mono_clock[0] += 5.0
        await bot.adapter.handle_event(
            _private_event(
                msg_id=4004,
                user_id=OWNER_UID,
                sender_name="主人",
                timestamp=int(wall_clock[0]) + 180,
                text="再改个签名：晚安好梦",
            )
        )
        trace_count += 1
        await waiter.wait_count(trace_count)
        sig_calls = rpc_stub.calls_for("set_self_longnick")
        assert len(sig_calls) == 3
        assert sig_calls[2]["longNick"] == "晚安好梦"


# ============================================================================
# Scenario 4: 04:00 Multi-Session Weighted Diary -> Signature -> 08:30 Brief
#             -> read_diary Privacy Firewall & WebUI Diary API
# ============================================================================


async def test_e2e_diary_signature_owner_brief_privacy_firewall_and_webui(
    tmp_path: Path,
) -> None:
    """Weighted diary, privacy-safe signature sync, owner brief, firewall & WebUI."""
    cfg = _make_base_config(
        tmp_path,
        access=AccessConfig(
            owner_qq=str(OWNER_UID),
            private_mode="blacklist",
            group_mode="blacklist",
        ),
        stickers=StickerConfig(enabled=False, storage_dir=tmp_path / "stickers"),
        diary=DiaryConfig(
            enabled=True,
            settle_hour=4,
            settle_minute=0,
            min_user_messages=3,
            jev_worth_threshold=0.45,
            owner_weight_bonus=0.35,
            private_weight_bonus=0.20,
            push_brief_to_owner=True,
            push_brief_hour=8,
            push_brief_minute=30,
            inject_fuzzy_impression=True,
            enable_read_diary_tool=True,
            tick_interval_sec=3600.0,
        ),
        signature=SignatureConfig(
            enabled=True,
            update_after_diary=True,
            max_length=30,
            enable_set_signature_tool=True,
        ),
    )

    secret_text = "下周秘密求婚计划_绝密"
    public_diary_text = "凌晨和群友热烈讨论热血番剧作画，气氛超欢乐。"
    private_diary_text = f"主人深夜悄悄告诉我{secret_text}，我一定替他保密。"
    owner_brief_text = "早安主人！昨晚群里聊了热血番，我也牢记你的秘密计划啦。"
    synced_sig_text = "深夜追番聊得超开心"

    wall_clock = [float(_ts(2026, 5, 9, 23, 0))]
    mono_clock = [2000.0]

    jev_requests: list[dict[str, Any]] = []
    subagent_requests: list[dict[str, Any]] = []
    supervisor_requests: list[dict[str, Any]] = []
    signature_requests: list[dict[str, Any]] = []
    chat_requests: list[dict[str, Any]] = []

    def jev_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        jev_requests.append(body)
        questions = body.get("questions", {})
        if "s0" in questions:
            answers = {k: {"noul": 0.80} for k in questions if k.startswith("s")}
            return _jev_ok(cfg.jev.model, answers, input_tokens=60)
        return _jev_ok(cfg.jev.model, {"effort": _jev_effort_default()})

    def llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        messages = body["messages"]
        sys_text = str(messages[0].get("content") or "")
        user_text = str(messages[-1].get("content") or "")

        if "【今日各会话笔记（按权重降序）】" in user_text:
            supervisor_requests.append(body)
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    content=json.dumps(
                        {
                            "title": "深夜追番与秘密约定",
                            "mood": "开心",
                            "tier": "milestone",
                            "public_diary": public_diary_text,
                            "private_diary": private_diary_text,
                            "owner_brief": owner_brief_text,
                        },
                        ensure_ascii=False,
                    )
                ),
            )

        if "公开日记：" in user_text and "日记标题：" in user_text:
            signature_requests.append(body)
            return httpx.Response(
                200, json=_chat_completion_json(content=synced_sig_text)
            )

        if (
            "【主人早报通知】" not in user_text
            and (
                "对话摘要" in user_text
                or "单会话" in sys_text
                or "日记素材笔记" in sys_text
            )
            and (secret_text in user_text or "热血番" in user_text)
        ):
            subagent_requests.append(body)
            note = (
                {
                    "summary": f"主人私聊分享了{secret_text}。",
                    "mood": "期待",
                    "highlights": ["主人托付了重要秘密"],
                    "unspoken_thought": "真替主人开心",
                    "owner_watch_item": "下周求婚准备进展",
                }
                if secret_text in user_text
                else {
                    "summary": "群里深夜聊热血番剧和神作画。",
                    "mood": "兴奋",
                    "highlights": ["约好下周一起追新番"],
                    "unspoken_thought": "群里氛围真好",
                    "owner_watch_item": "",
                }
            )
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    content=json.dumps(note, ensure_ascii=False)
                ),
            )

        chat_requests.append(body)
        if messages[-1].get("role") == "tool":
            return httpx.Response(
                200,
                json=_chat_completion_json(content="翻完昨天日记啦，记得清清楚楚！"),
            )
        if "【主人早报通知】" in user_text:
            return httpx.Response(
                200,
                json=_chat_completion_json(content=owner_brief_text),
            )
        if "昨天干嘛了" in user_text or "看看昨天日记" in user_text:
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    content=None,
                    finish_reason="tool_calls",
                    tool_calls=[
                        _tool_call(
                            f"call_read_diary_{len(chat_requests)}",
                            "read_diary",
                            {"date": "2026-05-09"},
                        )
                    ],
                ),
            )
        return httpx.Response(200, json=_chat_completion_json(content="嗯嗯！"))

    async with _wired_bot(
        cfg,
        llm_handler=llm_handler,
        jev_handler=jev_handler,
        clock_fn=lambda: mono_clock[0],
        wall_clock_fn=lambda: wall_clock[0],
    ) as (bot, rpc_stub, waiter):
        assert bot.adapter is not None
        assert bot.message_store is not None
        assert bot.diary_store is not None
        assert bot.diary_manager is not None
        trace_count = 0

        # Seed messages on diary day 2026-05-09:
        # Owner private DM (23:30): 1 msg (owner exemption + highest weight).
        await bot.message_store.append_message(
            group_id=None,
            user_id=str(OWNER_UID),
            sender_name="主人",
            role="user",
            content=secret_text,
            created_at=_ts(2026, 5, 9, 23, 30),
        )
        # Group chat (2026-05-10 02:30..02:34, before 04:00 cutoff -> 2026-05-09).
        for idx, text in enumerate(
            ("昨晚补完那部热血番了", "作画真的神", "下周一起追新番")
        ):
            await bot.message_store.append_message(
                group_id=str(GROUP_ID),
                user_id=str(AZHE_UID if idx % 2 == 0 else PASSERBY_UID),
                sender_name="阿哲" if idx % 2 == 0 else "路人",
                role="user",
                content=text,
                created_at=_ts(2026, 5, 10, 2, 30 + idx * 2),
            )

        # 1) Advance clock to 2026-05-10 04:05 -> run_once() settles 2026-05-09.
        wall_clock[0] = float(_ts(2026, 5, 10, 4, 5))
        generated = await bot.diary_manager.run_once()
        assert len(generated) == 1
        assert generated[0].diary_date == "2026-05-09"

        worth_reqs = [r for r in jev_requests if "s0" in r.get("questions", {})]
        assert len(worth_reqs) == 1
        assert len(worth_reqs[0]["state"]["sessions"]) == 2
        assert len(subagent_requests) == 2
        assert len(supervisor_requests) == 1

        sup_prompt = supervisor_requests[0]["messages"][-1]["content"]
        assert "[私密单聊-严禁写入公开日记]" in sup_prompt
        assert "[公开群聊]" in sup_prompt
        assert sup_prompt.index("[私密单聊-严禁写入公开日记]") < sup_prompt.index(
            "[公开群聊]"
        )

        # SignatureManager prompt must never see private_diary or owner secrets.
        assert len(signature_requests) == 1
        sig_prompt_all = json.dumps(signature_requests[0], ensure_ascii=False)
        assert secret_text not in sig_prompt_all
        assert private_diary_text not in sig_prompt_all
        assert public_diary_text in sig_prompt_all

        sig_calls = rpc_stub.calls_for("set_self_longnick")
        assert len(sig_calls) == 1
        assert sig_calls[0]["longNick"] == synced_sig_text

        daily = await bot.diary_store.get_daily_diary("2026-05-09")
        assert daily is not None
        assert daily.signature_text == synced_sig_text
        assert daily.brief_pushed_at == 0
        assert len(rpc_stub.calls_for("send_private_msg")) == 0

        # 2) Advance clock to 2026-05-10 08:30 -> pushes owner_brief once.
        wall_clock[0] = float(_ts(2026, 5, 10, 8, 30))
        await bot.diary_manager.run_once()
        trace_count += 1
        priv_sends = rpc_stub.calls_for("send_private_msg")
        assert len(priv_sends) == 1
        assert priv_sends[0]["user_id"] == OWNER_UID
        assert owner_brief_text in _extract_segments_text(priv_sends[0]["message"])

        wall_clock[0] = float(_ts(2026, 5, 10, 8, 35))
        await bot.diary_manager.run_once()
        assert len(rpc_stub.calls_for("send_private_msg")) == 1

        # 3) Privacy Firewall: Group passerby sees ONLY public_diary.
        wall_clock[0] = float(_ts(2026, 5, 10, 10, 0))
        mono_clock[0] += 5.0
        chat_before_group = len(chat_requests)
        await bot.adapter.handle_event(
            _group_event(
                msg_id=5001,
                user_id=PASSERBY_UID,
                sender_name="路人",
                timestamp=int(wall_clock[0]),
                segments=[
                    {"type": "at", "data": {"qq": str(BOT_SELF_ID)}},
                    {"type": "text", "data": {"text": " 昨天干嘛了"}},
                ],
            )
        )
        trace_count += 1
        await waiter.wait_count(trace_count)

        group_reqs = chat_requests[chat_before_group:]
        assert len(group_reqs) == 2
        group_sys = str(group_reqs[0]["messages"][0]["content"])
        assert "【我这几天的日记印象】" in group_sys
        assert public_diary_text in group_sys
        assert private_diary_text not in group_sys
        assert secret_text not in group_sys

        group_tool_out = str(group_reqs[1]["messages"][-1]["content"])
        assert public_diary_text in group_tool_out
        assert private_diary_text not in group_tool_out
        assert secret_text not in group_tool_out

        # 4) Privacy Firewall: Owner DM sees BOTH public_diary and private_diary.
        wall_clock[0] = float(_ts(2026, 5, 10, 10, 5))
        mono_clock[0] += 5.0
        chat_before_owner = len(chat_requests)
        await bot.adapter.handle_event(
            _private_event(
                msg_id=5002,
                user_id=OWNER_UID,
                sender_name="主人",
                timestamp=int(wall_clock[0]),
                text="看看昨天日记",
            )
        )
        trace_count += 1
        await waiter.wait_count(trace_count)

        owner_reqs = chat_requests[chat_before_owner:]
        assert len(owner_reqs) == 2
        owner_sys = str(owner_reqs[0]["messages"][0]["content"])
        assert "【我这几天的日记印象】" in owner_sys
        assert public_diary_text in owner_sys
        assert secret_text in owner_sys

        owner_tool_out = str(owner_reqs[1]["messages"][-1]["content"])
        assert public_diary_text in owner_tool_out
        assert private_diary_text in owner_tool_out
        assert secret_text in owner_tool_out

        # 5) WebUI Diary API: list, detail, and force-regenerate endpoints.
        app = create_webui_app(
            WebUIConfig(),
            config_path=tmp_path / "config.json",
            bot_running=True,
            persona_store=bot.persona_store,
            diary_store=bot.diary_store,
            diary_manager=bot.diary_manager,
            adapter=bot.adapter,
        )
        client = app.test_client()

        list_resp = await client.get("/api/diaries")
        assert list_resp.status_code == 200
        list_data = await list_resp.get_json()
        assert list_data["can_generate"] is True
        assert [d["diary_date"] for d in list_data["diaries"]] == ["2026-05-09"]

        detail_resp = await client.get("/api/diaries/2026-05-09")
        assert detail_resp.status_code == 200
        detail_data = await detail_resp.get_json()
        assert detail_data["diary"]["signature_text"] == synced_sig_text
        assert len(detail_data["sessions"]) == 2
        assert detail_data["sessions"][0]["session_key"] == f"private:{OWNER_UID}"
        assert detail_data["sessions"][1]["session_key"] == f"group:{GROUP_ID}"
        assert (
            detail_data["sessions"][0]["weight"] > detail_data["sessions"][1]["weight"]
        )

        gen_resp = await client.post(
            "/api/diaries/generate",
            json={"diary_date": "2026-05-09", "force": True},
        )
        assert gen_resp.status_code == 200
        gen_data = await gen_resp.get_json()
        assert gen_data["generated"] is True
        assert gen_data["diary_date"] == "2026-05-09"
        assert gen_data["diary"]["signature_text"] == synced_sig_text
        assert len(gen_data["sessions"]) == 2
