"""Unit tests for spectra.vision."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from openai import AsyncOpenAI
from PIL import Image
from tenacity import wait_none

from spectra import vision
from spectra.config import (
    DEFAULT_MONTAGE_PROMPT_NOTE,
    DEFAULT_VISION_CLASSIFY_PROMPT,
    DEFAULT_VISION_MEME_PROMPT,
    DEFAULT_VISION_NSFW_PROMPT,
    DEFAULT_VISION_OTHER_PROMPT,
    DEFAULT_VISION_PROMPT,
    DEFAULT_VISION_STICKER_PROMPT,
    VisionConfig,
)
from spectra.db import Database
from spectra.vision import (
    MODEL_IMAGE_MAX_BYTES,
    MODEL_IMAGE_MAX_INPUT_BYTES,
    ImageCaptioner,
    ImageCaptionResult,
    _parse_typed_caption_and_checklist,
    prepare_image_sync,
)


def _make_static_jpeg(
    width: int = 100,
    height: int = 80,
    color: tuple[int, int, int] = (200, 30, 30),
    *,
    exif_orientation: int | None = None,
) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = img.getexif()
        exif[274] = exif_orientation
        img.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_rgba_png(width: int = 60, height: int = 40) -> bytes:
    img = Image.new("RGBA", (width, height), (20, 120, 220, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_animated_gif(
    frame_colors: list[tuple[int, int, int]],
    size: tuple[int, int] = (40, 30),
) -> bytes:
    frames = [Image.new("RGB", size, color) for color in frame_colors]
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    return buf.getvalue()


class _FakeCompletions:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._handler(kwargs)
        if asyncio.iscoroutine(result):
            result = await result
        return result


def _make_fake_openai(handler: Any) -> Any:
    completions = _FakeCompletions(handler)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def _chat_response(text: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def test_astrbot_constants() -> None:
    assert MODEL_IMAGE_MAX_INPUT_BYTES == 64 * 1024 * 1024
    assert MODEL_IMAGE_MAX_BYTES == 512 * 1024


def test_prepare_image_animated_gif_4x4_montage() -> None:
    colors = [
        (255, 0, 0),
        (230, 25, 0),
        (200, 50, 0),
        (175, 75, 0),
        (150, 100, 0),
        (125, 125, 0),
        (100, 150, 0),
        (75, 175, 0),
        (50, 200, 0),
        (0, 255, 0),
        (0, 220, 35),
        (0, 180, 75),
        (0, 140, 115),
        (0, 100, 155),
        (0, 60, 195),
        (0, 30, 225),
        (0, 10, 245),
        (0, 0, 255),
    ]
    gif_bytes = _make_animated_gif(colors, size=(600, 400))

    prepared, mime_type, is_montage = prepare_image_sync(gif_bytes, max_size=1280)
    assert is_montage is True
    assert mime_type == "image/jpeg"
    assert len(prepared) < MODEL_IMAGE_MAX_BYTES

    with Image.open(io.BytesIO(prepared)) as out:
        assert out.format == "JPEG"
        assert max(out.size) <= 1280
        cell_w = out.width // 4
        cell_h = out.height // 4
        r0, g0, b0 = out.getpixel((cell_w // 2, cell_h // 2))
        assert r0 > 200 and g0 < 60 and b0 < 60
        r15, g15, b15 = out.getpixel(
            (cell_w * 3 + cell_w // 2, cell_h * 3 + cell_h // 2)
        )
        assert b15 > 200 and r15 < 60 and g15 < 60


def test_prepare_image_small_gif_no_upscale_and_white_unused_cells() -> None:
    gif_bytes = _make_animated_gif(
        [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)],
        size=(40, 30),
    )
    prepared, mime_type, is_montage = prepare_image_sync(gif_bytes, max_size=1280)
    assert is_montage is True
    assert mime_type == "image/jpeg"

    with Image.open(io.BytesIO(prepared)) as out:
        assert out.size == (160, 120)
        r, g, b = out.getpixel((140, 105))
        assert r > 245 and g > 245 and b > 245


def test_prepare_image_static_passthrough_exif_downscale_and_512kb_cap() -> None:
    # Compliant static JPEG passes through byte-identically.
    compliant = _make_static_jpeg(100, 80)
    out_bytes, mime_type, is_montage = prepare_image_sync(compliant, max_size=1280)
    assert out_bytes is compliant
    assert mime_type == "image/jpeg"
    assert is_montage is False

    # 2000x1000 rotated 90 degrees (EXIF orientation=6) -> 1000x2000 -> 320x640.
    rotated = _make_static_jpeg(2000, 1000, exif_orientation=6)
    prepared, mime_type, is_montage = prepare_image_sync(rotated, max_size=640)
    assert is_montage is False
    assert mime_type == "image/jpeg"
    assert len(prepared) < MODEL_IMAGE_MAX_BYTES
    with Image.open(io.BytesIO(prepared)) as out:
        assert out.size == (320, 640)

    # High-entropy noisy image larger than 512 KB is iteratively shrunk below 512 KB.
    noisy = Image.frombytes("RGB", (1280, 1280), os.urandom(1280 * 1280 * 3))
    noisy_buf = io.BytesIO()
    noisy.save(noisy_buf, format="PNG")
    noisy.close()
    raw_noisy = noisy_buf.getvalue()
    assert len(raw_noisy) > MODEL_IMAGE_MAX_BYTES

    shrunk, shrunk_mime, shrunk_montage = prepare_image_sync(raw_noisy, max_size=1280)
    assert shrunk_montage is False
    assert shrunk_mime == "image/jpeg"
    assert len(shrunk) < MODEL_IMAGE_MAX_BYTES


def test_prepare_image_static_alpha_preserves_png() -> None:
    raw = _make_rgba_png(80, 40)
    prepared, mime_type, is_montage = prepare_image_sync(raw, max_size=1280)
    assert is_montage is False
    assert mime_type == "image/png"
    assert prepared is raw
    with Image.open(io.BytesIO(prepared)) as out:
        assert out.format == "PNG"
        assert "A" in out.getbands()


def test_prepare_image_two_frame_and_transparent_palette_gif() -> None:
    two_frame_gif = _make_animated_gif([(255, 0, 0), (0, 0, 255)], size=(30, 30))
    prepared, mime_type, is_montage = prepare_image_sync(two_frame_gif, max_size=1280)
    assert is_montage is True
    assert mime_type == "image/jpeg"
    with Image.open(io.BytesIO(prepared)) as out:
        assert out.size == (120, 120)
        r0, g0, b0 = out.getpixel((15, 15))
        assert r0 > 200 and g0 < 60 and b0 < 60
        r1, g1, b1 = out.getpixel((45, 15))
        assert b1 > 200 and r1 < 60 and g1 < 60
        r2, g2, b2 = out.getpixel((75, 15))
        assert r2 > 245 and g2 > 245 and b2 > 245

    # Mode="P" transparent GIF (disposal=2): transparent background renders white.
    palette = [0, 0, 0, 255, 0, 0, 0, 0, 255] + [0] * (256 * 3 - 9)
    frames: list[Image.Image] = []
    for color_idx in (1, 2):
        frame = Image.new("P", (30, 30), 0)
        frame.putpalette(palette)
        for x in range(10, 20):
            for y in range(10, 20):
                frame.putpixel((x, y), color_idx)
        frames.append(frame)
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        transparency=0,
        disposal=2,
        duration=100,
        loop=0,
    )

    p_prepared, p_mime, p_montage = prepare_image_sync(buf.getvalue(), max_size=1280)
    assert p_montage is True
    assert p_mime == "image/jpeg"
    with Image.open(io.BytesIO(p_prepared)) as out:
        assert out.size == (120, 120)
        cr, cg, cb = out.getpixel((2, 2))
        assert cr > 240 and cg > 240 and cb > 240
        mr, mg, mb = out.getpixel((15, 15))
        assert mr > 200 and mg < 60 and mb < 60


def test_prepare_image_invalid_max_size_raises() -> None:
    raw = _make_static_jpeg()
    with pytest.raises(ValueError, match="max_size"):
        prepare_image_sync(raw, max_size=0)
    with pytest.raises(ValueError, match="max_size"):
        prepare_image_sync(raw, max_size=-10)


@pytest.fixture
async def db() -> Database:
    database = Database(":memory:")
    await database.connect()
    try:
        yield database
    finally:
        await database.close()


async def test_caption_caches_in_sqlite_and_normalizes(db: Database) -> None:
    fake_openai = _make_fake_openai(
        lambda _kwargs: _chat_response("  [一只\n  橘猫在睡觉]  ")
    )
    cfg = VisionConfig(enabled=True, api_key="sk-test", model="vision-test")
    captioner = ImageCaptioner(
        db,
        cfg,
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    await captioner.init()

    img_bytes = _make_static_jpeg()
    source = "base64://" + base64.b64encode(img_bytes).decode("ascii")

    first = await captioner.caption(source)
    second = await captioner.caption(source)
    assert first == "一只 橘猫在睡觉"
    assert second == "一只 橘猫在睡觉"
    assert len(fake_openai.chat.completions.calls) == 1

    row = await db.fetchone("SELECT caption FROM image_cache")
    assert row is not None
    assert row["caption"] == "一只 橘猫在睡觉"
    await captioner.close()


async def test_caption_deduplicates_concurrent_same_hash(db: Database) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    call_count = 0

    async def slow_handler(_kwargs: dict[str, Any]) -> Any:
        nonlocal call_count
        call_count += 1
        started.set()
        await release.wait()
        return _chat_response("同一张表情包")

    fake_openai = _make_fake_openai(slow_handler)
    cfg = VisionConfig(enabled=True, api_key="sk-test")
    captioner = ImageCaptioner(
        db,
        cfg,
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    await captioner.init()

    source = "data:image/jpeg;base64," + base64.b64encode(_make_static_jpeg()).decode(
        "ascii"
    )
    tasks = [asyncio.create_task(captioner.caption(source)) for _ in range(5)]
    await started.wait()
    release.set()
    results = await asyncio.gather(*tasks)

    assert results == ["同一张表情包"] * 5
    assert call_count == 1
    assert captioner._inflight == {}
    await captioner.close()


async def test_caption_streaming_aborts_when_exceeding_max_input_bytes(
    db: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vision, "MODEL_IMAGE_MAX_INPUT_BYTES", 2048)
    chunks_yielded = 0

    class _HugeStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal chunks_yielded
            for _ in range(100):
                chunks_yielded += 1
                yield b"x" * 1024

        async def aclose(self) -> None:
            return None

    transport = httpx.MockTransport(
        lambda _request: httpx.Response(200, stream=_HugeStream())
    )
    http_client = httpx.AsyncClient(transport=transport)
    fake_openai = _make_fake_openai(lambda _kwargs: _chat_response("should not run"))
    cfg = VisionConfig(enabled=True, api_key="sk-test")
    captioner = ImageCaptioner(
        db,
        cfg,
        http_client=http_client,
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    await captioner.init()

    result = await captioner.caption("https://cdn.example.invalid/huge.jpg")
    assert result is None
    assert chunks_yielded <= 3
    assert len(fake_openai.chat.completions.calls) == 0

    await http_client.aclose()
    await captioner.close()


async def test_caption_retries_transient_error_and_falls_back_gracefully(
    db: Database,
) -> None:
    attempts = 0
    dummy_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    def flaky_handler(_kwargs: dict[str, Any]) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise openai.APIConnectionError(request=dummy_request)
        return _chat_response("重试后成功")

    fake_flaky = _make_fake_openai(flaky_handler)
    cfg = VisionConfig(enabled=True, api_key="sk-test")
    captioner = ImageCaptioner(
        db,
        cfg,
        openai_client=fake_flaky,
        retry_wait=wait_none(),
    )
    await captioner.init()

    gif_source = "base64://" + base64.b64encode(
        _make_animated_gif([(255, 0, 0), (0, 255, 0), (0, 0, 255)])
    ).decode("ascii")
    res = await captioner.caption(gif_source)
    assert res == "重试后成功"
    assert attempts == 2
    sent_prompt = fake_flaky.chat.completions.calls[-1]["messages"][0]["content"][0][
        "text"
    ]
    assert "4×4" in sent_prompt

    def always_fail(_kwargs: dict[str, Any]) -> Any:
        raise openai.APIConnectionError(request=dummy_request)

    failing_captioner = ImageCaptioner(
        db,
        cfg,
        openai_client=_make_fake_openai(always_fail),
        retry_wait=wait_none(),
    )
    other_source = "base64://" + base64.b64encode(
        _make_static_jpeg(color=(10, 20, 30))
    ).decode("ascii")
    assert await failing_captioner.caption(other_source) is None
    await captioner.close()


async def test_caption_disabled_or_missing_api_key_and_file_uri(
    db: Database,
    tmp_path: Path,
) -> None:
    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(_make_static_jpeg())

    fake_openai = _make_fake_openai(lambda _kwargs: _chat_response("本地文件图片"))

    disabled = ImageCaptioner(
        db,
        VisionConfig(enabled=False, api_key="sk-test"),
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    await disabled.init()
    assert await disabled.caption(img_path.as_uri()) is None
    assert len(fake_openai.chat.completions.calls) == 0

    no_key = ImageCaptioner(
        db,
        VisionConfig(enabled=True, api_key="   "),
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    assert await no_key.caption(img_path.as_uri()) is None
    assert len(fake_openai.chat.completions.calls) == 0

    enabled = ImageCaptioner(
        db,
        VisionConfig(enabled=True, api_key="sk-test"),
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    assert await enabled.caption(img_path.as_uri()) == "本地文件图片"
    assert len(fake_openai.chat.completions.calls) == 1
    await enabled.close()


async def test_caption_provider_compat_opencode_go_effort_and_extra_body(
    db: Database,
) -> None:
    cfg = VisionConfig(
        enabled=True,
        base_url="https://opencode.ai/zen/go/v1",
        api_key="sk-vision-oc",
        model="deepseek-v4.1-flash",
        reasoning_effort="low",
        custom_headers={"X-Custom": "vision-ok"},
        extra_body={"thinking": {"type": "enabled"}},
    )
    # Verify owned AsyncOpenAI applies URL rewrite and default headers.
    owned = ImageCaptioner(db, cfg, retry_wait=wait_none())
    try:
        internal = owned._get_openai_client()
        assert (
            str(internal.base_url).rstrip("/")
            == "https://opencode.ai/inference/go/openai/v1"
        )
        assert internal.default_headers["User-Agent"] == "spectra-bot/0.1.0"
        assert internal.default_headers["X-Custom"] == "vision-ok"
    finally:
        await owned.close()

    # Verify on real AsyncOpenAI + httpx.MockTransport wire payload and headers.
    captured_requests: list[tuple[httpx.Request, dict[str, Any]]] = []

    def wire_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append((request, json.loads(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-vision-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "deepseek-v4.1-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "一只蓝猫"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    wire_http = httpx.AsyncClient(transport=httpx.MockTransport(wire_handler))
    try:
        probe = ImageCaptioner(db, cfg, retry_wait=wait_none())
        wire_sdk = AsyncOpenAI(
            api_key=cfg.api_key,
            base_url=probe.compat.base_url,
            default_headers=dict(probe.compat.default_headers),
            http_client=wire_http,
            max_retries=0,
        )
        captioner = ImageCaptioner(
            db,
            cfg,
            openai_client=wire_sdk,
            retry_wait=wait_none(),
        )
        await captioner.init()
        source = "base64://" + base64.b64encode(_make_static_jpeg()).decode("ascii")
        caption = await captioner.caption(source)
        assert caption == "一只蓝猫"

        assert len(captured_requests) == 1
        req, body = captured_requests[0]
        assert (
            str(req.url)
            == "https://opencode.ai/inference/go/openai/v1/chat/completions"
        )
        assert req.headers["x-opencode-session"] == "spectra:vision"
        assert req.headers["user-agent"] == "spectra-bot/0.1.0"
        assert req.headers["x-custom"] == "vision-ok"
        assert body["model"] == "deepseek-v4.1-flash"
        assert body["reasoning_effort"] == "low"
        assert body["thinking"] == {"type": "enabled"}
        await captioner.close()
    finally:
        await wire_http.aclose()


async def test_caption_custom_prompts_and_whitespace_fallback(db: Database) -> None:
    static_src = "base64://" + base64.b64encode(
        _make_static_jpeg(color=(12, 34, 56))
    ).decode("ascii")
    gif_src = "base64://" + base64.b64encode(
        _make_animated_gif([(255, 0, 0), (0, 255, 0), (0, 0, 255)], size=(32, 24))
    ).decode("ascii")

    # 1. Custom prompt & custom montage note.
    fake_custom = _make_fake_openai(lambda _kwargs: _chat_response("自定义描述"))
    custom_cap = ImageCaptioner(
        db,
        VisionConfig(
            enabled=True,
            api_key="sk-test",
            prompt="  自定义静态提示词  ",
            montage_prompt_note="  自定义动图补充说明  ",
        ),
        openai_client=fake_custom,
        retry_wait=wait_none(),
    )
    await custom_cap.init()
    assert await custom_cap.caption(static_src) == "自定义描述"
    assert await custom_cap.caption(gif_src) == "自定义描述"

    static_prompt = fake_custom.chat.completions.calls[0]["messages"][0]["content"][0][
        "text"
    ]
    gif_prompt = fake_custom.chat.completions.calls[1]["messages"][0]["content"][0][
        "text"
    ]
    assert static_prompt == "自定义静态提示词"
    assert gif_prompt == "自定义静态提示词\n自定义动图补充说明"
    await custom_cap.close()

    # 2. Whitespace-only prompt & montage note fall back to canonical defaults.
    static_src2 = "base64://" + base64.b64encode(
        _make_static_jpeg(color=(99, 88, 77))
    ).decode("ascii")
    gif_src2 = "base64://" + base64.b64encode(
        _make_animated_gif([(10, 20, 30), (40, 50, 60), (70, 80, 90)], size=(32, 24))
    ).decode("ascii")
    fake_fallback = _make_fake_openai(lambda _kwargs: _chat_response("回退默认描述"))
    fallback_cap = ImageCaptioner(
        db,
        VisionConfig(
            enabled=True,
            api_key="sk-test",
            prompt="   \n  ",
            montage_prompt_note="  \t ",
        ),
        openai_client=fake_fallback,
        retry_wait=wait_none(),
    )
    assert await fallback_cap.caption(static_src2) == "回退默认描述"
    assert await fallback_cap.caption(gif_src2) == "回退默认描述"

    fallback_static_prompt = fake_fallback.chat.completions.calls[0]["messages"][0][
        "content"
    ][0]["text"]
    fallback_gif_prompt = fake_fallback.chat.completions.calls[1]["messages"][0][
        "content"
    ][0]["text"]
    assert fallback_static_prompt == DEFAULT_VISION_PROMPT
    assert (
        fallback_gif_prompt == f"{DEFAULT_VISION_PROMPT}\n{DEFAULT_MONTAGE_PROMPT_NOTE}"
    )
    await fallback_cap.close()


async def test_load_image_bytes_and_analyze_image_bytes(db: Database) -> None:
    assert vision.ANIMATED_MONTAGE_GRID == 4
    assert vision.ANIMATED_MONTAGE_FRAME_COUNT == 16

    jpeg_bytes = _make_static_jpeg(64, 48, color=(12, 34, 56))
    gif_bytes = _make_animated_gif(
        [(255, 0, 0), (0, 255, 0), (0, 0, 255)], size=(32, 24)
    )
    source = "base64://" + base64.b64encode(jpeg_bytes).decode("ascii")

    # load_image_bytes works even when config.enabled is False.
    disabled_cap = ImageCaptioner(db, VisionConfig(enabled=False, api_key=""))
    assert await disabled_cap.load_image_bytes(source) == jpeg_bytes
    assert await disabled_cap.analyze_image_bytes(jpeg_bytes, prompt="p") is None
    await disabled_cap.close()

    # analyze_image_bytes preserves raw JSON braces and controls montage note.
    fake_openai = _make_fake_openai(
        lambda _kwargs: _chat_response('  {"mood": "[开心]"}  ')
    )
    cap = ImageCaptioner(
        db,
        VisionConfig(enabled=True, api_key="sk-test"),
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    await cap.init()
    raw_json = await cap.analyze_image_bytes(jpeg_bytes, prompt="输出JSON")
    assert raw_json == '{"mood": "[开心]"}'

    await cap.analyze_image_bytes(
        gif_bytes, prompt="分析动图", include_montage_note=True
    )
    await cap.analyze_image_bytes(
        gif_bytes, prompt="分析动图", include_montage_note=False
    )
    p_with = fake_openai.chat.completions.calls[1]["messages"][0]["content"][0]["text"]
    p_without = fake_openai.chat.completions.calls[2]["messages"][0]["content"][0][
        "text"
    ]
    assert "4×4" in p_with
    assert p_without == "分析动图"
    await cap.close()


async def test_image_cache_migration_v1_to_v2(db: Database) -> None:
    """Upgrading v1 image_cache adds new columns and invalidates stale rows."""
    await db.migrate("image_cache", vision._MIGRATIONS[:1])
    img_bytes = _make_static_jpeg(color=(42, 84, 126))
    digest = vision.hashlib.sha256(img_bytes).hexdigest()
    await db.execute(
        "INSERT INTO image_cache (sha256, caption, updated_at) VALUES (?, ?, ?)",
        (digest, "旧版缓存描述", 1700000000),
    )

    fake_openai = _make_fake_openai(
        lambda _kwargs: _chat_response(
            '{"category": "meme", "summary": "新版梗图描述", "ocr_text": "离谱"}'
        )
    )
    cap = ImageCaptioner(
        db,
        VisionConfig(enabled=True, api_key="sk-test"),
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    await cap.init()

    # Migrated v1 row has empty defaults before refresh.
    row_before = await db.fetchone(
        "SELECT category, ocr_text, prompt_hash FROM image_cache WHERE sha256 = ?",
        (digest,),
    )
    assert row_before is not None
    assert row_before["category"] == ""
    assert row_before["ocr_text"] == ""
    assert row_before["prompt_hash"] == ""

    # Reading via analyze_inbound_image detects prompt_hash mismatch and refreshes.
    source = "base64://" + base64.b64encode(img_bytes).decode("ascii")
    result = await cap.analyze_inbound_image(source)
    assert result == ImageCaptionResult(
        category="meme", summary="新版梗图描述", ocr_text="离谱"
    )
    assert len(fake_openai.chat.completions.calls) == 1

    row_after = await db.fetchone(
        "SELECT caption, category, ocr_text, prompt_hash "
        "FROM image_cache WHERE sha256 = ?",
        (digest,),
    )
    assert row_after is not None
    assert row_after["caption"] == "新版梗图描述"
    assert row_after["category"] == "meme"
    assert row_after["ocr_text"] == "离谱"
    assert len(str(row_after["prompt_hash"])) == 16
    await cap.close()


async def test_analyze_inbound_image_four_categories_and_degradation(
    db: Database,
) -> None:
    """Verify 4-category JSON parsing, aliases, fences, fallback, and format_tag."""
    responses = iter(
        [
            '{"category": "sticker", "summary": "流泪猫猫头崩溃委屈", '
            '"ocr_text": "我裂开了"}',
            '{"category": "emoji", "summary": "狗子斜眼笑", "ocr_text": ""}',
            '```json\n{"category": "meme", "summary": "熊猫头无奈摊手", '
            '"ocr_text": "我裂开了"}\n```',
            '{"category": "nsfw", "summary": "二次元泳装插画", "ocr_text": ""}',
            '{"category": "other", "summary": "游戏结算面板", '
            '"ocr_text": "MVP 12/1/8"}',
            '{"category": "unknown_type", "summary": "街角咖啡馆照片", "ocr_text": ""}',
            "纯文本降级描述（非 JSON）",
        ]
    )
    fake_openai = _make_fake_openai(lambda _kwargs: _chat_response(next(responses)))
    cap = ImageCaptioner(
        db,
        VisionConfig(enabled=True, api_key="sk-test"),
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    await cap.init()

    def _src(c: tuple[int, int, int]) -> str:
        return "base64://" + base64.b64encode(_make_static_jpeg(color=c)).decode(
            "ascii"
        )

    sticker = await cap.analyze_inbound_image(_src((16, 17, 18)))
    assert sticker == ImageCaptionResult(
        category="sticker", summary="流泪猫猫头崩溃委屈", ocr_text="我裂开了"
    )
    assert sticker.format_tag() == "[表情包: 流泪猫猫头崩溃委屈（配字：我裂开了）]"
    # OCR already contained in summary is not duplicated.
    assert (
        ImageCaptionResult(
            category="sticker",
            summary="流泪猫猫头配字我裂开了",
            ocr_text="我裂开了",
        ).format_tag()
        == "[表情包: 流泪猫猫头配字我裂开了]"
    )
    assert (
        ImageCaptionResult(
            category="sticker", summary="", ocr_text="破防了"
        ).format_tag()
        == "[表情包: 破防了]"
    )
    assert (
        ImageCaptionResult(category="sticker", summary="", ocr_text="").format_tag()
        == "[表情包]"
    )
    # Alias ("emoji") normalizes to "sticker".
    sticker_alias = await cap.analyze_inbound_image(_src((19, 20, 21)))
    assert sticker_alias == ImageCaptionResult(
        category="sticker", summary="狗子斜眼笑", ocr_text=""
    )
    assert sticker_alias.format_tag() == "[表情包: 狗子斜眼笑]"

    meme = await cap.analyze_inbound_image(_src((1, 2, 3)))
    assert meme == ImageCaptionResult(
        category="meme", summary="熊猫头无奈摊手", ocr_text="我裂开了"
    )
    assert meme.format_tag() == "[梗图: 熊猫头无奈摊手（配字：我裂开了）]"
    # OCR already contained in summary is not duplicated.
    assert (
        ImageCaptionResult(
            category="meme", summary="熊猫头写着我裂开了", ocr_text="我裂开了"
        ).format_tag()
        == "[梗图: 熊猫头写着我裂开了]"
    )
    assert (
        ImageCaptionResult(category="meme", summary="", ocr_text="").format_tag()
        == "[梗图]"
    )

    nsfw = await cap.analyze_inbound_image(_src((4, 5, 6)))
    assert nsfw == ImageCaptionResult(
        category="nsfw", summary="二次元泳装插画", ocr_text=""
    )
    assert nsfw.format_tag(nsfw_mode="sanitized") == "[擦边/色图: 二次元泳装插画]"
    assert nsfw.format_tag(nsfw_mode="raw") == "[擦边/色图: 二次元泳装插画]"
    assert nsfw.format_tag(nsfw_mode="placeholder") == "[擦边/色图]"
    assert (
        ImageCaptionResult(category="nsfw", summary="").format_tag(
            nsfw_mode="sanitized"
        )
        == "[擦边/色图]"
    )

    other = await cap.analyze_inbound_image(_src((7, 8, 9)))
    assert other == ImageCaptionResult(
        category="other", summary="游戏结算面板", ocr_text="MVP 12/1/8"
    )
    assert other.format_tag() == "[图片: 游戏结算面板（图中文字：MVP 12/1/8）]"
    assert (
        ImageCaptionResult(category="other", summary="", ocr_text="").format_tag()
        == "[图片]"
    )

    unknown = await cap.analyze_inbound_image(_src((10, 11, 12)))
    assert unknown == ImageCaptionResult(
        category="other", summary="街角咖啡馆照片", ocr_text=""
    )
    assert unknown.format_tag() == "[图片: 街角咖啡馆照片]"

    plain = await cap.analyze_inbound_image(_src((13, 14, 15)))
    assert plain == ImageCaptionResult(
        category="other", summary="纯文本降级描述（非 JSON）", ocr_text=""
    )
    assert plain.format_tag() == "[图片: 纯文本降级描述（非 JSON）]"
    await cap.close()


async def test_analyze_inbound_image_prompt_hash_invalidation_and_fallback(
    db: Database,
) -> None:
    """Editing prompts invalidates cache; disabling typed mode falls back."""
    call_idx = 0

    def handler(_kwargs: dict[str, Any]) -> Any:
        nonlocal call_idx
        call_idx += 1
        return _chat_response(
            json.dumps(
                {
                    "category": "meme",
                    "summary": f"第{call_idx}次识别",
                    "ocr_text": "",
                },
                ensure_ascii=False,
            )
        )

    fake_openai = _make_fake_openai(handler)
    cfg = VisionConfig(enabled=True, api_key="sk-test")
    cap = ImageCaptioner(
        db,
        cfg,
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    await cap.init()

    source = "base64://" + base64.b64encode(
        _make_static_jpeg(color=(77, 88, 99))
    ).decode("ascii")

    # 1. First call populates cache; second identical call hits cache.
    r1 = await cap.analyze_inbound_image(source)
    r2 = await cap.analyze_inbound_image(source)
    assert r1 == r2 == ImageCaptionResult(category="meme", summary="第1次识别")
    assert call_idx == 1

    # 2. Editing meme_prompt changes prompt_hash -> immediate cache miss & refresh.
    cfg_edited = cfg.model_copy(update={"meme_prompt": "更强调吐槽和反转点"})
    cap2 = ImageCaptioner(
        db,
        cfg_edited,
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    r3 = await cap2.analyze_inbound_image(source)
    assert r3 == ImageCaptionResult(category="meme", summary="第2次识别")
    assert call_idx == 2
    sent_prompt = fake_openai.chat.completions.calls[-1]["messages"][0]["content"][0][
        "text"
    ]
    assert "更强调吐槽和反转点" in sent_prompt

    # 2b. Editing sticker_prompt also changes prompt_hash -> cache miss & refresh.
    cfg_sticker_edited = cfg_edited.model_copy(
        update={"sticker_prompt": "强调角色神态和斗图情绪"}
    )
    cap2b = ImageCaptioner(
        db,
        cfg_sticker_edited,
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    r4 = await cap2b.analyze_inbound_image(source)
    assert r4 == ImageCaptionResult(category="meme", summary="第3次识别")
    assert call_idx == 3
    sent_prompt_sticker = fake_openai.chat.completions.calls[-1]["messages"][0][
        "content"
    ][0]["text"]
    assert "强调角色神态和斗图情绪" in sent_prompt_sticker

    # 3. Disabling typed classification delegates to legacy caption().
    fake_legacy = _make_fake_openai(lambda _kwargs: _chat_response("传统通用描述"))
    cap_disabled = ImageCaptioner(
        db,
        VisionConfig(
            enabled=True,
            api_key="sk-test",
            enable_typed_classification=False,
        ),
        openai_client=fake_legacy,
        retry_wait=wait_none(),
    )
    r_legacy = await cap_disabled.analyze_inbound_image(source)
    assert r_legacy == ImageCaptionResult(category="other", summary="传统通用描述")
    assert len(fake_legacy.chat.completions.calls) == 1
    assert (
        fake_legacy.chat.completions.calls[0]["messages"][0]["content"][0]["text"]
        == DEFAULT_VISION_PROMPT
    )

    await cap.close()
    await cap2.close()
    await cap2b.close()
    await cap_disabled.close()


async def test_default_typed_vision_prompts_invariants(db: Database) -> None:
    """Verify refined 4-category vision prompts and assembled typed prompt."""
    # 1. Classify prompt: content intent > screenshot shell, joke-free info -> other,
    #    plus Chinese quote guidance to prevent unescaped ASCII quotes breaking JSON.
    assert "内容核心意图" in DEFAULT_VISION_CLASSIFY_PROMPT
    assert "画面外壳形态" in DEFAULT_VISION_CLASSIFY_PROMPT
    assert "无明显笑点包袱" in DEFAULT_VISION_CLASSIFY_PROMPT
    assert "「」" in DEFAULT_VISION_CLASSIFY_PROMPT
    assert "避免使用英文双引号" in DEFAULT_VISION_CLASSIFY_PROMPT
    for token in (
        '"sticker"',
        '"meme"',
        '"nsfw"',
        '"other"',
        "category",
        "summary",
        "ocr_text",
    ):
        assert token in DEFAULT_VISION_CLASSIFY_PROMPT

    # 2. Meme prompt: pure narrative stop-at-punchline style, no analytical tail,
    #    no 1st-person/commentary, no UI noise, summary/ocr_text split, Chinese quotes.
    assert "白话" in DEFAULT_VISION_MEME_PROMPT
    assert "不要再解释为什么好笑" in DEFAULT_VISION_MEME_PROMPT
    assert "不要追加分析、总结或评价" in DEFAULT_VISION_MEME_PROMPT
    assert "示例：" in DEFAULT_VISION_MEME_PROMPT
    assert "第一人称" in DEFAULT_VISION_MEME_PROMPT
    for ui_token in ("手机状态栏", "互动计数", "固定界面按钮"):
        assert ui_token in DEFAULT_VISION_MEME_PROMPT
    assert "ocr_text" in DEFAULT_VISION_MEME_PROMPT
    assert "summary" in DEFAULT_VISION_MEME_PROMPT
    assert "不要大段重复原文" in DEFAULT_VISION_MEME_PROMPT
    assert "避免使用英文双引号" in DEFAULT_VISION_MEME_PROMPT
    assert "黑色幽默" not in DEFAULT_VISION_MEME_PROMPT
    assert "预期落差反转" not in DEFAULT_VISION_MEME_PROMPT

    # 3. Other prompt: no status bar, counts, fixed menu buttons, or watermark;
    #    explicit summary/ocr_text division of labor.
    for ui_token in ("手机状态栏", "固定菜单按钮", "点赞", "评论数", "水印"):
        assert ui_token in DEFAULT_VISION_OTHER_PROMPT
    assert "ocr_text" in DEFAULT_VISION_OTHER_PROMPT
    assert "summary" in DEFAULT_VISION_OTHER_PROMPT
    assert "重复抄写" in DEFAULT_VISION_OTHER_PROMPT

    # 4. Sticker prompt: keeps 20~35 char guidance and ocr_text/summary split.
    assert "20~35" in DEFAULT_VISION_STICKER_PROMPT
    assert "ocr_text" in DEFAULT_VISION_STICKER_PROMPT
    assert "summary" in DEFAULT_VISION_STICKER_PROMPT

    # 5. _build_typed_prompt integrates all refined defaults cleanly and changes hash
    #    relative to the previous analytical meme prompt.
    cap = ImageCaptioner(db, VisionConfig(enabled=True, api_key="sk-test"))
    static_prompt = cap._build_typed_prompt(is_montage=False)
    for part in (
        DEFAULT_VISION_CLASSIFY_PROMPT,
        DEFAULT_VISION_STICKER_PROMPT,
        DEFAULT_VISION_MEME_PROMPT,
        DEFAULT_VISION_NSFW_PROMPT,
        DEFAULT_VISION_OTHER_PROMPT,
    ):
        assert part in static_prompt
    montage_prompt = cap._build_typed_prompt(is_montage=True)
    assert montage_prompt == f"{static_prompt}\n{DEFAULT_MONTAGE_PROMPT_NOTE}"
    prev_meme_cap = ImageCaptioner(
        db,
        VisionConfig(
            enabled=True,
            api_key="sk-test",
            meme_prompt=(
                "用自然简洁的白话概括梗图的铺垫与笑点（约 30~60 字），"
                "严禁使用“制造黑色幽默/以预期落差反转/反讽某某现象”这类影评或论文解析腔。"
            ),
        ),
    )
    assert cap._typed_prompt_hash() != prev_meme_cap._typed_prompt_hash()
    await prev_meme_cap.close()
    await cap.close()


async def test_typed_prompt_hash_invalidates_pre_pr95_cache(db: Database) -> None:
    """Refined defaults deterministically change prompt_hash so old cache misses."""
    old_cfg = VisionConfig(
        enabled=True,
        api_key="sk-test",
        classify_prompt=(
            "请先判断这张图片的类别，仅可归类为以下四类之一：\n"
            '- "sticker"（聊天斗图/情绪回应表情包）；\n'
            '- "meme"（搞笑梗图）；\n'
            '- "nsfw"（色图、擦边图）；\n'
            '- "other"（其他图片）。'
        ),
        sticker_prompt=(
            "用 20~35 字简短描述表情包的主体形象、神态或动作、"
            "传递的情绪态度与图中配字。"
        ),
        meme_prompt=(
            "重点提炼笑点、梗文化或反转点、情绪态度与图内关键配字（约 30~60 字）。"
        ),
        other_prompt=(
            "若为游戏界面、聊天记录、公告新闻或报错等信息截图，"
            "优先完整准确提取关键文字。"
        ),
    )
    new_cfg = VisionConfig(enabled=True, api_key="sk-test")

    old_cap = ImageCaptioner(db, old_cfg, retry_wait=wait_none())
    new_cap_a = ImageCaptioner(db, new_cfg, retry_wait=wait_none())
    fake_openai = _make_fake_openai(
        lambda _kwargs: _chat_response(
            '{"category": "meme", "summary": "新版白话梗图描述", '
            '"ocr_text": "关键原句"}'
        )
    )
    new_cap_b = ImageCaptioner(
        db,
        new_cfg,
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    await new_cap_b.init()

    old_hash = old_cap._typed_prompt_hash()
    new_hash_a = new_cap_a._typed_prompt_hash()
    new_hash_b = new_cap_b._typed_prompt_hash()
    assert len(new_hash_a) == 16
    assert new_hash_a == new_hash_b
    assert new_hash_a != old_hash

    # Seed image_cache with a row written under old_hash; new_cap_b must refresh it.
    img_bytes = _make_static_jpeg(color=(55, 66, 77))
    digest = vision.hashlib.sha256(img_bytes).hexdigest()
    await db.execute(
        "INSERT INTO image_cache "
        "(sha256, caption, category, ocr_text, prompt_hash, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (digest, "旧解析腔缓存", "other", "", old_hash, 1700000000),
    )

    source = "base64://" + base64.b64encode(img_bytes).decode("ascii")
    result = await new_cap_b.analyze_inbound_image(source)
    assert result == ImageCaptionResult(
        category="meme", summary="新版白话梗图描述", ocr_text="关键原句"
    )
    assert len(fake_openai.chat.completions.calls) == 1

    row = await db.fetchone(
        "SELECT caption, category, ocr_text, prompt_hash "
        "FROM image_cache WHERE sha256 = ?",
        (digest,),
    )
    assert row is not None
    assert row["caption"] == "新版白话梗图描述"
    assert row["category"] == "meme"
    assert row["ocr_text"] == "关键原句"
    assert row["prompt_hash"] == new_hash_b

    await old_cap.close()
    await new_cap_a.close()
    await new_cap_b.close()


def test_parse_typed_caption_valid_and_plain_text() -> None:
    """Normal JSON parses cleanly; true plain text still degrades to other."""
    valid_raw = (
        '{"category": "meme", '
        '"summary": "主人在门口贴了小心恶犬的牌子，门后小狗却躲在猫身后发抖。", '
        '"ocr_text": "小心恶犬"}'
    )
    res, checklist = _parse_typed_caption_and_checklist(valid_raw)
    assert res == ImageCaptionResult(
        category="meme",
        summary="主人在门口贴了小心恶犬的牌子，门后小狗却躲在猫身后发抖。",
        ocr_text="小心恶犬",
    )
    assert checklist == []

    plain_res, plain_checklist = _parse_typed_caption_and_checklist(
        "一只橘猫趴在窗台晒太阳"
    )
    assert plain_res == ImageCaptionResult(
        category="other",
        summary="一只橘猫趴在窗台晒太阳",
        ocr_text="",
    )
    assert plain_checklist == []


def test_parse_typed_caption_salvages_unescaped_quotes_in_summary_and_ocr() -> None:
    """Unescaped ASCII quotes in summary/ocr_text are salvaged without losing meme."""
    # Case 1: Production-like unescaped ASCII quotes inside summary.
    raw_summary_quotes = (
        '{"category": "meme", '
        '"summary": "帖主问"狗遇上未知生物"会怎样，'
        '楼下晒出自家小狗躲在猫后面的照片。", '
        '"ocr_text": "狗遇上未知生物"}'
    )
    res1, cl1 = _parse_typed_caption_and_checklist(raw_summary_quotes)
    assert res1 == ImageCaptionResult(
        category="meme",
        summary='帖主问"狗遇上未知生物"会怎样，楼下晒出自家小狗躲在猫后面的照片。',
        ocr_text="狗遇上未知生物",
    )
    assert cl1 == []

    # Case 2: Unescaped quotes in ocr_text, plus mixed escaped \" and bare " in both.
    raw_both_quotes = (
        "```json\n"
        '{"category": "meme", '
        '"summary": "老板说\\"公司就是家\\"，员工回复"那我先睡了"并躺平。", '
        '"ocr_text": "老板：\\"公司就是家\\"\\n员工："那我先睡了""}\n'
        "```"
    )
    res2, cl2 = _parse_typed_caption_and_checklist(raw_both_quotes)
    assert res2 == ImageCaptionResult(
        category="meme",
        summary='老板说"公司就是家"，员工回复"那我先睡了"并躺平。',
        ocr_text='老板："公司就是家" 员工："那我先睡了"',
    )
    assert cl2 == []

    # Case 3: Bare newline inside summary alongside unescaped quotes.
    raw_newline = (
        '{"category": "meme", '
        '"summary": "第一句说"小心恶犬"\n第二句小狗躲猫身后。", '
        '"ocr_text": "小心恶犬"}'
    )
    res3, cl3 = _parse_typed_caption_and_checklist(raw_newline)
    assert res3 == ImageCaptionResult(
        category="meme",
        summary='第一句说"小心恶犬" 第二句小狗躲猫身后。',
        ocr_text="小心恶犬",
    )
    assert cl3 == []


def test_parse_typed_caption_salvages_quotes_while_preserving_checklist() -> None:
    """Salvage keeps a valid trailing checklist intact."""
    raw_with_checklist = (
        '{"category": "meme", '
        '"summary": "角色举着写有"必胜"的牌子却一脸慌张。", '
        '"ocr_text": "必胜", '
        '"checklist": [{"candidate_id": 7, "check": "红色蝴蝶结", "passed": true}]}'
    )
    res, checklist = _parse_typed_caption_and_checklist(raw_with_checklist)
    assert res == ImageCaptionResult(
        category="meme",
        summary='角色举着写有"必胜"的牌子却一脸慌张。',
        ocr_text="必胜",
    )
    assert checklist == [{"candidate_id": 7, "check": "红色蝴蝶结", "passed": True}]


@pytest.mark.parametrize(
    "malformed_raw",
    [
        '{"category": "meme", "summary": "截断',
        '```json\n{"category": "meme", "summary": "围栏内截断',
        (
            '{"category": "meme", "summary": "ok", "ocr_text": "", '
            '"checklist": [{"candidate_id": 1, broken'
        ),
        '{"category": "meme", "summary": "a", "ocr_text": "b", "extra": [}',
    ],
)
def test_parse_typed_caption_rejects_broken_json_objects(malformed_raw: str) -> None:
    """Malformed JSON objects must return (None, []) instead of degrading to other."""
    res, checklist = _parse_typed_caption_and_checklist(malformed_raw)
    assert res is None
    assert checklist == []


async def test_analyze_inbound_image_does_not_cache_broken_json(db: Database) -> None:
    """End-to-end typed captioning must not pollute image_cache on broken JSON."""
    broken_payload = '{"category": "meme", "summary": "截断了一半没有闭合'
    fake_openai = _make_fake_openai(lambda _kwargs: _chat_response(broken_payload))
    cap = ImageCaptioner(
        db,
        VisionConfig(enabled=True, api_key="sk-test"),
        openai_client=fake_openai,
        retry_wait=wait_none(),
    )
    await cap.init()

    img_bytes = _make_static_jpeg(color=(88, 99, 111))
    digest = vision.hashlib.sha256(img_bytes).hexdigest()
    source = "base64://" + base64.b64encode(img_bytes).decode("ascii")

    result = await cap.analyze_inbound_image(source)
    assert result is None
    assert len(fake_openai.chat.completions.calls) == 1

    cached = await db.fetchone(
        "SELECT sha256, caption, category FROM image_cache WHERE sha256 = ?",
        (digest,),
    )
    assert cached is None
    await cap.close()
