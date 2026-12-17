"""Unit tests for spectra.stickers."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from spectra.config import StickerConfig
from spectra.db import Database
from spectra.embedding import EmbeddingResult, pack_normalized_vector
from spectra.stickers import (
    StickerStore,
    build_collect_sticker_tool,
    clean_meme_stem,
    extract_sticker_queries,
    load_sticker_base64_uri,
)


def _make_png(color: tuple[int, int, int], *, pattern: int = 0) -> bytes:
    img = Image.new("RGB", (24, 24), color)
    for x in range(24):
        for y in range(24):
            if (x + y * (pattern + 1)) % 3 == 0:
                img.putpixel((x, y), ((color[0] + 40 * (pattern + 1)) % 256, 30, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_gif() -> bytes:
    frames = [Image.new("RGB", (16, 16), (i * 80, 40, 120)) for i in range(3)]
    buf = io.BytesIO()
    frames[0].save(
        buf, format="GIF", save_all=True, append_images=frames[1:], duration=60
    )
    return buf.getvalue()


class _FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def embed_one(
        self,
        text: str,
        *,
        scene: str = "",
        text_type: str | None = None,
        dimensions: int | None = None,
    ) -> EmbeddingResult:
        self.calls.append(text)
        vec = [1.0, 0.0] if ("害羞" in text or "脸红" in text) else [0.0, 1.0]
        blob, dim = pack_normalized_vector(vec)
        return EmbeddingResult(blob=blob, dimension=dim, model_tag="fake-emb:2")


class _FakeCaptioner:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    async def analyze_image_bytes(self, raw_bytes: bytes, *, prompt: str) -> str | None:
        _ = raw_bytes
        self.prompts.append(prompt)
        return self._responses.pop(0) if self._responses else None


def test_extract_sticker_queries_safety() -> None:
    assert extract_sticker_queries("&&害羞脸红&&") == ("", ["害羞脸红"])
    assert extract_sticker_queries("嘿嘿真不好意思\n&&害羞脸红&&") == (
        "嘿嘿真不好意思",
        ["害羞脸红"],
    )
    assert extract_sticker_queries("太棒啦 &&开心鼓掌&&") == ("太棒啦", ["开心鼓掌"])

    # Code blocks and inline code with `&&` must never be touched.
    code_reply = (
        "看这段代码：\n```js\nif (a && b && c) return 1;\n```\n"
        "或者 `x && y && z`\n&&点头赞同&&"
    )
    cleaned, queries = extract_sticker_queries(code_reply)
    assert "if (a && b && c) return 1;" in cleaned
    assert "`x && y && z`" in cleaned
    assert queries == ["点头赞同"]

    # Mid-sentence && in prose is preserved; dedup + max_queries respected.
    prose = "条件 A && B && C 成立\n&&摸头&&\n&&摸头&&\n&&抱抱&&"
    c2, q2 = extract_sticker_queries(prose, max_queries=2)
    assert "条件 A && B && C 成立" in c2
    assert q2 == ["摸头", "抱抱"]


async def test_sticker_store_crud_reembed_cooldown_and_disabled(tmp_path: Path) -> None:
    embedder = _FakeEmbedder()
    cfg = StickerConfig(
        storage_dir=tmp_path / "stickers",
        cooldown_seconds=600,
        cooldown_min_factor=0.25,
        min_similarity=0.1,
    )
    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(db, cfg, embedding_client=embedder)  # type: ignore[arg-type]
        await store.init()
        assert await store.has_enabled_stickers(group_id="100", user_id="200") is False

        rec1, st1 = await store.add_sticker_bytes(
            _make_png((10, 20, 30), pattern=1),
            description="害羞脸红捂脸",
            emotion_tags=["害羞"],
            category="shy",
            use_vlm=False,
        )
        assert st1 == "added" and rec1 is not None
        assert load_sticker_base64_uri(rec1, storage_dir=cfg.storage_dir) is not None
        assert await store.has_enabled_stickers(group_id="100", user_id="200") is True

        # Exact duplicate skipped; update_sticker recomputes embedding.
        _, st_dup = await store.add_sticker_bytes(
            _make_png((10, 20, 30), pattern=1), description="dup", use_vlm=False
        )
        assert st_dup == "skipped"
        calls_before = len(embedder.calls)
        updated = await store.update_sticker(
            rec1.id, description="温柔摸头安慰抱抱", emotion_tags=["安慰"]
        )
        assert updated is not None and updated.description == "温柔摸头安慰抱抱"
        assert len(embedder.calls) == calls_before + 1
        assert updated.embedding != rec1.embedding

        # Cooldown factor decays score right after use and recovers linearly.
        await store.record_used([rec1.id], now=1000)
        hits_cool = await store.search_stickers(
            "摸头安慰", group_id="100", user_id="200", now=1000
        )
        hits_half = await store.search_stickers(
            "摸头安慰", group_id="100", user_id="200", now=1300
        )
        assert hits_cool[0].cooldown_factor == pytest.approx(0.25)
        assert hits_half[0].cooldown_factor == pytest.approx(0.625)

        # Disabled stickers are hidden from recall & has_enabled_stickers.
        await store.update_sticker(rec1.id, enabled=False)
        assert await store.has_enabled_stickers(group_id="100", user_id="200") is False
        assert (
            await store.search_stickers(
                "摸头安慰", group_id="100", user_id="200", now=2000
            )
            == []
        )
        assert len(await store.list_stickers(include_disabled=True)) == 1
        assert len(await store.list_stickers(include_disabled=False)) == 0

        # Delete removes row and unreferenced disk file.
        assert await asyncio.to_thread(Path(rec1.file_path).is_file)
        assert await store.delete_sticker(rec1.id) is True
        assert not await asyncio.to_thread(Path(rec1.file_path).exists)

        # Reserved collect_sticker stub tool returns clean JSON error.
        tool = build_collect_sticker_tool(store, group_id="100", user_id="200")
        assert tool.name == "collect_sticker"
        tool_out = json.loads(await tool.handler(description="test"))
        assert tool_out["ok"] is False


async def test_import_meme_pack_and_fast_skip(tmp_path: Path) -> None:
    assert clean_meme_stem("0006_一切都好 1") == "一切都好"
    pack_dir = tmp_path / "blue-fat-fish-meme-pack"
    cat_dir = pack_dir / "memes" / "安慰"
    cat_dir.mkdir(parents=True)
    (pack_dir / "manifest.json").write_text(
        json.dumps({"pack_id": "blue-fat-fish", "categories": {"安慰": "温柔鼓励"}}),
        encoding="utf-8",
    )
    (cat_dir / "0006_一切都好 1.gif").write_bytes(_make_gif())
    (cat_dir / "0007_风景截图.png").write_bytes(_make_png((50, 90, 120), pattern=2))

    captioner = _FakeCaptioner(
        [
            json.dumps(
                {
                    "is_sticker": True,
                    "reject_reason": "",
                    "description": "蓝胖鱼温柔拍拍说一切都好",
                    "emotion_tags": ["安慰", "鼓励"],
                    "usage_scenarios": ["对方难过时"],
                    "ocr_text": "一切都好",
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {"is_sticker": False, "reject_reason": "不是表情包"}, ensure_ascii=False
            ),
        ]
    )
    embedder = _FakeEmbedder()
    cfg = StickerConfig(storage_dir=tmp_path / "store")
    progress: list[tuple[int, int]] = []

    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(
            db,
            cfg,
            captioner=captioner,  # type: ignore[arg-type]
            embedding_client=embedder,  # type: ignore[arg-type]
        )
        await store.init()
        res1 = await store.import_meme_pack(
            pack_dir, concurrency=1, on_progress=lambda d, t: progress.append((d, t))
        )
        assert res1.total == 2 and res1.added == 1 and res1.rejected == 1
        assert progress[-1] == (2, 2)
        assert "一切都好" in captioner.prompts[0] and "温柔鼓励" in captioner.prompts[0]

        rows = await store.list_stickers(category="安慰")
        assert len(rows) == 1
        assert rows[0].pack_id == "blue-fat-fish" and rows[0].is_animated is True

        # Re-importing fast-skips existing sha256 without calling VLM again.
        res2 = await store.import_meme_pack(pack_dir, concurrency=1)
        assert res2.skipped >= 1
