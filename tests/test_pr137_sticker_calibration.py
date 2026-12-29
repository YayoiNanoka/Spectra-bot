"""Tests for PR #137: Jev sticker prompt calibration & threshold 48 -> 64."""

from __future__ import annotations

import io
import json
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from spectra.config import (
    DEFAULT_STICKER_JEV_NONE_CRITERIA,
    DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS,
    EmbeddingConfig,
    StickerConfig,
    StickerPromptsConfig,
)
from spectra.db import Database
from spectra.embedding import EmbeddingResult
from spectra.jev import JevStickerSelectResult, _parse_sticker_choice
from spectra.stickers import STICKER_FULL_JEV_THRESHOLD, StickerStore


def _make_png(seed: int) -> bytes:
    """Create a deterministic unique 24x24 PNG with distinct SHA-256 and dHash."""
    img = Image.new("RGB", (24, 24), (10, 20, 30))
    state = (seed * 2654435761 + 17) & 0xFFFFFFFF
    for y in range(24):
        for x in range(24):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            v = (state >> 16) & 0xFF
            img.putpixel((x, y), (v, (v * 3) & 0xFF, (v * 7) & 0xFF))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _CountingEmbedder:
    """Fake embedder that tracks query-time vs document-time embed calls."""

    def __init__(self, tag: str = "fake-emb:4") -> None:
        self.config = EmbeddingConfig(model="fake-emb", dimensions=4, api_key="sk-test")
        self._tag = tag
        self.query_calls: list[str] = []
        self.document_calls: list[str] = []

    async def embed_one(
        self, text: str, *, text_type: str = "document", **_kwargs: Any
    ) -> EmbeddingResult:
        if text_type == "query":
            self.query_calls.append(text)
        else:
            self.document_calls.append(text)
        blob = struct.pack("<4f", 1.0, 0.0, 0.0, 0.0)
        return EmbeddingResult(blob=blob, dimension=4, model_tag=self._tag)

    async def embed_texts(
        self, texts: Sequence[str], *, text_type: str = "document", **_kwargs: Any
    ) -> list[EmbeddingResult]:
        return [await self.embed_one(t, text_type=text_type) for t in texts]


class _CapturingJevClient:
    """Fake Jev client recording candidate pools and returning a configured choice."""

    def __init__(self, selected_index: int | None = 0) -> None:
        self._selected_index = selected_index
        self.calls: list[dict[str, Any]] = []

    async def select_sticker(
        self,
        *,
        query: str,
        reply_text: str,
        candidates: Sequence[dict[str, Any]],
        recent_messages: Sequence[str] = (),
        instructions: str = "",
        none_criteria: str = "",
        debug_out: dict[str, Any] | None = None,
    ) -> JevStickerSelectResult:
        self.calls.append(
            {
                "query": query,
                "reply_text": reply_text,
                "candidates": list(candidates),
                "recent_messages": list(recent_messages),
                "instructions": instructions,
                "none_criteria": none_criteria,
            }
        )
        if debug_out is not None:
            debug_out["candidate_count"] = len(candidates)
        if self._selected_index is None or self._selected_index >= len(candidates):
            return JevStickerSelectResult(
                selected_index=None,
                selected_key="none",
                probability=0.9,
                degraded=False,
            )
        return JevStickerSelectResult(
            selected_index=self._selected_index,
            selected_key=f"c{self._selected_index}",
            probability=0.85,
            degraded=False,
        )


async def _populate_stickers(
    store: StickerStore, count: int, *, start_seed: int = 1
) -> list[int]:
    ids: list[int] = []
    for i in range(count):
        rec, status = await store.add_sticker_bytes(
            _make_png(start_seed + i),
            description=f"表情动作描述{start_seed + i} 开心",
            emotion_tags=["开心"],
            usage_scenarios=["日常闲聊"],
            category="cat_cal",
            use_vlm=False,
        )
        assert status == "added" and rec is not None
        ids.append(rec.id)
    return ids


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pool_size", "expected_mode", "expected_query_calls", "expected_cand_count"),
    [
        (48, "full_jev", 0, 48),
        (49, "full_jev", 0, 49),
        (64, "full_jev", 0, 64),
        (65, "recall_jev", 1, 24),
    ],
)
async def test_full_jev_threshold_boundary_cases(
    tmp_path: Path,
    pool_size: int,
    expected_mode: str,
    expected_query_calls: int,
    expected_cand_count: int,
) -> None:
    """Verify exact available-pool threshold boundaries at 48, 49, 64, and 65."""
    assert STICKER_FULL_JEV_THRESHOLD == 64

    embedder = _CountingEmbedder()
    cfg = StickerConfig(
        storage_dir=tmp_path / "stickers",
        recall_top_k=24,
        min_similarity=0.05,
        cooldown_seconds=600,
        jev_select_enabled=True,
    )
    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(db, cfg, embedding_client=embedder)  # type: ignore[arg-type]
        await store.init()
        await _populate_stickers(store, pool_size)

        jev = _CapturingJevClient(selected_index=0)
        debug_out: list[dict[str, Any]] = []
        chosen = await store.resolve_stickers_for_queries(
            ["开心"],
            group_id="g1",
            user_id="u1",
            jev_client=jev,  # type: ignore[arg-type]
            reply_text="哈哈太好了",
            now=2000,
            debug_out=debug_out,
        )
        assert len(chosen) == 1
        assert len(embedder.query_calls) == expected_query_calls
        assert len(jev.calls) == 1
        assert len(jev.calls[0]["candidates"]) == expected_cand_count
        assert debug_out[0]["mode"] == expected_mode
        assert jev.calls[0]["instructions"] == DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS
        assert jev.calls[0]["none_criteria"] == DEFAULT_STICKER_JEV_NONE_CRITERIA


@pytest.mark.asyncio
async def test_65_enabled_with_1_on_cooldown_uses_full_jev(tmp_path: Path) -> None:
    """65 enabled stickers with 1 in cooldown leaves 64 available -> full_jev."""
    embedder = _CountingEmbedder()
    cfg = StickerConfig(
        storage_dir=tmp_path / "stickers",
        recall_top_k=24,
        min_similarity=0.05,
        cooldown_seconds=600,
        jev_select_enabled=True,
    )
    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(db, cfg, embedding_client=embedder)  # type: ignore[arg-type]
        await store.init()
        ids = await _populate_stickers(store, 65)

        # Put the first sticker on cooldown at now=1000; query at now=1100.
        cooled_id = ids[0]
        await store.record_used([cooled_id], now=1000)

        jev = _CapturingJevClient(selected_index=0)
        debug_out: list[dict[str, Any]] = []
        chosen = await store.resolve_stickers_for_queries(
            ["开心"],
            group_id="g1",
            user_id="u1",
            jev_client=jev,  # type: ignore[arg-type]
            reply_text="开心开心",
            now=1100,
            debug_out=debug_out,
        )
        assert len(chosen) == 1
        assert chosen[0].id != cooled_id
        assert len(embedder.query_calls) == 0
        assert len(jev.calls) == 1
        assert len(jev.calls[0]["candidates"]) == 64
        assert debug_out[0]["mode"] == "full_jev"
        assert all(c["id"] != cooled_id for c in debug_out[0]["candidates"])


def test_calibrated_jev_prompts_match_config_example() -> None:
    """Assert exact calibrated Jev prompts in config.py and config.example.json."""
    expected_select = (
        "结合对话上下文 recent_messages、角色回复 reply_text 与配图意图 query，"
        "选择一张最自然、最能补充当前回复情绪或态度的表情包。"
        "优先看实际画面、动作、神态和语气强度。"
        "反应型表情只要能自然表达当下态度即可，不要求配字复述回复内容，"
        "也不要求画面与话题字面一致。若配字存在，须确认不会改变或曲解回复的意思。"
        "没有合适候选时选择 none。"
    )
    expected_none = (
        "所有候选都无法自然表达当前态度，或存在明显情绪冲突、立场相反、"
        "语气强度失衡、配字矛盾或容易造成误解时选择 none。"
        "缺少配字、配字没有提到当前话题、动作与描述不完全一致，本身均不是拒绝理由。"
    )

    assert DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS == expected_select
    assert DEFAULT_STICKER_JEV_NONE_CRITERIA == expected_none

    defaults = StickerPromptsConfig()
    assert defaults.jev_select_instructions == expected_select
    assert defaults.jev_none_criteria == expected_none

    example_path = Path(__file__).resolve().parent.parent / "config.example.json"
    example_data = json.loads(example_path.read_text(encoding="utf-8"))
    sticker_prompts = example_data["stickers"]["prompts"]
    assert sticker_prompts["jev_select_instructions"] == expected_select
    assert sticker_prompts["jev_none_criteria"] == expected_none


def test_parse_sticker_choice_strictly_respects_none_and_ties() -> None:
    """_parse_sticker_choice must remain strict on explicit none and tie semantics."""
    valid = ("c0", "c1", "none")

    # Explicit choice="none" must not be overridden even if a candidate has higher prob.
    assert _parse_sticker_choice(
        {"choice": "none", "probabilities": {"c0": 0.65, "c1": 0.05, "none": 0.30}},
        valid_keys=valid,
        protocol="systemone",
    ) == ("none", 0.30)

    # Same for openai_decision protocol.
    assert _parse_sticker_choice(
        {
            "type": "choice",
            "choice": "none",
            "probabilities": {"c0": 0.65, "c1": 0.05, "none": 0.30},
        },
        valid_keys=valid,
        protocol="openai_decision",
    ) == ("none", 0.30)

    # Tie between none and best candidate -> none.
    assert _parse_sticker_choice(
        {"probabilities": {"c0": 0.5, "c1": 0.0, "none": 0.5}},
        valid_keys=valid,
        protocol="systemone",
    ) == ("none", 0.5)

    # none strictly greater than best candidate -> none even if choice says c0.
    assert _parse_sticker_choice(
        {"choice": "c0", "probabilities": {"c0": 0.4, "c1": 0.1, "none": 0.5}},
        valid_keys=valid,
        protocol="systemone",
    ) == ("none", 0.5)

    # Valid non-none winner with higher prob than none -> chosen candidate.
    assert _parse_sticker_choice(
        {"choice": "c1", "probabilities": {"c0": 0.1, "c1": 0.7, "none": 0.2}},
        valid_keys=valid,
        protocol="systemone",
    ) == ("c1", 0.7)
