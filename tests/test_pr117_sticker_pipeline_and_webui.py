"""PR #117 tests: adaptive Jev selection, delivery consistency, and WebUI fixes."""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from spectra.config import (
    DEFAULT_STICKER_JEV_NONE_CRITERIA,
    DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS,
    DEFAULT_STICKER_TAGGING_PROMPT,
    AppConfig,
    JevConfig,
    NapCatConfig,
    StickerConfig,
    WebUIConfig,
    save_config,
)
from spectra.db import Database
from spectra.embedding import EmbeddingResult, pack_normalized_vector
from spectra.eval_replay import ReplayNapCatAdapter, VirtualClock
from spectra.jev import (
    JevClient,
    JevStickerSelectResult,
    _format_sticker_candidate,
    _parse_sticker_choice,
)
from spectra.messages import MessageStore
from spectra.napcat import (
    GroupMutedError,
    NapCatAdapter,
    OutboundSticker,
    SendResult,
    send_reply_with_result,
)
from spectra.owner_channel import (
    OwnerChannel,
    OwnerOutboundMessage,
    QQOwnerTransport,
)
from spectra.stickers import (
    PREVIEW_VERSION,
    STICKER_FULL_JEV_THRESHOLD,
    StickerStore,
    build_sticker_retrieval_text,
    extract_sticker_queries,
    generate_sticker_preview_webp_sync,
    resolve_sticker_file_path,
    sticker_embedding_model_tag,
    sticker_preview_path,
)
from spectra.webui import create_webui_app


def _make_png(seed: int) -> bytes:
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


def _make_animated_gif(durations: list[int]) -> bytes:
    frames = [
        Image.new("RGB", (32, 32), ((i * 29) % 256, (i * 53) % 256, 180))
        for i in range(len(durations))
    ]
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )
    return buf.getvalue()


class _CountingEmbedder:
    def __init__(self, *, tag: str = "fake-emb:4") -> None:
        self.tag = tag
        self.doc_calls: list[str] = []
        self.query_calls: list[str] = []

    def resolve_target_model_tag(self, *, asymmetric: bool = True) -> str:
        _ = asymmetric
        return self.tag

    async def embed_one(
        self,
        text: str,
        *,
        scene: str = "",
        text_type: str | None = None,
        dimensions: int | None = None,
    ) -> EmbeddingResult:
        _ = (scene, dimensions)
        if text_type == "query":
            self.query_calls.append(text)
        else:
            self.doc_calls.append(text)
        vec = [1.0, 0.0, 0.0, 0.0]
        blob, dim = pack_normalized_vector(vec)
        return EmbeddingResult(blob=blob, dimension=dim, model_tag=self.tag)

    async def embed_texts(
        self,
        texts: list[str],
        *,
        scene: str = "",
        text_type: str | None = None,
        dimensions: int | None = None,
    ) -> list[EmbeddingResult]:
        return [
            await self.embed_one(
                t, scene=scene, text_type=text_type, dimensions=dimensions
            )
            for t in texts
        ]


class _CapturingJevClient:
    def __init__(
        self,
        *,
        selected_index: int | None = 0,
        degraded: bool = False,
    ) -> None:
        self.selected_index = selected_index
        self.degraded = degraded
        self.calls: list[dict[str, Any]] = []

    async def select_sticker(
        self,
        *,
        query: str,
        reply_text: str,
        candidates: list[dict[str, Any]],
        recent_messages: tuple[str, ...] | list[str] = (),
        instructions: str | None = None,
        none_criteria: str | None = None,
        debug_out: dict[str, Any] | None = None,
    ) -> JevStickerSelectResult:
        self.calls.append(
            {
                "query": query,
                "reply_text": reply_text,
                "candidates": candidates,
                "recent_messages": list(recent_messages),
                "instructions": instructions,
                "none_criteria": none_criteria,
            }
        )
        if debug_out is not None:
            debug_out["captured"] = True
        if self.degraded:
            return JevStickerSelectResult(
                selected_index=None, selected_key="none", degraded=True
            )
        if self.selected_index is None:
            return JevStickerSelectResult(
                selected_index=None, selected_key="none", probability=0.8
            )
        return JevStickerSelectResult(
            selected_index=self.selected_index,
            selected_key=f"c{self.selected_index}",
            probability=0.85,
        )


# ---------------------------------------------------------------------------
# 1. Adaptive Jev selection, hard cooldown, strict none, and sticker-v2
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_adaptive_jev_full_pool_vs_wide_recall_and_hard_cooldown(
    tmp_path: Path,
) -> None:
    embedder = _CountingEmbedder()
    cfg = StickerConfig(
        storage_dir=tmp_path / "stickers",
        recall_top_k=16,
        min_similarity=0.05,
        cooldown_seconds=600,
        jev_select_enabled=True,
    )
    assert STICKER_FULL_JEV_THRESHOLD == 64
    assert StickerConfig().recall_top_k == 24

    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(db, cfg, embedding_client=embedder)  # type: ignore[arg-type]
        await store.init()

        # Insert 10 stickers (<= 64): full-pool direct Jev, zero query embeddings.
        added_ids: list[int] = []
        for i in range(10):
            rec, st = await store.add_sticker_bytes(
                _make_png(i + 1),
                description=f"动作描述{i}",
                emotion_tags=["开心"],
                usage_scenarios=["闲聊"],
                category="cat_small",
                use_vlm=False,
            )
            assert st == "added" and rec is not None
            assert rec.embedding_model == "fake-emb:4:sticker-v2"
            added_ids.append(rec.id)

        # Put sticker 0 in cooldown at now=1000.
        await store.record_used([added_ids[0]], now=1000)

        jev = _CapturingJevClient(selected_index=0)
        debug_small: list[dict[str, Any]] = []
        chosen = await store.resolve_stickers_for_queries(
            ["开心"],
            group_id="g1",
            user_id="u1",
            jev_client=jev,  # type: ignore[arg-type]
            reply_text="哈哈太好了",
            now=1100,
            debug_out=debug_small,
        )
        assert len(chosen) == 1
        assert chosen[0].id != added_ids[0]  # Hard cooldown excluded sticker 0!
        assert len(embedder.query_calls) == 0  # Skipped vector search!
        assert len(jev.calls) == 1
        assert len(jev.calls[0]["candidates"]) == 9
        assert debug_small[0]["mode"] == "full_jev"

        # Add 60 more stickers (total 70, 69 available > 64): triggers recall Top-16.
        for i in range(10, 70):
            rec, st = await store.add_sticker_bytes(
                _make_png(i + 1),
                description=f"动作描述{i} 开心",
                emotion_tags=["开心"],
                usage_scenarios=["闲聊"],
                category="cat_large",
                use_vlm=False,
            )
            assert st == "added" and rec is not None

        jev_large = _CapturingJevClient(selected_index=2)
        debug_large: list[dict[str, Any]] = []
        chosen_large = await store.resolve_stickers_for_queries(
            ["开心"],
            group_id="g1",
            user_id="u1",
            jev_client=jev_large,  # type: ignore[arg-type]
            reply_text="太开心了",
            now=1100,
            debug_out=debug_large,
        )
        assert len(chosen_large) == 1
        assert len(embedder.query_calls) == 1
        assert len(jev_large.calls) == 1
        assert len(jev_large.calls[0]["candidates"]) == 16
        assert debug_large[0]["mode"] == "recall_jev"
        assert all(c["id"] != added_ids[0] for c in debug_large[0]["candidates"])


@pytest.mark.asyncio
async def test_jev_degraded_or_missing_never_falls_back_to_top1(
    tmp_path: Path,
) -> None:
    embedder = _CountingEmbedder()
    cfg = StickerConfig(
        storage_dir=tmp_path / "stickers",
        jev_select_enabled=True,
        min_similarity=0.05,
    )
    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(db, cfg, embedding_client=embedder)  # type: ignore[arg-type]
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png(1), description="摸头安慰", emotion_tags=["安慰"], use_vlm=False
        )
        assert rec is not None

        # 1) jev_client is None -> empty, NOT Top-1.
        assert (
            await store.resolve_stickers_for_queries(
                ["安慰"], group_id="g1", user_id="u1", jev_client=None
            )
            == []
        )
        # 2) jev_client degraded -> empty, NOT Top-1.
        deg_jev = _CapturingJevClient(degraded=True)
        assert (
            await store.resolve_stickers_for_queries(
                ["安慰"],
                group_id="g1",
                user_id="u1",
                jev_client=deg_jev,  # type: ignore[arg-type]
            )
            == []
        )

        # 3) Explicitly disabling jev_select_enabled falls back to recall Top-1.
        store_no_jev = StickerStore(
            db,
            cfg.model_copy(update={"jev_select_enabled": False}),
            embedding_client=embedder,  # type: ignore[arg-type]
        )
        chosen = await store_no_jev.resolve_stickers_for_queries(
            ["安慰"], group_id="g1", user_id="u1", jev_client=None
        )
        assert [r.id for r in chosen] == [rec.id]


@pytest.mark.asyncio
async def test_jev_payload_removes_state_candidates_and_fixes_none_tie() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14",
                "usage": {"input_tokens": 50},
                "answers": {
                    "selected": {
                        "choice": "c0",
                        "probabilities": {"c0": 0.5, "none": 0.5},
                    }
                },
            },
        )

    cfg = JevConfig(
        base_url="https://opencode.ai/zen/v1/systemone",
        api_key="sk-test",
        model="jev-1.14",
    )
    cands = [
        {
            "description": "双手捂脸害羞扭动",
            "ocr_text": "好羞耻",
            "usage_scenarios": ["被夸奖时", "尴尬自嘲"],
            "emotion_tags": ["害羞", "脸红"],
            "id": 999,
            "file_path": "/secret/path.gif",
            "score": 0.99,
            "use_count": 42,
        }
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        res = await JevClient(cfg, http_client=http).select_sticker(
            query="害羞",
            reply_text="哪有啦",
            candidates=cands,
            recent_messages=["x" * 200],
        )
    # Tie between c0 (0.5) and none (0.5) MUST return none!
    assert res.selected_index is None
    assert res.selected_key == "none"
    assert res.degraded is False

    # Verify state has NO "candidates" and recent_messages is length-capped.
    sent = captured_payloads[0]
    assert "candidates" not in sent["state"]
    assert len(sent["state"]["recent_messages"][0]) <= 120
    c0_text = sent["questions"]["selected"]["criteria"]["c0"]
    assert "双手捂脸害羞扭动" in c0_text
    assert "配字:好羞耻" in c0_text
    assert "/secret/path" not in c0_text
    assert "999" not in c0_text
    assert len(c0_text) <= 60


def test_parse_sticker_choice_edge_cases_and_prompts() -> None:
    valid = ("c0", "c1", "none")
    # Tie with none -> none
    assert _parse_sticker_choice(
        {"probabilities": {"c0": 0.5, "c1": 0.0, "none": 0.5}},
        valid_keys=valid,
        protocol="systemone",
    ) == ("none", 0.5)
    # Explicit choice="none" respected even if probs lean slightly to c0
    assert _parse_sticker_choice(
        {"choice": "none", "probabilities": {"c0": 0.55, "none": 0.45}},
        valid_keys=valid,
        protocol="systemone",
    ) == ("none", 0.45)
    # Contradicting choice (c0=0.1 while c1=0.8) -> safe none
    assert _parse_sticker_choice(
        {"choice": "c0", "probabilities": {"c0": 0.1, "c1": 0.8, "none": 0.1}},
        valid_keys=valid,
        protocol="systemone",
    ) == ("none", 0.1)
    assert _parse_sticker_choice(
        {"choice": "c0", "probabilities": {"c0": 0.1, "c1": 0.85, "none": 0.05}},
        valid_keys=valid,
        protocol="systemone",
    ) == ("none", None)
    # Out-of-bounds probability -> None (degrades to none)
    assert (
        _parse_sticker_choice(
            {"choice": "c0", "probabilities": {"c0": 1.5, "none": 0.0}},
            valid_keys=valid,
            protocol="systemone",
        )
        is None
    )
    # Invalid choice key -> None
    assert (
        _parse_sticker_choice({"choice": "c99"}, valid_keys=valid, protocol="systemone")
        is None
    )
    # Candidate formatting priority & cap
    formatted = _format_sticker_candidate(
        0,
        {
            "description": "趴在桌上挥舞小手大笑",
            "ocr_text": "笑死我了",
            "usage_scenarios": ["吐槽搞笑瞬间"],
            "emotion_tags": ["爆笑", "开心"],
        },
    )
    assert formatted.startswith("趴在桌上挥舞小手大笑；配字:笑死我了")
    assert len(formatted) <= 60

    # Prompt requirements
    assert "25~40" in DEFAULT_STICKER_TAGGING_PROMPT
    assert "2~5" in DEFAULT_STICKER_TAGGING_PROMPT
    assert "严禁使用英文标签" in DEFAULT_STICKER_TAGGING_PROMPT
    assert (
        "反应型表情只要能自然表达当下态度即可"
        in DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS
    )
    assert "本身均不是拒绝理由" in DEFAULT_STICKER_JEV_NONE_CRITERIA


@pytest.mark.asyncio
async def test_retrieval_text_separation_and_v2_reembed(tmp_path: Path) -> None:
    embedder = _CountingEmbedder(tag="emb-v4:512:asym")
    cfg = StickerConfig(storage_dir=tmp_path / "stickers")
    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(db, cfg, embedding_client=embedder)  # type: ignore[arg-type]
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png(7),
            description="捂嘴偷笑",
            emotion_tags=["偷笑", "坏笑"],
            usage_scenarios=["看热闹"],
            ocr_text="嘿嘿",
            category="专属分类名",
            use_vlm=False,
        )
        assert rec is not None
        assert "专属分类名" in rec.searchable_text
        assert "专属分类名" not in build_sticker_retrieval_text(rec)
        assert rec.embedding_model == sticker_embedding_model_tag("emb-v4:512:asym")
        assert rec.embedding_model.endswith(":sticker-v2")

        # Simulate legacy v1 embedding_model without :sticker-v2 -> reembed picks it up.
        await db.execute(
            "UPDATE stickers SET embedding_model = 'emb-v4:512:asym' WHERE id = ?",
            (rec.id,),
        )
        updated, failed = await store.reembed_stale_stickers()
        assert (updated, failed) == (1, 0)
        refreshed = await store.get_sticker(rec.id)
        assert refreshed is not None
        assert refreshed.embedding_model == "emb-v4:512:asym:sticker-v2"


# ---------------------------------------------------------------------------
# 2. extract_sticker_queries boundaries & SendResult delivery consistency
# ---------------------------------------------------------------------------


def test_extract_sticker_queries_all_boundaries() -> None:
    # Trailing punctuation cleaned without orphan period.
    assert extract_sticker_queries("&&笑喷&&。") == ("", ["笑喷"])
    assert extract_sticker_queries("太好笑了 &&笑喷&&。") == ("太好笑了", ["笑喷"])
    assert extract_sticker_queries("第一句&&开心&&！\n第二句&&捂脸&&~") == (
        "第一句\n第二句",
        ["开心"],
    )
    # Full-width delimiter at marker boundaries only.
    assert extract_sticker_queries("真棒 ＆＆点赞＆＆！") == ("真棒", ["点赞"])
    assert extract_sticker_queries("条件 A ＆＆ B ＆＆ C 成立") == (
        "条件 A ＆＆ B ＆＆ C 成立",
        [],
    )
    # Code blocks and inline code untouched; mid-sentence logical && untouched.
    mixed = (
        "条件 A && B && C\n"
        "```py\nif (x && y && z) pass\n```\n"
        "行内 `a && b && c`\n"
        "&&摸头&&。\n"
        "&&抱抱&&"
    )
    cleaned, queries = extract_sticker_queries(mixed, max_queries=1)
    assert "条件 A && B && C" in cleaned
    assert "if (x && y && z) pass" in cleaned
    assert "`a && b && c`" in cleaned
    assert "&&" not in cleaned.replace("A && B && C", "").replace(
        "x && y && z", ""
    ).replace("a && b && c", "")
    assert queries == ["摸头"]


@pytest.mark.asyncio
async def test_send_result_partial_delivery_db_and_owner_channel(
    tmp_path: Path,
) -> None:
    async with Database(tmp_path / "msg.db") as db:
        mstore = MessageStore(db)
        await mstore.init()

        app_cfg = AppConfig(
            napcat=NapCatConfig(
                bot_name="Spectra",
                segmented_reply={"enable": False},
            )
        )

        # Case A: text ok, sticker fails -> text persisted, no failed sticker.
        async def _call_text_ok_sticker_fail(
            action: str, **params: Any
        ) -> dict[str, Any]:
            segs = params.get("message") or []
            if any(s.get("type") == "image" for s in segs):
                raise RuntimeError("sticker upload timeout")
            return {"message_id": 101}

        adapter_a = NapCatAdapter(app_cfg, mstore)
        adapter_a._call_action = _call_text_ok_sticker_fail  # type: ignore[method-assign]
        res_a = await adapter_a.send_reply(
            "你好呀",
            group_id="g1",
            user_id="u1",
            stickers=[
                OutboundSticker(file_uri="base64://AAA", description="笑", sticker_id=1)
            ],
            return_result=True,
        )
        assert isinstance(res_a, SendResult)
        assert res_a.delivered is True
        assert res_a.sent_text is True
        assert res_a.sent_sticker_ids == ()
        assert res_a.failed_sticker_ids == (1,)
        assert res_a.message_db_id is not None
        rows = await mstore.get_group_messages("g1")
        assert len(rows) == 1
        assert rows[0].content == "你好呀"
        assert not rows[0].media

        # Case B: sticker-only and sticker fails -> NOT delivered, NOT persisted!
        res_b = await adapter_a.send_reply(
            "",
            group_id="g2",
            user_id="u1",
            stickers=[
                OutboundSticker(file_uri="base64://AAA", description="笑", sticker_id=2)
            ],
            return_result=True,
        )
        assert isinstance(res_b, SendResult)
        assert res_b.delivered is False
        assert res_b.message_db_id is None
        assert res_b.failed_sticker_ids == (2,)
        assert await mstore.get_group_messages("g2") == []

        # Case C: multi-sticker partial (1 ok, 2 fails) -> only 1 persisted.
        async def _call_multi_partial(action: str, **params: Any) -> dict[str, Any]:
            segs = params.get("message") or []
            for s in segs:
                if s.get("type") == "image" and "FAIL" in str(
                    s.get("data", {}).get("file", "")
                ):
                    raise RuntimeError("too large")
            return {"message_id": 202}

        adapter_c = NapCatAdapter(app_cfg, mstore)
        adapter_c._call_action = _call_multi_partial  # type: ignore[method-assign]
        res_c = await send_reply_with_result(
            adapter_c,
            "",
            group_id="g3",
            user_id="u1",
            stickers=[
                OutboundSticker(
                    file_uri="base64://OK", description="好", sticker_id=10
                ),
                OutboundSticker(
                    file_uri="base64://FAIL", description="坏", sticker_id=11
                ),
            ],
        )
        assert res_c.delivered is True
        assert res_c.sent_sticker_ids == (10,)
        assert res_c.failed_sticker_ids == (11,)
        rows_g3 = await mstore.get_group_messages("g3")
        assert len(rows_g3) == 1
        assert rows_g3[0].media is not None
        assert [m["sticker_id"] for m in rows_g3[0].media] == [10]

        # Case D: OwnerChannel (persist=False on adapter, self-persists in OwnerChannel)
        # text ok + sticker failed -> DB persists text ONLY without failed sticker!
        owner_cfg = AppConfig(
            access={"owner_qq": "10001"},
            napcat=NapCatConfig(
                bot_name="Spectra",
                segmented_reply={"enable": False},
            ),
        )
        owner_adapter = NapCatAdapter(owner_cfg, mstore)
        owner_adapter._call_action = _call_text_ok_sticker_fail  # type: ignore[method-assign]
        channel = OwnerChannel(config=owner_cfg, message_store=mstore)
        channel.register_transport(QQOwnerTransport(owner_adapter, owner_cfg))
        delivery = await channel.send_direct(
            OwnerOutboundMessage(
                kind="reply",
                text="主人早安",
                stickers=(
                    OutboundSticker(
                        file_uri="base64://AAA", description="早安", sticker_id=77
                    ),
                ),
                persist_to_history=True,
            )
        )
        assert delivery.ok is True
        assert delivery.sent_text is True
        assert delivery.sent_sticker_ids == ()
        assert delivery.failed_sticker_ids == (77,)
        owner_rows = await mstore.get_private_messages("10001")
        assert len(owner_rows) == 1
        assert owner_rows[0].content == "主人早安"
        assert not owner_rows[0].media

        # Case E: Control exceptions are never swallowed.
        async def _call_cancel(action: str, **params: Any) -> dict[str, Any]:
            raise asyncio.CancelledError()

        adapter_cancel = NapCatAdapter(app_cfg, mstore)
        adapter_cancel._call_action = _call_cancel  # type: ignore[method-assign]
        with pytest.raises(asyncio.CancelledError):
            await adapter_cancel.send_reply(
                "",
                group_id="g4",
                user_id="u1",
                stickers=[
                    OutboundSticker(file_uri="base64://OK", sticker_id=99),
                ],
                return_result=True,
            )

        async def _call_muted(action: str, **params: Any) -> dict[str, Any]:
            raise GroupMutedError("g5", 9999999999)

        adapter_muted = NapCatAdapter(app_cfg, mstore)
        adapter_muted._call_action = _call_muted  # type: ignore[method-assign]
        with pytest.raises(GroupMutedError):
            await adapter_muted.send_reply(
                "",
                group_id="g5",
                user_id="u1",
                stickers=[
                    OutboundSticker(file_uri="base64://OK", sticker_id=99),
                ],
                return_result=True,
            )

        # Case F: ReplayNapCatAdapter supports return_result=True.
        replay = ReplayNapCatAdapter(app_cfg, mstore, clock=VirtualClock(1700000000.0))
        rep_res = await replay.send_reply(
            "回放消息",
            group_id="g6",
            user_id="u1",
            stickers=[OutboundSticker(file_uri="base64://OK", sticker_id=55)],
            return_result=True,
        )
        assert isinstance(rep_res, SendResult)
        assert rep_res.delivered is True
        assert rep_res.sent_text is True
        assert rep_res.sent_sticker_ids == (55,)
        assert rep_res.failed_sticker_ids == ()


# ---------------------------------------------------------------------------
# 3. GIF real frame duration, .thumbs/v2 4-layer cache, safe path deletion
# ---------------------------------------------------------------------------


def test_gif_preview_preserves_total_duration_within_5_percent() -> None:
    # 1) Fast 20ms-per-frame GIF (10 frames = 200ms). Previously clamped to 40ms.
    fast_durations = [20] * 10
    fast_gif = _make_animated_gif(fast_durations)
    webp_fast = generate_sticker_preview_webp_sync(fast_gif)
    assert webp_fast is not None
    with Image.open(io.BytesIO(webp_fast)) as out_img:
        out_durs = []
        for i in range(out_img.n_frames):
            out_img.seek(i)
            out_img.load()
            out_durs.append(int(out_img.info.get("duration", 0)))
    assert abs(sum(out_durs) - sum(fast_durations)) / sum(fast_durations) <= 0.05

    # 2) Long variable-speed GIF (72 frames, sampled with step=2).
    var_durations = [
        20 if i % 3 == 0 else (30 if i % 3 == 1 else 90) for i in range(72)
    ]
    var_gif = _make_animated_gif(var_durations)
    webp_var = generate_sticker_preview_webp_sync(var_gif)
    assert webp_var is not None
    with Image.open(io.BytesIO(webp_var)) as out_img2:
        out_durs2 = []
        for i in range(out_img2.n_frames):
            out_img2.seek(i)
            out_img2.load()
            out_durs2.append(int(out_img2.info.get("duration", 0)))
    assert abs(sum(out_durs2) - sum(var_durations)) / sum(var_durations) <= 0.05


@pytest.mark.asyncio
async def test_webui_preview_v2_cache_and_fallback_no_immutable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = "pr117-token"
    headers = {"Authorization": f"Bearer {token}"}
    storage_dir = tmp_path / "stickers"
    cfg_path = tmp_path / "config.json"
    save_config(AppConfig(), cfg_path)

    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await store.init()
        rec, st = await store.add_sticker_bytes(
            _make_png(12), description="测试图", use_vlm=False
        )
        assert st == "added" and rec is not None

        # Verify v2 disk path
        v2_thumb = sticker_preview_path(storage_dir, rec.sha256)
        assert v2_thumb is not None
        assert f".thumbs/v{PREVIEW_VERSION}/" in v2_thumb.as_posix()

        app = create_webui_app(
            WebUIConfig(auth_token=token),
            config_path=cfg_path,
            sticker_store=store,
        )
        client = app.test_client()

        # List returns versioned image_v starting with "2-"
        list_resp = await client.get("/api/stickers", headers=headers)
        assert list_resp.status_code == 200
        item = (await list_resp.get_json())["stickers"][0]
        assert item["image_v"].startswith(f"{PREVIEW_VERSION}-")

        # Preview request returns webp + immutable + v2 ETag and writes .thumbs/v2/
        img_resp = await client.get(
            f"/api/stickers/{rec.id}/image?preview=1&v={item['image_v']}",
            headers=headers,
        )
        assert img_resp.status_code == 200
        assert img_resp.content_type == "image/webp"
        assert "immutable" in img_resp.headers.get("Cache-Control", "")
        etag = img_resp.headers.get("ETag", "")
        assert etag
        assert v2_thumb.is_file()

        # Conditional 304 matches preview ETag
        not_mod = await client.get(
            f"/api/stickers/{rec.id}/image?preview=1&v={item['image_v']}",
            headers={**headers, "If-None-Match": etag},
        )
        assert not_mod.status_code == 304

        # Transcoding fallback to original MUST NOT emit immutable or preview ETag!
        v2_thumb.unlink()
        import spectra.stickers as stickers_mod

        monkeypatch.setattr(
            stickers_mod, "generate_sticker_preview_webp_sync", lambda _raw: None
        )
        fb_resp = await client.get(
            f"/api/stickers/{rec.id}/image?preview=1&v={item['image_v']}",
            headers=headers,
        )
        assert fb_resp.status_code == 200
        assert fb_resp.content_type == "image/png"
        assert "immutable" not in fb_resp.headers.get("Cache-Control", "")
        assert "no-cache" in fb_resp.headers.get("Cache-Control", "")
        assert fb_resp.headers.get("ETag", "") != etag


@pytest.mark.asyncio
async def test_safe_sticker_path_resolution_and_delete_from_other_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage_dir = tmp_path / "data" / "stickers"
    outside_file = tmp_path / "outside.png"
    outside_file.write_bytes(_make_png(99))

    # Outside file is rejected by resolve_sticker_file_path
    assert resolve_sticker_file_path(outside_file, storage_dir) is None

    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await store.init()
        rec, _ = await store.add_sticker_bytes(
            _make_png(5), description="相对路径测试", use_vlm=False
        )
        assert rec is not None
        actual_file = Path(rec.file_path)
        assert await asyncio.to_thread(actual_file.is_file)

        # Rewrite DB file_path to a relative path and chdir to a different directory.
        await db.execute(
            "UPDATE stickers SET file_path = ? WHERE id = ?",
            (f"data/stickers/{actual_file.name}", rec.id),
        )
        other_cwd = tmp_path / "elsewhere"
        await asyncio.to_thread(other_cwd.mkdir)
        monkeypatch.chdir(other_cwd)

        assert await store.delete_sticker(rec.id) is True
        assert not await asyncio.to_thread(actual_file.exists)


# ---------------------------------------------------------------------------
# 4. Frontend Node ESM tests for webui.js
# ---------------------------------------------------------------------------


def test_webui_js_pr117_node_esm_and_guards() -> None:
    webui_js = Path(__file__).resolve().parents[1] / "spectra" / "static" / "webui.js"
    src = webui_js.read_text(encoding="utf-8")

    # Security: zero innerHTML in webui.js
    assert ".innerHTML" not in src

    # Structural assertions for DOM behaviors
    assert 'els.stickerModalPreview.removeAttribute("src")' in src
    assert 'els.stickerModalPreview.dataset.stickerCacheKey = ""' in src
    assert 'els.stickerModalPreview.dataset.stickerId = ""' in src
    assert "preview: true" in src
    assert "buildStickerImageUrl(stickerId, { preview: true })" in src
    assert "rebindReleasedStickerImages()" in src
    assert "keepRenderedCount: !filterChanged && hadLoadedBefore" in src
    assert "state.stickerSelectedIds.delete(sticker.id)" in src

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required for WebUI ESM tests"

    esm_script = f"""
import assert from "node:assert/strict";
import {{
  STICKER_PREVIEW_VERSION,
  buildStickerImageUrl,
  buildStickerImageCacheKey,
  matchesStickerFilter,
  areStickerListsEqual,
  applyLocalizedStickerRollback,
  applyLocalizedBatchRollback,
  deriveStickerCategories,
}} from {json.dumps(webui_js.as_uri())};

assert.equal(STICKER_PREVIEW_VERSION, 2);
assert.equal(
  buildStickerImageUrl(42, {{ preview: true, imageV: "2-abcdef123456" }}),
  "/api/stickers/42/image?preview=1&v=2-abcdef123456"
);
assert.equal(
  buildStickerImageCacheKey(42, {{ preview: true, imageV: "2-abcdef123456" }}),
  "42:p2:2-abcdef123456"
);

// Localized rollback must NOT resurrect other concurrently deleted items!
const s1 = {{ id: 1, description: "a", category: "c1", enabled: true }};
const s2 = {{ id: 2, description: "b", category: "c1", enabled: true }};
const s3 = {{ id: 3, description: "c", category: "c2", enabled: true }};
// Suppose s1 and s2 were both optimistically deleted; s2 succeeded, s1 failed.
const afterBothDeleted = [s3];
const afterS1Rollback = applyLocalizedStickerRollback(afterBothDeleted, s1, 0);
assert.deepEqual(afterS1Rollback.map((x) => x.id), [1, 3]); // s2 stays deleted!

// Batch rollback restores only non-deleted items in original order
const batchRolled = applyLocalizedBatchRollback(
  [s3],
  [{{ sticker: s1, origIndex: 0 }}, {{ sticker: s2, origIndex: 1 }}],
  new Set([2])
);
assert.deepEqual(batchRolled.map((x) => x.id), [1, 3]);

// Edit filter matching
assert.equal(
  matchesStickerFilter(
    {{ id: 1, description: "笑喷", category: "funny", enabled: true }},
    {{ category: "funny", q: "笑", includeDisabled: false }}
  ),
  true
);
assert.equal(
  matchesStickerFilter(
    {{ id: 1, description: "笑喷", category: "sad", enabled: true }},
    {{ category: "funny", q: "", includeDisabled: true }}
  ),
  false
);
assert.equal(
  matchesStickerFilter(
    {{ id: 1, description: "笑喷", category: "funny", enabled: false }},
    {{ category: "", q: "", includeDisabled: false }}
  ),
  false
);

// SWR list equality & categories derivation
assert.equal(areStickerListsEqual([s1, s2], [{{ ...s1 }}, {{ ...s2 }}]), true);
assert.equal(areStickerListsEqual([s1, s2], [s1, {{ ...s2, enabled: false }}]), false);
assert.deepEqual(deriveStickerCategories([s1, s2, s3]), ["c1", "c2"]);
console.log("PR117_ESM_OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", esm_script],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"Node ESM failed: {proc.stderr}\n{proc.stdout}"
    assert "PR117_ESM_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 5. P1/P2 review regressions: sticker_id=None, shared sha256, greedy format,
#    and WebUI inflight-write / empty-category race guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_3_sticker_id_none_delivery_and_owner_channel_persist(
    tmp_path: Path,
) -> None:
    async with Database(tmp_path / "msg_none.db") as db:
        mstore = MessageStore(db)
        await mstore.init()
        owner_cfg = AppConfig(
            access={"owner_qq": "10002"},
            napcat=NapCatConfig(
                bot_name="Spectra",
                segmented_reply={"enable": False},
            ),
        )

        # 1) Pure sticker with sticker_id=None succeeds -> delivered=True, persisted!
        async def _call_ok(action: str, **params: Any) -> dict[str, Any]:
            return {"message_id": 501}

        adapter_ok = NapCatAdapter(owner_cfg, mstore)
        adapter_ok._call_action = _call_ok  # type: ignore[method-assign]
        ch_ok = OwnerChannel(config=owner_cfg, message_store=mstore)
        ch_ok.register_transport(QQOwnerTransport(adapter_ok, owner_cfg))
        res_ok = await ch_ok.send_direct(
            OwnerOutboundMessage(
                kind="reply",
                text="",
                stickers=(
                    OutboundSticker(
                        file_uri="base64://OK", description="无ID贴纸", sticker_id=None
                    ),
                ),
                persist_to_history=True,
            )
        )
        assert res_ok.ok is True
        assert res_ok.sent_sticker_indices == (0,)
        rows_ok = await mstore.get_private_messages("10002")
        assert len(rows_ok) == 1
        assert len(rows_ok[0].media) == 1

        # 2) Text ok + sticker_id=None fails -> text persisted, NO failed sticker!
        async def _call_sticker_fail(action: str, **params: Any) -> dict[str, Any]:
            segs = params.get("message") or []
            if any(s.get("type") == "image" for s in segs):
                raise RuntimeError("boom")
            return {"message_id": 502}

        adapter_fail = NapCatAdapter(owner_cfg, mstore)
        adapter_fail._call_action = _call_sticker_fail  # type: ignore[method-assign]
        ch_fail = OwnerChannel(config=owner_cfg, message_store=mstore)
        ch_fail.register_transport(QQOwnerTransport(adapter_fail, owner_cfg))
        res_fail = await ch_fail.send_direct(
            OwnerOutboundMessage(
                kind="reply",
                text="文字成功",
                stickers=(
                    OutboundSticker(
                        file_uri="base64://FAIL",
                        description="失败贴纸",
                        sticker_id=None,
                    ),
                ),
                persist_to_history=True,
            )
        )
        assert res_fail.ok is True
        assert res_fail.sent_text is True
        assert res_fail.sent_sticker_indices == ()
        assert res_fail.failed_sticker_indices == (0,)
        rows_after = await mstore.get_private_messages("10002")
        assert len(rows_after) == 2
        assert rows_after[-1].content == "文字成功"
        assert not rows_after[-1].media


@pytest.mark.asyncio
async def test_p2_2_shared_sha256_across_scopes_keeps_disk_file(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "stickers"
    png = _make_png(42)
    async with Database(tmp_path / "bot.db") as db:
        store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await store.init()
        rec_g, _ = await store.add_sticker_bytes(
            png, scope="global", description="全局", use_vlm=False
        )
        rec_p, _ = await store.add_sticker_bytes(
            png, scope="group:g1", description="群内", use_vlm=False
        )
        assert rec_g is not None and rec_p is not None
        actual_file = Path(rec_g.file_path)
        # Simulate different path string representations for the same sha256.
        await db.execute(
            "UPDATE stickers SET file_path = ? WHERE id = ?",
            (f"stickers/{actual_file.name}", rec_p.id),
        )
        assert await store.delete_sticker(rec_g.id) is True
        # File must STILL exist because rec_p still references the same sha256!
        assert await asyncio.to_thread(actual_file.is_file)
        assert await store.delete_sticker(rec_p.id) is True
        assert not await asyncio.to_thread(actual_file.exists)


def test_p2_1_format_sticker_candidate_greedy_packing() -> None:
    # Even when the 2nd scenario overflows budget, the 1st scenario is kept!
    out = _format_sticker_candidate(
        0,
        {
            "description": "双手叉腰得意点头微笑的动作画面描写二十八字刚刚好在这里结束",
            "ocr_text": "稳了",
            "usage_scenarios": ["日常夸奖", "非常非常长到一定会超预算的第二个场景描述"],
            "emotion_tags": ["得意", "开心", "超长第三个标签"],
        },
    )
    assert "场景:日常夸奖" in out
    assert len(out) <= 60


def test_p1_1_and_p1_2_webui_js_inflight_write_and_empty_category_reset() -> None:
    webui_js = Path(__file__).resolve().parents[1] / "spectra" / "static" / "webui.js"
    src = webui_js.read_text(encoding="utf-8")

    # P1-1: leave-page invalidation, silent load skip, post-await invalidation
    assert "function hasInflightStickerWrites()" in src
    assert "if (silent && !prefetchedRes && hasInflightStickerWrites())" in src
    assert 'if (typeof invalidateStickerLoads === "function")' in src

    # P1-2: clearing state.stickerCategory when active category disappears & reloading
    node_bin = shutil.which("node")
    assert node_bin is not None
    script = r"""
const fs = require("fs");
const vm = require("vm");
const jsPath = process.argv[1];
const stripped = fs.readFileSync(jsPath, "utf8").replace(/^export\s+/gm, "");

function makeEl(tag = "div") {
  const classes = new Set();
  const attrs = {};
  return {
    tagName: tag,
    children: [],
    dataset: {},
    style: {},
    value: "",
    disabled: false,
    checked: false,
    textContent: "",
    classList: {
      add: (...c) => c.forEach((x) => classes.add(x)),
      remove: (...c) => c.forEach((x) => classes.delete(x)),
      toggle: (c, f) => (f ? classes.add(c) : classes.delete(c)),
      contains: (c) => classes.has(c),
    },
    setAttribute: (k, v) => { attrs[k] = String(v); },
    removeAttribute: (k) => { delete attrs[k]; },
    addEventListener: () => {},
    appendChild(c) { this.children.push(c); return c; },
    append(...ns) { ns.forEach((n) => this.appendChild(n)); },
    querySelectorAll: () => [],
    querySelector: () => null,
    remove() {},
  };
}
const byId = new Map();
const getEl = (id) => {
  if (!byId.has(id)) byId.set(id, makeEl());
  return byId.get(id);
};
const apiCalls = [];
const ctx = vm.createContext({
  console,
  document: {
    getElementById: getEl,
    createElement: makeEl,
    createDocumentFragment: () => makeEl("frag"),
    querySelectorAll: () => [],
    querySelector: () => null,
    addEventListener: () => {},
    documentElement: { setAttribute: () => {}, getAttribute: () => "" },
    body: makeEl("body"),
  },
  window: {
    location: { hash: "#stickers", origin: "http://localhost" },
    history: { replaceState: () => {}, pushState: () => {} },
    addEventListener: () => {},
    setTimeout: () => 1,
    clearTimeout: () => {},
    setInterval: () => 1,
    clearInterval: () => {},
    confirm: () => true,
    matchMedia: () => ({ matches: false, addEventListener: () => {} }),
  },
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  sessionStorage: { getItem: () => "", setItem: () => {}, removeItem: () => {} },
  URL,
  URLSearchParams,
  AbortController,
  fetch: async () => ({
    ok: true,
    status: 200,
    headers: { get: () => "application/json" },
    json: async () => ({}),
  }),
});
vm.runInContext(
  stripped + "\nglobalThis.__state = state; globalThis.__els = els;",
  ctx
);
ctx.initElements();
ctx.showToast = () => {};
ctx.apiFetch = async (url, opts) => {
  apiCalls.push({ url, method: opts?.method || "GET" });
  if (opts?.method === "DELETE") {
    return {
      ok: true,
      status: 200,
      data: { deleted: true, id: 1, categories: ["dogs"] },
    };
  }
  return {
    ok: true,
    status: 200,
    data: {
      stickers: [{ id: 2, category: "dogs", enabled: true }],
      categories: ["dogs"],
      import_job: null,
    },
  };
};
(async () => {
  const st = ctx.__state;
  st.activePage = "stickers";
  st.stickersLoaded = true;
  st.stickerCategory = "cats";
  st.stickerCategories = ["cats", "dogs"];
  st.stickers = [{ id: 1, category: "cats", enabled: true }];

  // P1-1: silent loadStickers skipped while write is inflight
  st.stickerInflightIds.add(999);
  const skipped = await ctx.loadStickers({ silent: true });
  if (skipped !== false || apiCalls.length !== 0) {
    throw new Error("Expected silent loadStickers to skip during inflight write");
  }
  st.stickerInflightIds.delete(999);

  // P1-2: deleting last sticker in active category clears category & reloads
  await ctx.handleDeleteSticker(st.stickers[0]);
  await new Promise((r) => setTimeout(r, 10));
  if (st.stickerCategory !== "") {
    throw new Error("Expected stickerCategory reset, got " + st.stickerCategory);
  }
  const reloadedAll = apiCalls.some(
    (c) =>
      c.method === "GET" &&
      c.url.startsWith("/api/stickers?") &&
      !c.url.includes("category=cats")
  );
  if (!reloadedAll) {
    throw new Error("Expected all-category reload: " + JSON.stringify(apiCalls));
  }
  console.log("PR117_P1_REGRESSION_OK");
})().catch((e) => { console.error(e); process.exit(1); });
"""
    proc = subprocess.run(
        [node_bin, "-e", script, str(webui_js)],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, (
        f"Node P1 regression failed: {proc.stderr}\n{proc.stdout}"
    )
    assert "PR117_P1_REGRESSION_OK" in proc.stdout
