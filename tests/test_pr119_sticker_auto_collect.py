"""PR #119 tests: dual-track sticker auto-collect, guardrails, pin, and WebUI."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from spectra.config import (
    HOT_RELOAD_STICKERS_FIELDS,
    AppConfig,
    StickerConfig,
    config_change_requires_restart,
)
from spectra.db import Database
from spectra.jev import JevStickerCollectResult
from spectra.messages import MessageStore
from spectra.model_calls import (
    PROTECTED_BACKGROUND_SCENES,
    is_background_trace_id,
)
from spectra.model_transport import get_current_session_key, get_current_trace_id
from spectra.sticker_collector import StickerCollector
from spectra.stickers import (
    _MIGRATIONS,
    StickerStore,
    build_collect_sticker_tool,
    get_or_create_sticker_preview_sync,
    sticker_preview_path,
)
from spectra.usage import resolve_usage_agent
from spectra.vision import save_media_cache_sync
from spectra.webui import create_webui_app


def _make_png(
    size: tuple[int, int] = (64, 64),
    *,
    seed: int = 0,
) -> bytes:
    """Create a deterministic PNG with distinct spatial gradient for unique dHash."""
    w, h = size
    img = Image.new("RGB", (w, h))
    px = img.load()
    assert px is not None
    for y in range(h):
        for x in range(w):
            r = (x * (seed + 3) + y * 5 + seed * 37) % 256
            g = (y * (seed + 7) + x * 2 + seed * 19) % 256
            b = ((x ^ y) * (seed + 11) + seed * 53) % 256
            px[x, y] = (r, g, b)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_gif(size: tuple[int, int] = (48, 180)) -> bytes:
    f1 = Image.new("RGB", size, (220, 60, 60))
    f2 = Image.new("RGB", size, (60, 60, 220))
    buf = io.BytesIO()
    f1.save(buf, format="GIF", save_all=True, append_images=[f2], duration=100, loop=0)
    return buf.getvalue()


class _FakeJevClient:
    def __init__(
        self,
        *,
        should_collect: bool = True,
        degraded: bool = False,
        configured: bool = True,
    ) -> None:
        self.is_configured = configured
        self.should_collect = should_collect
        self.degraded = degraded
        self.calls: list[dict[str, Any]] = []
        self.trace_ids: list[str | None] = []
        self.session_keys: list[str | None] = []

    async def evaluate_sticker_collect(self, **kwargs: Any) -> JevStickerCollectResult:
        self.calls.append(kwargs)
        self.trace_ids.append(get_current_trace_id())
        self.session_keys.append(get_current_session_key())
        return JevStickerCollectResult(
            should_collect=False if self.degraded else self.should_collect,
            probability=None
            if self.degraded
            else (0.9 if self.should_collect else 0.1),
            degraded=self.degraded,
        )


def test_config_defaults_hot_reload_and_example() -> None:
    cfg = StickerConfig()
    assert cfg.allow_collect_tool is True
    assert cfg.auto_collect_popular_enabled is True
    assert cfg.auto_collect_popular_min_speakers == 2
    assert cfg.auto_collect_popular_min_count == 3
    assert cfg.auto_collect_allow_meme is False
    assert cfg.auto_collect_require_review is False
    assert cfg.auto_collect_scope == "global"
    assert cfg.auto_collect_max_bytes == 3 * 1024 * 1024
    assert cfg.max_auto_stickers == 100
    assert cfg.auto_collect_evict_grace_days == 7
    assert cfg.auto_collect_cooldown_seconds == 1800
    assert cfg.auto_collect_daily_limit == 10

    expected_fields = {
        "allow_collect_tool",
        "auto_collect_popular_enabled",
        "auto_collect_popular_min_speakers",
        "auto_collect_popular_min_count",
        "auto_collect_allow_meme",
        "auto_collect_require_review",
        "auto_collect_scope",
        "auto_collect_max_bytes",
        "max_auto_stickers",
        "auto_collect_evict_grace_days",
        "auto_collect_cooldown_seconds",
    }
    assert expected_fields <= HOT_RELOAD_STICKERS_FIELDS

    before = AppConfig()
    after = before.model_copy(
        update={
            "stickers": before.stickers.model_copy(
                update={
                    "allow_collect_tool": False,
                    "auto_collect_require_review": True,
                    "auto_collect_scope": "group",
                    "max_auto_stickers": 50,
                }
            )
        }
    )
    assert config_change_requires_restart(before, after) is False

    example_path = Path(__file__).resolve().parent.parent / "config.example.json"
    parsed = AppConfig.model_validate_json(example_path.read_text(encoding="utf-8"))
    assert parsed.stickers.allow_collect_tool is True
    assert parsed.stickers.auto_collect_require_review is False
    assert parsed.stickers.auto_collect_scope == "global"


def test_trace_prefix_and_usage_agent_alignment() -> None:
    assert is_background_trace_id("sticker_collect:10001:abcdef12") is True
    assert "jev_sticker_collect" in PROTECTED_BACKGROUND_SCENES
    assert resolve_usage_agent("jev_sticker_collect", "jev") == "jev"


async def test_sqlite_idempotent_migration_and_readonly_legacy_compat(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy.db"
    # Simulate a v1 DB with an existing sticker row.
    async with Database(db_path) as db:
        await db.migrate("stickers", (_MIGRATIONS[0],))
        await db.execute(
            "INSERT INTO stickers (sha256, file_path, created_at, updated_at) "
            "VALUES (?, ?, ?, ?)",
            ("a" * 64, str(tmp_path / "old.png"), 1000, 1000),
        )

    # Read-only replay handle without calling init() must read legacy v1 rows cleanly.
    async with Database(db_path, read_only=True) as ro_db:
        ro_store = StickerStore(ro_db, StickerConfig(storage_dir=tmp_path / "stk"))
        rows = await ro_store.list_stickers(include_disabled=True)
        assert len(rows) == 1
        assert rows[0].sha256 == "a" * 64
        assert rows[0].pinned is False
        got = await ro_store.get_sticker(rows[0].id)
        assert got is not None and got.pinned is False

    # Writable init() migrates v1 -> v2 with zero data loss and is idempotent.
    async with Database(db_path) as db:
        store = StickerStore(db, StickerConfig(storage_dir=tmp_path / "stk"))
        await store.init()
        await store.init()
        rows = await store.list_stickers(include_disabled=True)
        assert len(rows) == 1
        assert rows[0].sha256 == "a" * 64
        assert rows[0].pinned is False
        pinned = await store.set_sticker_pinned(rows[0].id, True)
        assert pinned is not None and pinned.pinned is True


async def test_four_guardrails_and_delete_blacklist_unblock(tmp_path: Path) -> None:
    db_path = tmp_path / "bot.db"
    cfg = StickerConfig(
        storage_dir=tmp_path / "stk",
        auto_collect_allow_meme=False,
        auto_collect_max_bytes=20_000,
    )
    async with Database(db_path) as db:
        store = StickerStore(db, cfg)
        await store.init()
        collector = StickerCollector(store, db=db, config_getter=lambda: cfg)

        good_png = _make_png((64, 64), seed=1)

        # Gate 1: hard reject nsfw / other; reject meme unless allowed.
        out_nsfw = await collector.collect_bytes(
            good_png, source="auto_tool", kind="sticker", category="nsfw"
        )
        assert not out_nsfw.ok and out_nsfw.status == "rejected_nsfw"

        out_other = await collector.collect_bytes(
            good_png, source="auto_tool", kind="image", category="other"
        )
        assert not out_other.ok and out_other.status == "rejected_other"

        out_meme = await collector.collect_bytes(
            good_png, source="auto_tool", kind="meme", category="meme"
        )
        assert not out_meme.ok and out_meme.status == "rejected_meme_disabled"

        # Gate 2: reject oversized, invalid bytes, and long screenshot aspect ratio.
        out_big = await collector.collect_bytes(
            b"\x89PNG" + b"x" * 25_000, source="auto_tool", kind="sticker"
        )
        assert not out_big.ok and out_big.status == "rejected_size"

        out_bad = await collector.collect_bytes(
            b"not-an-image", source="auto_tool", kind="sticker"
        )
        assert not out_bad.ok and out_bad.status == "rejected_invalid_image"

        long_screenshot = _make_png((100, 500), seed=2)
        out_long = await collector.collect_bytes(
            long_screenshot, source="auto_tool", kind="sticker"
        )
        assert not out_long.ok and out_long.status == "rejected_aspect_ratio"

        # Animated GIF is allowed even with tall dimensions.
        tall_gif = _make_gif((48, 180))
        out_gif = await collector.collect_bytes(
            tall_gif, source="auto_tool", kind="sticker"
        )
        assert out_gif.ok and out_gif.sticker is not None
        assert out_gif.sticker.scope == "global"
        assert out_gif.sticker.enabled is True

        # Good square PNG succeeds, then duplicate is skipped.
        out_ok = await collector.collect_bytes(
            good_png, source="auto_tool", kind="sticker", category="sticker"
        )
        assert out_ok.ok and out_ok.sticker is not None
        rec = out_ok.sticker

        out_dup = await collector.collect_bytes(
            good_png, source="auto_tool", kind="sticker", category="sticker"
        )
        assert not out_dup.ok and out_dup.status == "duplicate"

        # Deleting permanently blacklists sha256 + dhash to prevent re-stealing.
        assert await store.delete_sticker(rec.id) is True
        assert await store.is_rejected_candidate(rec.sha256, rec.dhash) is True

        out_resteal = await collector.collect_bytes(
            good_png, source="auto_tool", kind="sticker", category="sticker"
        )
        assert not out_resteal.ok and out_resteal.status == "rejected_blacklisted"

        # Manual re-import automatically clears the blacklist for that sha256.
        re_rec, re_status = await store.add_sticker_bytes(
            good_png, scope="global", source="manual", use_vlm=False
        )
        assert re_status == "added" and re_rec is not None
        assert await store.is_rejected_candidate(rec.sha256) is False
        await store.close()


async def test_track1_collect_tool_seq_ref_turn_limit_and_scope(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    cache_dir = tmp_path / "media_cache"
    now_box = [1_700_000_000.0]
    cfg = StickerConfig(
        storage_dir=tmp_path / "stk",
        auto_collect_cooldown_seconds=300,
    )
    async with Database(db_path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        store = StickerStore(db, cfg, time_fn=lambda: now_box[0])
        await store.init()

        png1 = _make_png((64, 64), seed=10)
        png2 = _make_png((64, 64), seed=25)
        sha1, _ = save_media_cache_sync(cache_dir, png1)
        sha2, _ = save_media_cache_sync(cache_dir, png2)

        _id1, seq1 = await msg_store.append_message_with_seq(
            group_id="g100",
            user_id="u1",
            sender_name="Alice",
            role="user",
            content="[表情包: 笑死]",
            created_at=int(now_box[0]),
            media=[
                {
                    "kind": "sticker",
                    "sha256": sha1,
                    "category": "sticker",
                    "caption": "猫猫笑喷",
                }
            ],
        )
        await msg_store.append_message_with_seq(
            group_id="g100",
            user_id="u2",
            sender_name="Bob",
            role="user",
            content="[表情包: 无语]",
            created_at=int(now_box[0]) + 1,
            media=[
                {
                    "kind": "sticker",
                    "sha256": sha2,
                    "category": "sticker",
                    "caption": "狗子无语",
                }
            ],
        )

        collector = StickerCollector(
            store,
            db=db,
            config_getter=lambda: cfg,
            media_cache_dir=cache_dir,
            message_store=msg_store,
            time_fn=lambda: now_box[0],
        )
        trace_events: list[dict[str, Any]] = []
        tool = build_collect_sticker_tool(
            store,
            group_id="g100",
            user_id="u1",
            collector=collector,
            on_result=trace_events.append,
        )

        # Call 1 by #seq succeeds and defaults to global + enabled=True.
        res1 = json.loads(await tool.handler(media_ref=f"#{seq1}", reason="太好笑了"))
        assert res1["ok"] is True
        assert res1["scope"] == "global"
        assert res1["enabled"] is True
        assert res1["source"] == "auto_tool"

        # Call 2 in the same turn is blocked by per-turn limit=1.
        res2 = json.loads(await tool.handler(media_ref=sha2[:10], reason="再收一张"))
        assert res2["ok"] is False
        assert res2["status"] == "turn_limit"
        assert len(trace_events) == 2

        # New turn within cooldown is blocked; after cooldown it succeeds by sha prefix.
        tool2 = build_collect_sticker_tool(
            store, group_id="g100", user_id="u1", collector=collector
        )
        res_cd = json.loads(await tool2.handler(media_ref=sha2[:10]))
        assert res_cd["ok"] is False and res_cd["status"] == "cooldown"

        now_box[0] += 301.0
        cfg = cfg.model_copy(
            update={"auto_collect_scope": "group", "auto_collect_require_review": True}
        )
        res_ok2 = json.loads(await tool2.handler(media_ref=sha2[:10]))
        assert res_ok2["ok"] is True
        assert res_ok2["scope"] == "group:g100"
        assert res_ok2["enabled"] is False
        await store.close()


async def test_track2_popular_consensus_jev_and_reject_cache(tmp_path: Path) -> None:
    db_path = tmp_path / "bot.db"
    cache_dir = tmp_path / "media_cache"
    now_ts = 1_700_000_000
    cfg = StickerConfig(
        storage_dir=tmp_path / "stk",
        auto_collect_popular_min_speakers=2,
        auto_collect_popular_min_count=3,
        auto_collect_cooldown_seconds=0,
    )
    async with Database(db_path) as db:
        store = StickerStore(db, cfg, time_fn=lambda: float(now_ts))
        await store.init()

        png_ok = _make_png((64, 64), seed=31)
        png_rej = _make_png((64, 64), seed=47)
        sha_ok, _ = save_media_cache_sync(cache_dir, png_ok)
        sha_rej, _ = save_media_cache_sync(cache_dir, png_rej)

        fake_jev = _FakeJevClient(should_collect=True)
        collector = StickerCollector(
            store,
            db=db,
            config_getter=lambda: cfg,
            jev_client_getter=lambda: fake_jev,
            media_cache_dir=cache_dir,
            persona_style_getter=lambda _g, _u: "毒舌猫娘",
            time_fn=lambda: float(now_ts),
        )

        # First sight: 0 model calls!
        o1 = await collector.observe_inbound_sticker(
            group_id="g200",
            speaker_id="u1",
            sha256=sha_ok,
            kind="sticker",
            category="sticker",
            caption="流泪猫猫头",
            now=now_ts,
        )
        assert not o1.ok and o1.status == "observed"
        assert len(fake_jev.calls) == 0

        # Second distinct speaker (seen=2 < min_count=3): still observed under AND rule.
        o2 = await collector.observe_inbound_sticker(
            group_id="g200",
            speaker_id="u2",
            sha256=sha_ok,
            kind="sticker",
            category="sticker",
            caption="流泪猫猫头",
            now=now_ts + 5,
        )
        assert not o2.ok and o2.status == "observed"
        assert len(fake_jev.calls) == 0

        # Third sighting (2 speakers AND 3 sightings) triggers 1 pure-text Jev call.
        o3 = await collector.observe_inbound_sticker(
            group_id="g200",
            speaker_id="u1",
            sha256=sha_ok,
            kind="sticker",
            category="sticker",
            caption="流泪猫猫头",
            now=now_ts + 8,
        )
        assert o3.ok and o3.sticker is not None
        assert o3.sticker.source == "auto_popular"
        assert o3.sticker.scope == "global"
        assert o3.sticker.enabled is True
        assert len(fake_jev.calls) == 1
        assert fake_jev.calls[0]["speaker_count"] == 2
        assert fake_jev.calls[0]["seen_count"] == 3
        assert fake_jev.calls[0]["persona_style"] == "毒舌猫娘"
        assert fake_jev.trace_ids[0] == f"sticker_collect:g200:{sha_ok[:8]}"
        assert fake_jev.session_keys[0] == "group:g200"

        # Rejected sticker writes 30-day reject cache and never re-calls Jev.
        fake_jev.should_collect = False
        await collector.observe_inbound_sticker(
            group_id="g200",
            speaker_id="u1",
            sha256=sha_rej,
            kind="sticker",
            category="sticker",
            caption="无聊截图",
            now=now_ts + 10,
        )
        await collector.observe_inbound_sticker(
            group_id="g200",
            speaker_id="u2",
            sha256=sha_rej,
            kind="sticker",
            category="sticker",
            caption="无聊截图",
            now=now_ts + 12,
        )
        o_rej = await collector.observe_inbound_sticker(
            group_id="g200",
            speaker_id="u1",
            sha256=sha_rej,
            kind="sticker",
            category="sticker",
            caption="无聊截图",
            now=now_ts + 15,
        )
        assert not o_rej.ok and o_rej.status == "jev_rejected"
        assert len(fake_jev.calls) == 2
        assert await store.is_rejected_candidate(sha_rej, now=now_ts + 20) is True
        assert (
            await store.is_rejected_candidate(sha_rej, now=now_ts + 31 * 86400) is False
        )

        # Another group seeing the same rejected sha256 hits reject cache (0 Jev calls).
        await collector.observe_inbound_sticker(
            group_id="g201",
            speaker_id="u3",
            sha256=sha_rej,
            kind="sticker",
            category="sticker",
            caption="无聊截图",
            now=now_ts + 20,
        )
        o_cached = await collector.observe_inbound_sticker(
            group_id="g201",
            speaker_id="u4",
            sha256=sha_rej,
            kind="sticker",
            category="sticker",
            caption="无聊截图",
            now=now_ts + 25,
        )
        assert not o_cached.ok and o_cached.status == "rejected_blacklisted"
        assert len(fake_jev.calls) == 2

        # Without Jev, fail-closed (no collection).
        png_nojev = _make_png((64, 64), seed=71)
        sha_nojev, _ = save_media_cache_sync(cache_dir, png_nojev)
        collector_nojev = StickerCollector(
            store,
            db=db,
            config_getter=lambda: cfg,
            jev_client_getter=lambda: None,
            media_cache_dir=cache_dir,
            time_fn=lambda: float(now_ts),
        )
        await collector_nojev.observe_inbound_sticker(
            group_id="g200", speaker_id="u1", sha256=sha_nojev, kind="sticker"
        )
        await collector_nojev.observe_inbound_sticker(
            group_id="g200", speaker_id="u2", sha256=sha_nojev, kind="sticker"
        )
        o_nojev = await collector_nojev.observe_inbound_sticker(
            group_id="g200", speaker_id="u1", sha256=sha_nojev, kind="sticker"
        )
        assert not o_nojev.ok and o_nojev.status == "jev_unavailable"
        await store.close()


async def test_deterministic_eviction_protects_pinned_manual_and_grace(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "evict.db"
    storage_dir = tmp_path / "stk"
    base_ts = 1_700_000_000
    now_ts = base_ts + 20 * 86400
    cfg = StickerConfig(
        storage_dir=storage_dir,
        max_auto_stickers=2,
        auto_collect_evict_grace_days=7,
    )
    async with Database(db_path) as db:
        store = StickerStore(db, cfg, time_fn=lambda: float(now_ts))
        await store.init()

        # Manual sticker: never counted or evicted.
        manual_rec, _ = await store.add_sticker_bytes(
            _make_png((64, 64), seed=1),
            source="manual",
            use_vlm=False,
            now=base_ts,
        )
        assert manual_rec is not None

        # Auto sticker 1: old (20d), 0 uses -> lowest score, should be evicted!
        old_low, _ = await store.add_sticker_bytes(
            _make_png((64, 64), seed=12),
            source="auto_tool",
            use_vlm=False,
            now=base_ts,
        )
        assert old_low is not None
        # Pre-generate preview thumbnail so we verify cleanup of .thumbs/v2/ too.
        thumb = sticker_preview_path(storage_dir, old_low.sha256)
        assert thumb is not None
        get_or_create_sticker_preview_sync(
            Path(old_low.file_path), storage_dir, old_low.sha256, old_low.mime_type
        )
        assert thumb.is_file()

        # Auto sticker 2: old (20d), 0 uses, BUT pinned=1 -> protected!
        old_pinned, _ = await store.add_sticker_bytes(
            _make_png((64, 64), seed=23),
            source="auto_popular",
            use_vlm=False,
            now=base_ts,
        )
        assert old_pinned is not None
        await store.set_sticker_pinned(old_pinned.id, True)

        # Auto sticker 3: old (20d), 10 uses -> high activity score, kept!
        old_hot, _ = await store.add_sticker_bytes(
            _make_png((64, 64), seed=34),
            source="auto_tool",
            use_vlm=False,
            now=base_ts,
        )
        assert old_hot is not None
        for _ in range(10):
            await store.record_used([old_hot.id], now=now_ts - 100)

        # Auto sticker 4: fresh (2d < 7d grace period), 0 uses -> protected by grace!
        fresh_new, _ = await store.add_sticker_bytes(
            _make_png((64, 64), seed=45),
            source="auto_popular",
            use_vlm=False,
            now=now_ts - 2 * 86400,
        )
        assert fresh_new is not None

        # Unpinned auto count is 3 > max_auto=2 -> evict 1.
        evicted = await store.evict_auto_stickers_if_needed(now=now_ts)
        assert evicted == [old_low.id]
        assert await store.get_sticker(old_low.id) is None
        assert not await asyncio.to_thread(Path(old_low.file_path).exists)
        assert not await asyncio.to_thread(thumb.exists)
        # Evicted sticker is NOT permanently blacklisted.
        assert await store.is_rejected_candidate(old_low.sha256) is False

        # Protected rows remain intact.
        for kept_id in (manual_rec.id, old_pinned.id, old_hot.id, fresh_new.id):
            assert await store.get_sticker(kept_id) is not None
        await store.close()


async def test_webui_pin_endpoint_source_filter_and_replay_guard(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "bot.db"
    stk_dir = tmp_path / "stickers"
    cfg = AppConfig()
    cfg = cfg.model_copy(
        update={
            "memory": cfg.memory.model_copy(update={"db_path": db_path}),
            "stickers": cfg.stickers.model_copy(update={"storage_dir": stk_dir}),
            "webui": cfg.webui.model_copy(update={"auth_token": "tok-pr119"}),
        }
    )
    cfg_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    async with Database(db_path) as db:
        store = StickerStore(db, cfg.stickers)
        await store.init()
        rec_manual, _ = await store.add_sticker_bytes(
            _make_png((64, 64), seed=5), source="manual", use_vlm=False
        )
        rec_auto, _ = await store.add_sticker_bytes(
            _make_png((64, 64), seed=19), source="auto_tool", use_vlm=False
        )
        assert rec_manual is not None and rec_auto is not None

        app = create_webui_app(cfg.webui, config_path=cfg_path, sticker_store=store)
        client = app.test_client()
        headers = {
            "Authorization": "Bearer tok-pr119",
            "Host": "127.0.0.1:6200",
            "Origin": "http://127.0.0.1:6200",
        }

        # Filter by source=auto_tool
        resp_list = await client.get("/api/stickers?source=auto_tool", headers=headers)
        assert resp_list.status_code == 200
        data_list = await resp_list.get_json()
        assert [s["id"] for s in data_list["stickers"]] == [rec_auto.id]
        assert data_list["stickers"][0]["pinned"] is False
        assert data_list["stickers"][0]["source"] == "auto_tool"

        # Pin sticker
        resp_pin = await client.post(
            f"/api/stickers/{rec_auto.id}/pin",
            json={"pinned": True},
            headers=headers,
        )
        assert resp_pin.status_code == 200
        data_pin = await resp_pin.get_json()
        assert data_pin["sticker"]["pinned"] is True

        # Validation error on non-boolean pinned
        resp_bad = await client.post(
            f"/api/stickers/{rec_auto.id}/pin",
            json={"pinned": "yes"},
            headers=headers,
        )
        assert resp_bad.status_code == 400

        # 404 on unknown sticker
        resp_404 = await client.post(
            "/api/stickers/999999/pin",
            json={"pinned": True},
            headers=headers,
        )
        assert resp_404.status_code == 404

        # Replay read-only guard returns 403
        resp_replay = await client.post(
            f"/api/stickers/{rec_auto.id}/pin?run_id=replay_001",
            json={"pinned": False},
            headers=headers,
        )
        assert resp_replay.status_code == 403
        await store.close()


def test_webui_js_sticker_source_and_pin_helpers_node_esm() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    js_path = repo_root / "spectra" / "static" / "webui.js"
    script = f"""
import {{
  formatStickerSourceLabel,
  matchesStickerFilter,
  areStickerListsEqual,
}} from {json.dumps(js_path.as_uri())};

const chk = (ok, msg) => {{ if (!ok) throw new Error(msg); }};
chk(formatStickerSourceLabel("auto_tool") === "AI心动", "auto_tool");
chk(formatStickerSourceLabel("auto_popular") === "群友高频", "auto_popular");
chk(formatStickerSourceLabel("meme_pack") === "图包", "meme_pack");
chk(formatStickerSourceLabel("qq_favorite") === "QQ收藏", "qq_favorite");
chk(formatStickerSourceLabel("manual") === "手工", "manual");

const s1 = {{
  id: 1, enabled: true, pinned: false, source: "auto_tool",
  category: "funny", description: "cat",
}};
const s2 = {{ ...s1, pinned: true }};
chk(matchesStickerFilter(s1, {{ source: "auto_tool" }}), "source match");
chk(!matchesStickerFilter(s1, {{ source: "manual" }}), "source mismatch");
chk(!areStickerListsEqual([s1], [s2]), "pinned diff invalidates equality");
console.log("OK");
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout

    # Ensure zero innerHTML introduced in webui.js
    js_text = js_path.read_text(encoding="utf-8")
    assert "innerHTML" not in js_text


async def test_resolve_media_ref_session_isolation_and_numeric_hex_prefix(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "iso.db"
    cache_dir = tmp_path / "media_cache"
    cfg = StickerConfig(
        storage_dir=tmp_path / "stk",
        auto_collect_cooldown_seconds=0,
    )
    async with Database(db_path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        store = StickerStore(db, cfg)
        await store.init()

        # Put a sticker in private chat — must NOT be readable from group g1.
        private_png = _make_png((64, 64), seed=77)
        private_sha, _ = save_media_cache_sync(cache_dir, private_png)
        await msg_store.append_message(
            group_id=None,
            user_id="owner_u1",
            sender_name="Owner",
            role="user",
            content="[表情包: 私聊图]",
            created_at=1_700_000_000,
            media=[
                {
                    "kind": "sticker",
                    "sha256": private_sha,
                    "category": "sticker",
                    "caption": "私聊专属图",
                }
            ],
        )

        # Put a sticker in group g1 whose sha256 starts with 8 all-digit hex chars.
        group_png = _make_png((64, 64), seed=88)
        numeric_sha = "12345678" + ("a" * 56)
        save_media_cache_sync(cache_dir, group_png, sha256=numeric_sha)
        await msg_store.append_message_with_seq(
            group_id="g1",
            user_id="u2",
            sender_name="Member",
            role="user",
            content="[表情包: 数字前缀]",
            created_at=1_700_000_005,
            media=[
                {
                    "kind": "sticker",
                    "sha256": numeric_sha,
                    "category": "sticker",
                    "caption": "纯数字前缀图",
                }
            ],
        )

        collector = StickerCollector(
            store,
            db=db,
            config_getter=lambda: cfg,
            media_cache_dir=cache_dir,
            message_store=msg_store,
        )

        # Cross-session attempt from group g1 targeting private_sha prefix MUST fail.
        leak_res = await collector.collect_by_tool(
            media_ref=private_sha[:10],
            group_id="g1",
            user_id="u2",
        )
        assert leak_res.ok is False
        assert leak_res.status == "not_found"

        # All-digit 8-char sha256 prefix without '#' falls through to hex match.
        num_res = await collector.collect_by_tool(
            media_ref="12345678",
            group_id="g1",
            user_id="u2",
        )
        assert num_res.ok is True
        assert num_res.sticker is not None
        assert num_res.sticker.source == "auto_tool"
        await store.close()


async def test_director_held_batch_does_not_double_observe_stickers(
    tmp_path: Path,
) -> None:
    from spectra.bot import SpectraBot, _DirectorGroupState
    from spectra.napcat import InboundMessage

    db_path = tmp_path / "hold.db"
    cfg = AppConfig()
    cfg = cfg.model_copy(
        update={
            "memory": cfg.memory.model_copy(update={"db_path": db_path}),
            "stickers": cfg.stickers.model_copy(
                update={
                    "storage_dir": tmp_path / "stk",
                    "auto_collect_popular_enabled": True,
                }
            ),
            "director": cfg.director.model_copy(
                update={"debounce_min_sec": 0.0, "debounce_max_sec": 0.0}
            ),
        }
    )

    observed_ids: list[int] = []

    bot = SpectraBot(cfg, sleep_fn=lambda _s: asyncio.sleep(0))
    m1 = InboundMessage(
        group_id="g9",
        user_id="u1",
        self_id="999",
        sender_name="U1",
        message_id="m1",
        content="[表情包]",
        timestamp=1_700_000_000,
        is_mentioned_bot=False,
        starts_with_at_other=False,
        db_id=101,
    )
    m2 = InboundMessage(
        group_id="g9",
        user_id="u2",
        self_id="999",
        sender_name="U2",
        message_id="m2",
        content="[表情包]",
        timestamp=1_700_000_001,
        is_mentioned_bot=False,
        starts_with_at_other=False,
        db_id=102,
    )

    async def _fake_refresh(_gid: str, batch: tuple[InboundMessage, ...]):
        return batch

    async def _fake_recalled(**_kw: Any) -> bool:
        return False

    calls = 0

    async def _fake_process(
        _gid: str,
        _batch: tuple[InboundMessage, ...],
        *,
        wait_context: str | None = None,
        **_kw: Any,
    ) -> bool:
        nonlocal calls
        calls += 1
        return calls == 1  # Hold on first call (m1)

    bot._wait_and_refresh_batch_vision = _fake_refresh  # type: ignore[method-assign]
    bot._is_message_recalled = _fake_recalled  # type: ignore[method-assign]
    bot._process_director_batch = _fake_process  # type: ignore[method-assign]
    bot._hold_director_wait_batch = (  # type: ignore[method-assign]
        lambda gid, batch: setattr(
            bot._director_states.setdefault(gid, _DirectorGroupState()),
            "held_batch",
            batch,
        )
    )
    bot._schedule_inbound_sticker_observations = (  # type: ignore[method-assign]
        lambda _gid, batch: observed_ids.extend(int(m.db_id) for m in batch)
    )

    # 1) Initial batch [m1] -> observed once, then held.
    bot._director_queues["g9"] = [m1]
    bot._director_states["g9"] = _DirectorGroupState(deadline=0.0)
    await bot._director_group_worker("g9")
    assert observed_ids == [101]

    # 2) Resumed batch (held [m1] + incoming [m2]) -> only m2 observed!
    bot._director_queues["g9"] = [m2]
    bot._director_states["g9"].deadline = 0.0
    await bot._director_group_worker("g9")
    assert observed_ids == [101, 102]

    # 3) Timeout replay of held [m1] -> 0 new observations!
    bot._director_states["g9"] = _DirectorGroupState(
        held_batch=(m1,), wait_timeout_due=True
    )
    await bot._director_group_worker("g9")
    assert observed_ids == [101, 102]
