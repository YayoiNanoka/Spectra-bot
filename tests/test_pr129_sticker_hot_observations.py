"""PR #129 tests: hot sticker observations, identity_sha256 alignment, AND consensus,
cross-group aggregation, 30-day GC, WebUI hot APIs, and pure-DOM frontend helpers."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from spectra.config import AppConfig, StickerConfig
from spectra.db import Database
from spectra.jev import JevStickerCollectResult
from spectra.sticker_collector import StickerCollector
from spectra.stickers import _MIGRATIONS, StickerStore
from spectra.vision import find_cached_media_file, save_media_cache_sync
from spectra.webui import create_webui_app


def _make_png(size: tuple[int, int] = (64, 64), *, seed: int = 0) -> bytes:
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


def _make_jpeg_thumb(size: tuple[int, int] = (48, 48), *, seed: int = 0) -> bytes:
    w, h = size
    img = Image.new("RGB", (w, h))
    px = img.load()
    assert px is not None
    for y in range(h):
        for x in range(w):
            px[x, y] = (
                (x * (seed + 5) + 13) % 256,
                (y * (seed + 9) + 29) % 256,
                ((x + y) * (seed + 3)) % 256,
            )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


class _FakeJevClient:
    def __init__(self, *, should_collect: bool = True) -> None:
        self.is_configured = True
        self.should_collect = should_collect
        self.calls: list[dict[str, Any]] = []

    async def evaluate_sticker_collect(self, **kwargs: Any) -> JevStickerCollectResult:
        self.calls.append(kwargs)
        return JevStickerCollectResult(
            should_collect=self.should_collect,
            probability=0.9 if self.should_collect else 0.1,
            degraded=False,
        )


async def test_identity_sha256_alignment_on_reencoded_cache(tmp_path: Path) -> None:
    db_path = tmp_path / "bot.db"
    cache_dir = tmp_path / "media_cache"
    now_ts = 1_750_000_000
    cfg = StickerConfig(
        storage_dir=tmp_path / "stk",
        auto_collect_popular_min_speakers=2,
        auto_collect_popular_min_count=3,
        auto_collect_cooldown_seconds=0,
    )
    async with Database(db_path) as db:
        store = StickerStore(db, cfg, time_fn=lambda: float(now_ts))
        await store.init()

        # Simulate inbound original image sha256 != re-encoded thumbnail bytes sha256.
        orig_sha = "1" * 64
        thumb_bytes = _make_jpeg_thumb((48, 48), seed=7)
        thumb_sha = hashlib.sha256(thumb_bytes).hexdigest()
        assert thumb_sha != orig_sha
        save_media_cache_sync(cache_dir, thumb_bytes, sha256=orig_sha)

        fake_jev = _FakeJevClient(should_collect=True)
        collector = StickerCollector(
            store,
            db=db,
            config_getter=lambda: cfg,
            jev_client_getter=lambda: fake_jev,
            media_cache_dir=cache_dir,
            time_fn=lambda: float(now_ts),
        )

        await collector.observe_inbound_sticker(
            group_id="g1", speaker_id="u1", sha256=orig_sha, kind="sticker", now=now_ts
        )
        await collector.observe_inbound_sticker(
            group_id="g1",
            speaker_id="u2",
            sha256=orig_sha,
            kind="sticker",
            now=now_ts + 1,
        )
        res = await collector.observe_inbound_sticker(
            group_id="g1",
            speaker_id="u1",
            sha256=orig_sha,
            kind="sticker",
            now=now_ts + 2,
        )
        assert res.ok and res.sticker is not None
        assert res.sticker.sha256 == orig_sha
        assert Path(res.sticker.file_path).stem == orig_sha
        assert await store.has_sticker_candidate(orig_sha, scope="global") is True

        # Hot observations join & batch observation count match exact orig_sha.
        counts = await store.get_observation_counts_for_shas([orig_sha])
        assert counts[orig_sha]["seen_count"] == 3
        assert counts[orig_sha]["speaker_count"] == 2
        items, total, _groups = await store.list_hot_observations(now=now_ts + 10)
        assert total == 1
        assert items[0]["sha256"] == orig_sha
        assert items[0]["status"] == "collected"
        assert items[0]["sticker_id"] == res.sticker.id
        await store.close()


async def test_consensus_and_rule_blocks_single_speaker_spam(tmp_path: Path) -> None:
    db_path = tmp_path / "bot.db"
    cache_dir = tmp_path / "media_cache"
    now_ts = 1_750_000_000
    cfg = StickerConfig(
        storage_dir=tmp_path / "stk",
        auto_collect_popular_min_speakers=2,
        auto_collect_popular_min_count=3,
        auto_collect_cooldown_seconds=0,
    )
    async with Database(db_path) as db:
        store = StickerStore(db, cfg, time_fn=lambda: float(now_ts))
        await store.init()

        png1 = _make_png((64, 64), seed=11)
        sha1, _ = save_media_cache_sync(cache_dir, png1)
        png2 = _make_png((64, 64), seed=22)
        sha2, _ = save_media_cache_sync(cache_dir, png2)

        fake_jev = _FakeJevClient(should_collect=True)
        collector = StickerCollector(
            store,
            db=db,
            config_getter=lambda: cfg,
            jev_client_getter=lambda: fake_jev,
            media_cache_dir=cache_dir,
            time_fn=lambda: float(now_ts),
        )

        # 1 speaker spamming 5 times -> must NOT promote.
        for i in range(5):
            o = await collector.observe_inbound_sticker(
                group_id="g1",
                speaker_id="spammer",
                sha256=sha1,
                kind="sticker",
                now=now_ts + i,
            )
            assert not o.ok and o.status == "observed"
        assert len(fake_jev.calls) == 0

        # 2 speakers with only 2 total sightings -> must NOT promote.
        o1 = await collector.observe_inbound_sticker(
            group_id="g1", speaker_id="u1", sha256=sha2, kind="sticker", now=now_ts + 10
        )
        o2 = await collector.observe_inbound_sticker(
            group_id="g1", speaker_id="u2", sha256=sha2, kind="sticker", now=now_ts + 11
        )
        assert o1.status == "observed" and o2.status == "observed"
        assert len(fake_jev.calls) == 0

        # 3rd sighting (2 speakers AND 3 sightings) -> promotes!
        o3 = await collector.observe_inbound_sticker(
            group_id="g1", speaker_id="u2", sha256=sha2, kind="sticker", now=now_ts + 12
        )
        assert o3.ok and o3.sticker is not None
        assert len(fake_jev.calls) == 1
        assert fake_jev.calls[0]["speaker_count"] == 2
        assert fake_jev.calls[0]["seen_count"] == 3
        await store.close()


async def test_cross_group_global_aggregation_group_isolation_and_dup_before_quota(
    tmp_path: Path,
    caplog: Any,
) -> None:
    db_path = tmp_path / "bot.db"
    cache_dir = tmp_path / "media_cache"
    now_ts = 1_750_000_000
    cfg = StickerConfig(
        storage_dir=tmp_path / "stk",
        auto_collect_scope="global",
        auto_collect_popular_min_speakers=2,
        auto_collect_popular_min_count=3,
        auto_collect_cooldown_seconds=0,
        auto_collect_daily_limit=1,
    )
    async with Database(db_path) as db:
        store = StickerStore(db, cfg, time_fn=lambda: float(now_ts))
        await store.init()

        sha_cross, _ = save_media_cache_sync(cache_dir, _make_png(seed=31))
        sha_same_user, _ = save_media_cache_sync(cache_dir, _make_png(seed=32))
        sha_group_only, _ = save_media_cache_sync(cache_dir, _make_png(seed=33))

        fake_jev = _FakeJevClient(should_collect=True)
        collector = StickerCollector(
            store,
            db=db,
            config_getter=lambda: cfg,
            jev_client_getter=lambda: fake_jev,
            media_cache_dir=cache_dir,
            time_fn=lambda: float(now_ts),
        )

        # Same user posting twice in gA & gB -> 1 distinct speaker -> no promotion.
        for gid in ("gA", "gA", "gB", "gB"):
            out = await collector.observe_inbound_sticker(
                group_id=gid,
                speaker_id="u_same",
                sha256=sha_same_user,
                kind="sticker",
                now=now_ts,
            )
            assert not out.ok and out.status == "observed"
        assert len(fake_jev.calls) == 0
        spks, seen, _prom = await store.get_observation_stats(
            sha_same_user, group_id=None
        )
        assert spks == 1 and seen == 4

        # gA: u1 x2, gB: u2 x1 -> global 2 speakers & 3 sightings -> triggers promotion!
        await collector.observe_inbound_sticker(
            group_id="gA", speaker_id="u1", sha256=sha_cross, kind="sticker", now=now_ts
        )
        await collector.observe_inbound_sticker(
            group_id="gA",
            speaker_id="u1",
            sha256=sha_cross,
            kind="sticker",
            now=now_ts + 1,
        )
        out_cross = await collector.observe_inbound_sticker(
            group_id="gB",
            speaker_id="u2",
            sha256=sha_cross,
            kind="sticker",
            now=now_ts + 2,
        )
        assert out_cross.ok and out_cross.sticker is not None
        assert len(fake_jev.calls) == 1
        assert fake_jev.calls[0]["speaker_count"] == 2
        assert fake_jev.calls[0]["seen_count"] == 3

        # Daily limit is now 1/1; gC must hit duplicate BEFORE daily_limit!
        caplog.clear()
        caplog.set_level(logging.INFO)
        out_c = await collector.observe_inbound_sticker(
            group_id="gC",
            speaker_id="u9",
            sha256=sha_cross,
            kind="sticker",
            now=now_ts + 5,
        )
        assert not out_c.ok and out_c.status == "duplicate"
        assert "daily_limit_reached" not in caplog.text

        # Switch to scope="group": cross-group sightings must stay isolated.
        cfg = cfg.model_copy(
            update={"auto_collect_scope": "group", "auto_collect_daily_limit": 10}
        )
        await collector.observe_inbound_sticker(
            group_id="gA",
            speaker_id="u1",
            sha256=sha_group_only,
            kind="sticker",
            now=now_ts + 10,
        )
        await collector.observe_inbound_sticker(
            group_id="gA",
            speaker_id="u1",
            sha256=sha_group_only,
            kind="sticker",
            now=now_ts + 11,
        )
        out_iso = await collector.observe_inbound_sticker(
            group_id="gB",
            speaker_id="u2",
            sha256=sha_group_only,
            kind="sticker",
            now=now_ts + 12,
        )
        assert not out_iso.ok and out_iso.status == "observed"
        assert len(fake_jev.calls) == 1
        await store.close()


async def test_popular_disabled_decoupling_utime_and_30d_lazy_gc(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    cache_dir = tmp_path / "media_cache"
    clock = [1_750_000_000.0]
    cfg = StickerConfig(
        storage_dir=tmp_path / "stk",
        auto_collect_popular_enabled=False,
        auto_collect_popular_min_speakers=2,
        auto_collect_popular_min_count=3,
    )
    async with Database(db_path) as db:
        store = StickerStore(db, cfg, time_fn=lambda: clock[0])
        await store.init()

        sha, _ = save_media_cache_sync(cache_dir, _make_png(seed=41))
        found = find_cached_media_file(cache_dir, sha)
        assert found is not None
        cached_path = found[0]
        old_mtime = clock[0] - 86400 * 10
        os.utime(cached_path, (old_mtime, old_mtime))

        fake_jev = _FakeJevClient(should_collect=True)
        collector = StickerCollector(
            store,
            db=db,
            config_getter=lambda: cfg,
            jev_client_getter=lambda: fake_jev,
            media_cache_dir=cache_dir,
            time_fn=lambda: clock[0],
        )

        # Even with popular auto-collect disabled, sightings still accumulate.
        for uid in ("u1", "u2", "u3"):
            out = await collector.observe_inbound_sticker(
                group_id="g1",
                speaker_id=uid,
                sha256=sha,
                kind="sticker",
                now=int(clock[0]),
            )
            assert not out.ok and out.status == "popular_disabled"
        assert len(fake_jev.calls) == 0
        spks, seen, _ = await store.get_observation_stats(sha, group_id=None)
        assert spks == 3 and seen == 3
        # os.utime refreshed cached media mtime
        assert cached_path.stat().st_mtime > old_mtime

        # Insert an expired observation (> 30d old) and advance > 6h for lazy GC.
        expired_sha = "e" * 64
        await db.execute(
            "INSERT INTO sticker_observations ("
            "group_id, sha256, speakers_json, seen_count, "
            "first_seen_at, last_seen_at, promoted_at"
            ") VALUES (?, ?, ?, ?, ?, ?, NULL)",
            (
                "g_old",
                expired_sha,
                '["u1"]',
                5,
                int(clock[0]) - 35 * 86400,
                int(clock[0]) - 31 * 86400,
            ),
        )
        clock[0] += 7 * 3600
        await collector.observe_inbound_sticker(
            group_id="g1",
            speaker_id="u4",
            sha256=sha,
            kind="sticker",
            now=int(clock[0]),
        )
        old_row = await db.fetchone(
            "SELECT 1 FROM sticker_observations WHERE sha256 = ?", (expired_sha,)
        )
        fresh_row = await db.fetchone(
            "SELECT seen_count FROM sticker_observations WHERE sha256 = ?", (sha,)
        )
        assert old_row is None
        assert fresh_row is not None and int(fresh_row["seen_count"]) == 4
        await store.close()


async def test_webui_hot_apis_collect_reject_unreject_and_legacy_replay(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    db_path = tmp_path / "bot.db"
    stk_dir = tmp_path / "stickers"
    cache_dir = tmp_path / "media_cache"
    cfg = AppConfig()
    cfg = cfg.model_copy(
        update={
            "db": cfg.db.model_copy(update={"path": db_path}),
            "stickers": cfg.stickers.model_copy(
                update={
                    "storage_dir": stk_dir,
                    "auto_collect_daily_limit": 1,
                    "auto_collect_popular_enabled": False,
                }
            ),
            "webui": cfg.webui.model_copy(update={"auth_token": "tok-pr129"}),
        }
    )
    cfg_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    now_ts = 1_750_000_000
    async with Database(db_path) as db:
        store = StickerStore(db, cfg.stickers, time_fn=lambda: float(now_ts))
        await store.init()
        await db.execute(
            "CREATE TABLE IF NOT EXISTS image_cache ("
            "sha256 TEXT PRIMARY KEY, caption TEXT, category TEXT, ocr_text TEXT)"
        )

        # Prepare 2 stickers: sha_a (cached + image_cache), sha_missing (uncached)
        sha_a = "a" * 64
        save_media_cache_sync(cache_dir, _make_png(seed=51), sha256=sha_a)
        await db.execute(
            "INSERT INTO image_cache (sha256, caption, category, ocr_text) "
            "VALUES (?, ?, ?, ?)",
            (sha_a, "流泪猫猫头", "sticker", "呜呜呜"),
        )
        sha_missing = "b" * 64

        await store.record_sticker_observation("g100", sha_a, "u1", now=now_ts)
        await store.record_sticker_observation("g100", sha_a, "u2", now=now_ts + 5)
        await store.record_sticker_observation("g200", sha_a, "u2", now=now_ts + 10)
        await store.record_sticker_observation("g200", sha_a, "u3", now=now_ts + 15)
        await store.record_sticker_observation(
            "g100", sha_missing, "u1", now=now_ts + 20
        )

        # Pre-reject sha_a to verify manual collect automatically clears rejection!
        await store.record_rejected_candidate(
            sha_a, reason="jev_rejected", expires_at=now_ts + 9999
        )

        app = create_webui_app(
            cfg.webui,
            config_path=cfg_path,
            sticker_store=store,
            media_cache_dir=cache_dir,
        )
        client = app.test_client()
        headers = {
            "Authorization": "Bearer tok-pr129",
            "Host": "127.0.0.1:6200",
            "Origin": "http://127.0.0.1:6200",
        }

        # 1) GET /api/stickers/hot returns aggregated stats and real-time status
        resp_hot = await client.get("/api/stickers/hot?sort=seen", headers=headers)
        assert resp_hot.status_code == 200
        hot_data = await resp_hot.get_json()
        assert hot_data["popular_enabled"] is False
        assert hot_data["total_count"] == 2
        by_sha = {it["sha256"]: it for it in hot_data["items"]}
        assert by_sha[sha_a]["seen_count"] == 4
        assert (
            by_sha[sha_a]["speaker_count"] == 3
        )  # u1, u2, u3 deduplicated across g100 & g200
        assert by_sha[sha_a]["status"] == "rejected"
        assert by_sha[sha_a]["media_available"] is True
        assert by_sha[sha_a]["caption"] == "流泪猫猫头"
        assert by_sha[sha_missing]["media_available"] is False
        assert by_sha[sha_missing]["status"] == "observing"

        # Group filter
        resp_g200 = await client.get("/api/stickers/hot?group_id=g200", headers=headers)
        g200_data = await resp_g200.get_json()
        assert g200_data["total_count"] == 1
        assert g200_data["items"][0]["seen_count"] == 2
        assert g200_data["items"][0]["speaker_count"] == 2

        # 2) POST collect on missing cache returns 404 with clear Chinese hint
        resp_404 = await client.post(
            f"/api/stickers/hot/{sha_missing}/collect", json={}, headers=headers
        )
        assert resp_404.status_code == 404
        assert "缓存已过期" in (await resp_404.get_json())["detail"]

        # 3) POST collect on sha_a succeeds (manual, no daily quota, clears reject)
        resp_col = await client.post(
            f"/api/stickers/hot/{sha_a}/collect",
            json={"group_id": "g100"},
            headers=headers,
        )
        assert resp_col.status_code == 200
        col_data = await resp_col.get_json()
        assert col_data["ok"] is True
        assert col_data["sticker"]["sha256"] == sha_a
        assert col_data["sticker"]["source"] == "manual"
        assert col_data["sticker"]["group_seen_count"] == 4
        assert col_data["sticker"]["group_speaker_count"] == 3
        assert await store.count_auto_collected_today() == 0
        assert await store.is_rejected_candidate(sha_a) is False

        # 4) GET /api/stickers attaches group_seen_count & group_speaker_count
        resp_lib = await client.get("/api/stickers", headers=headers)
        assert resp_lib.status_code == 200
        lib_data = await resp_lib.get_json()
        assert lib_data["hot_observations_count"] == 2
        assert lib_data["auto_collect_popular_enabled"] is False
        assert lib_data["stickers"][0]["group_seen_count"] == 4
        assert lib_data["stickers"][0]["group_speaker_count"] == 3

        # 5) POST reject + DELETE unreject loop
        resp_rej = await client.post(
            f"/api/stickers/hot/{sha_missing}/reject", headers=headers
        )
        assert resp_rej.status_code == 200
        assert (await resp_rej.get_json())["status"] == "rejected"
        assert await store.is_rejected_candidate(sha_missing) is True

        resp_unrej = await client.delete(
            f"/api/stickers/rejected/{sha_missing}", headers=headers
        )
        assert resp_unrej.status_code == 200
        assert (await resp_unrej.get_json())["removed"] is True
        assert await store.is_rejected_candidate(sha_missing) is False

        # 6) Replay read-only write guard returns 403 on all 3 write endpoints
        for method, url in (
            ("POST", f"/api/stickers/hot/{sha_a}/collect?run_id=r1"),
            ("POST", f"/api/stickers/hot/{sha_a}/reject?run_id=r1"),
            ("DELETE", f"/api/stickers/rejected/{sha_a}?run_id=r1"),
        ):
            resp_ro = await client.open(url, method=method, headers=headers)
            assert resp_ro.status_code == 403

        await store.close()


async def test_legacy_readonly_db_without_observations_table_degrades_gracefully(
    tmp_path: Path,
) -> None:
    legacy_db_path = tmp_path / "legacy_v1.db"
    async with Database(legacy_db_path) as db:
        await db.migrate("stickers", (_MIGRATIONS[0],))
        await db.execute(
            "INSERT INTO stickers (sha256, file_path, created_at, updated_at) "
            "VALUES (?, ?, ?, ?)",
            ("c" * 64, str(tmp_path / "c.png"), 1000, 1000),
        )

    async with Database(legacy_db_path, read_only=True, immutable=True) as ro_db:
        ro_store = StickerStore(ro_db, StickerConfig(storage_dir=tmp_path / "stk"))
        assert await ro_store.get_observation_counts_for_shas(["c" * 64]) == {}
        assert await ro_store.count_hot_observations() == 0
        items, total, groups = await ro_store.list_hot_observations()
        assert items == [] and total == 0 and groups == []
        assert await ro_store.get_observation_stats("c" * 64) == (0, 0, False)


def test_webui_js_zero_innerhtml_and_pr129_pure_helpers() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    js_path = repo_root / "spectra" / "static" / "webui.js"
    js_text = js_path.read_text(encoding="utf-8")
    assert "innerHTML" not in js_text

    script = f"""
import {{
  formatStickerGroupHeatLabel,
  formatStickerHotSpeakerLabel,
  formatStickerHotRejectReason,
  formatStickerHotRelativeTime,
  areStickerListsEqual,
}} from {json.dumps(js_path.as_uri())};

const chk = (ok, msg) => {{ if (!ok) throw new Error(msg); }};
chk(formatStickerGroupHeatLabel(0, 0) === "", "zero heat");
chk(formatStickerGroupHeatLabel(12, 4) === "近30天群聊 12 次（4人）", "heat label");
chk(formatStickerHotSpeakerLabel(5, false) === "5 人发过", "speaker normal");
chk(formatStickerHotSpeakerLabel(64, true) === "64+ 人发过", "speaker capped");
chk(
  formatStickerHotRejectReason("manual_blacklist", 0).includes("手动拉黑"),
  "manual_blacklist"
);
chk(
  formatStickerHotRejectReason("user_deleted", 0).includes("手动删图"),
  "user_deleted"
);
chk(
  formatStickerHotRejectReason("jev_rejected", 200000, 100000).includes("Jev 筛除"),
  "jev_rejected"
);
chk(
  formatStickerHotRejectReason("vlm_rejected", 0).includes("VLM 拒绝"),
  "vlm_rejected"
);
chk(formatStickerHotRelativeTime(1000, 1020) === "刚刚", "rel just now");
chk(formatStickerHotRelativeTime(1000, 4600) === "1 小时前", "rel hour");

const a = {{ id: 1, group_seen_count: 2, group_speaker_count: 1 }};
const b = {{ id: 1, group_seen_count: 5, group_speaker_count: 2 }};
chk(!areStickerListsEqual([a], [b]), "group heat diff invalidates equality");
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
