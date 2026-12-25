"""PR #124 tests: daily auto-collect quota, cooldown, TOCTOU guard, and WebUI."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import struct
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from PIL import Image
from pydantic import ValidationError

from spectra.config import (
    HOT_RELOAD_STICKERS_FIELDS,
    AppConfig,
    StickerConfig,
    config_change_requires_restart,
)
from spectra.db import Database
from spectra.embedding import EmbeddingResult
from spectra.jev import JevStickerCollectResult
from spectra.messages import MessageStore
from spectra.sticker_collector import StickerCollector
from spectra.stickers import (
    _MIGRATIONS,
    StickerStore,
    build_collect_sticker_tool,
)
from spectra.vision import save_media_cache_sync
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


class _CountingCaptioner:
    def __init__(self, *, barrier_count: int = 0) -> None:
        self.calls: int = 0
        self._barrier_count = barrier_count
        self._arrived = 0
        self._release = asyncio.Event()

    async def analyze_image_bytes(
        self, raw_bytes: bytes, *, prompt: str | None = None
    ) -> str:
        _ = (raw_bytes, prompt)
        self.calls += 1
        if self._barrier_count > 1:
            self._arrived += 1
            if self._arrived >= self._barrier_count:
                self._release.set()
            await asyncio.wait_for(self._release.wait(), timeout=5.0)
        return json.dumps(
            {
                "is_sticker": True,
                "reject_reason": "",
                "description": f"可爱猫猫表情#{self.calls}",
                "emotion_tags": ["开心", "卖萌"],
                "usage_scenarios": ["日常卖萌"],
                "ocr_text": "",
            },
            ensure_ascii=False,
        )


class _CountingEmbeddingClient:
    def __init__(self) -> None:
        self.calls: int = 0

    async def embed_one(
        self,
        text: str,
        *,
        scene: str = "embedding_sticker",
        text_type: str = "document",
        dimensions: int | None = None,
    ) -> EmbeddingResult:
        _ = (text, scene, text_type, dimensions)
        self.calls += 1
        return EmbeddingResult(
            blob=struct.pack("<4f", 1.0, 0.0, 0.0, 0.0),
            model_tag="fake-embed:4",
            dimension=4,
        )


class _CountingJevClient:
    def __init__(self, *, should_collect: bool = True) -> None:
        self.is_configured = True
        self.should_collect = should_collect
        self.calls: int = 0

    async def evaluate_sticker_collect(self, **kwargs: Any) -> JevStickerCollectResult:
        _ = kwargs
        self.calls += 1
        return JevStickerCollectResult(
            should_collect=self.should_collect,
            probability=0.9 if self.should_collect else 0.1,
            degraded=False,
        )


def test_config_defaults_validation_hot_reload_schema_and_example() -> None:
    cfg = StickerConfig()
    assert cfg.auto_collect_daily_limit == 10
    assert cfg.auto_collect_cooldown_seconds == 1800

    # Validation bounds 0..100
    assert StickerConfig(auto_collect_daily_limit=0).auto_collect_daily_limit == 0
    assert StickerConfig(auto_collect_daily_limit=100).auto_collect_daily_limit == 100
    with pytest.raises(ValidationError):
        StickerConfig(auto_collect_daily_limit=-1)
    with pytest.raises(ValidationError):
        StickerConfig(auto_collect_daily_limit=101)

    assert "auto_collect_daily_limit" in HOT_RELOAD_STICKERS_FIELDS
    assert "auto_collect_cooldown_seconds" in HOT_RELOAD_STICKERS_FIELDS

    before = AppConfig()
    after = before.model_copy(
        update={
            "stickers": before.stickers.model_copy(
                update={
                    "auto_collect_daily_limit": 25,
                    "auto_collect_cooldown_seconds": 900,
                }
            )
        }
    )
    assert config_change_requires_restart(before, after) is False

    # Schema ordering & Chinese title/description adjacent to cooldown
    schema = StickerConfig.model_json_schema()
    prop_keys = list(schema["properties"].keys())
    cd_idx = prop_keys.index("auto_collect_cooldown_seconds")
    dl_idx = prop_keys.index("auto_collect_daily_limit")
    assert dl_idx == cd_idx + 1
    dl_schema = schema["properties"]["auto_collect_daily_limit"]
    assert "每日" in dl_schema.get("title", "")
    assert "00:00" in dl_schema.get("description", "")

    # config.example.json aligned
    example_path = Path(__file__).resolve().parent.parent / "config.example.json"
    parsed = AppConfig.model_validate_json(example_path.read_text(encoding="utf-8"))
    assert parsed.stickers.auto_collect_daily_limit == 10
    assert parsed.stickers.auto_collect_cooldown_seconds == 1800


async def test_migration_backfill_idempotent_and_readonly_legacy_db_compat(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_v2.db"
    tz = ZoneInfo("Asia/Shanghai")
    ts_today = int(datetime(2026, 6, 1, 14, 0, 0, tzinfo=tz).timestamp())
    ts_yesterday = int(datetime(2026, 5, 31, 22, 0, 0, tzinfo=tz).timestamp())

    async with Database(db_path) as db:
        await db.migrate("stickers", _MIGRATIONS[:2])
        for idx, (sha, src, scope, ts) in enumerate(
            [
                ("a" * 64, "auto_tool", "global", ts_today),
                ("b" * 64, "auto_popular", "group:10001", ts_today),
                ("c" * 64, "manual", "global", ts_today),
                ("d" * 64, "auto_tool", "global", ts_yesterday),
            ]
        ):
            await db.execute(
                "INSERT INTO stickers "
                "(sha256, scope, file_path, source, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (sha, scope, str(tmp_path / f"{idx}.png"), src, ts, ts),
            )

    # Read-only replay DB (including immutable=True) degrades cleanly without writing.
    async with Database(db_path, read_only=True, immutable=True) as ro_db:
        ro_store = StickerStore(
            ro_db,
            StickerConfig(storage_dir=tmp_path / "stk"),
            time_fn=lambda: float(ts_today + 60),
            timezone_name="Asia/Shanghai",
        )
        assert await ro_store.count_auto_collected_today() == 2

    # Writable init() migrates v2 -> v3, backfills auto rows, and is idempotent.
    async with Database(db_path) as db:
        store = StickerStore(
            db,
            StickerConfig(storage_dir=tmp_path / "stk"),
            time_fn=lambda: float(ts_today + 60),
            timezone_name="Asia/Shanghai",
        )
        await store.init()
        await store.init()

        assert await store.count_auto_collected_today() == 2
        log_rows = await db.fetchall(
            "SELECT sha256, source, group_id, created_at "
            "FROM sticker_auto_collect_log ORDER BY id ASC"
        )
        # 3 auto rows total (2 today + 1 yesterday); manual row excluded.
        assert len(log_rows) == 3
        assert {str(r["sha256"]) for r in log_rows} == {"a" * 64, "b" * 64, "d" * 64}
        group_row = next(r for r in log_rows if str(r["sha256"]) == "b" * 64)
        assert str(group_row["group_id"]) == "10001"


async def test_shared_daily_limit_zero_cost_precheck_and_midnight_reset(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    tz = ZoneInfo("Asia/Shanghai")
    clock = [datetime(2026, 6, 1, 23, 59, 50, tzinfo=tz).timestamp()]
    db_path = tmp_path / "bot.db"
    cache_dir = tmp_path / "media_cache"
    stk_dir = tmp_path / "stickers"

    cfg = StickerConfig(
        storage_dir=stk_dir,
        auto_collect_daily_limit=2,
        auto_collect_cooldown_seconds=0,
        auto_collect_popular_min_speakers=2,
        auto_collect_popular_min_count=3,
    )
    captioner = _CountingCaptioner()
    embedder = _CountingEmbeddingClient()
    jev = _CountingJevClient(should_collect=True)

    async with Database(db_path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        store = StickerStore(
            db,
            cfg,
            captioner=captioner,  # type: ignore[arg-type]
            embedding_client=embedder,  # type: ignore[arg-type]
            time_fn=lambda: clock[0],
            timezone_name="Asia/Shanghai",
        )
        await store.init()
        collector = StickerCollector(
            store,
            db=db,
            config_getter=lambda: cfg,
            jev_client_getter=lambda: jev,  # type: ignore[arg-type]
            media_cache_dir=cache_dir,
            message_store=msg_store,
            time_fn=lambda: clock[0],
        )

        # Prepare 4 distinct stickers in media cache
        shas: list[str] = []
        for idx in range(4):
            png = _make_png((64, 64), seed=100 + idx)
            sha, _ = save_media_cache_sync(cache_dir, png)
            shas.append(sha)
            await msg_store.append_message_with_seq(
                group_id="10001",
                user_id=f"u{idx}",
                sender_name=f"User{idx}",
                role="user",
                content="[动画表情]",
                created_at=int(clock[0]),
                media=[{"sha256": sha, "kind": "sticker", "category": "sticker"}],
            )

        # 1) Track 1 collects sticker #0 (1/2)
        tool = build_collect_sticker_tool(
            store, group_id="10001", user_id="u0", collector=collector
        )
        res1 = json.loads(await tool.handler(media_ref=shas[0][:10], reason="可爱"))
        assert res1["ok"] is True
        assert res1["source"] == "auto_tool"
        assert await store.count_auto_collected_today() == 1
        assert captioner.calls == 1
        assert embedder.calls == 1

        # 2) Track 2 collects sticker #1 (2/2) under AND rule (2 speakers & 3 sightings)
        o2a = await collector.observe_inbound_sticker(
            group_id="10001", speaker_id="u1", sha256=shas[1], kind="sticker"
        )
        assert o2a.status == "observed"
        o2b = await collector.observe_inbound_sticker(
            group_id="10001", speaker_id="u2", sha256=shas[1], kind="sticker"
        )
        assert o2b.status == "observed"
        o2c = await collector.observe_inbound_sticker(
            group_id="10001", speaker_id="u1", sha256=shas[1], kind="sticker"
        )
        assert o2c.ok is True
        assert o2c.sticker is not None and o2c.sticker.source == "auto_popular"
        assert await store.count_auto_collected_today() == 2
        assert jev.calls == 1
        assert captioner.calls == 2
        assert embedder.calls == 2

        # 3) Limit reached (2/2): Track 1 blocked with ZERO model calls & Chinese msg
        caplog.set_level(logging.INFO)
        tool_blocked = build_collect_sticker_tool(
            store, group_id="10001", user_id="u2", collector=collector
        )
        res3 = json.loads(
            await tool_blocked.handler(media_ref=shas[2][:10], reason="也喜欢")
        )
        assert res3["ok"] is False
        assert res3["status"] == "daily_limit_reached"
        assert res3["daily_used"] == 2
        assert res3["daily_limit"] == 2
        assert "2/2" in res3["error"]
        assert captioner.calls == 2
        assert embedder.calls == 2
        assert jev.calls == 1
        assert "daily_limit_reached" in caplog.text

        # 4) Limit reached (2/2): Track 2 blocked with ZERO Jev/VLM/Embedding calls
        # and MUST NOT blacklist or mark promoted.
        await collector.observe_inbound_sticker(
            group_id="10001", speaker_id="u1", sha256=shas[3], kind="sticker"
        )
        await collector.observe_inbound_sticker(
            group_id="10001", speaker_id="u2", sha256=shas[3], kind="sticker"
        )
        o4 = await collector.observe_inbound_sticker(
            group_id="10001", speaker_id="u1", sha256=shas[3], kind="sticker"
        )
        assert o4.ok is False
        assert o4.status == "daily_limit_reached"
        assert o4.daily_used == 2
        assert o4.daily_limit == 2
        assert jev.calls == 1
        assert captioner.calls == 2
        assert embedder.calls == 2
        assert await store.is_rejected_candidate(shas[3]) is False
        obs_row = await db.fetchone(
            "SELECT promoted_at FROM sticker_observations "
            "WHERE group_id = ? AND sha256 = ?",
            ("10001", shas[3]),
        )
        assert obs_row is not None and obs_row["promoted_at"] is None

        # 5) Still same day 23:59:59 -> still blocked
        clock[0] = datetime(2026, 6, 1, 23, 59, 59, tzinfo=tz).timestamp()
        assert await store.count_auto_collected_today() == 2
        o4_still = await collector.observe_inbound_sticker(
            group_id="10001", speaker_id="u3", sha256=shas[3], kind="sticker"
        )
        assert o4_still.status == "daily_limit_reached"
        assert jev.calls == 1

        # 6) Cross local midnight 00:00:00 -> quota resets & Track 2 can collect!
        clock[0] = datetime(2026, 6, 2, 0, 0, 0, tzinfo=tz).timestamp()
        assert await store.count_auto_collected_today() == 0
        o4_next_day = await collector.observe_inbound_sticker(
            group_id="10001", speaker_id="u4", sha256=shas[3], kind="sticker"
        )
        assert o4_next_day.ok is True
        assert o4_next_day.sticker is not None
        assert o4_next_day.sticker.source == "auto_popular"
        assert await store.count_auto_collected_today() == 1
        assert jev.calls == 2


async def test_concurrent_race_atomic_recheck_prevents_overcollect_and_orphan_files(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "race.db"
    stk_dir = tmp_path / "stickers"
    cfg = StickerConfig(
        storage_dir=stk_dir,
        auto_collect_daily_limit=1,
        auto_collect_cooldown_seconds=0,
    )
    # Barrier ensures both concurrent calls pass pre-check and enter VLM simultaneously.
    captioner = _CountingCaptioner(barrier_count=2)
    embedder = _CountingEmbeddingClient()

    async with Database(db_path) as db:
        store = StickerStore(
            db,
            cfg,
            captioner=captioner,  # type: ignore[arg-type]
            embedding_client=embedder,  # type: ignore[arg-type]
            time_fn=lambda: 1_780_000_000.0,
            timezone_name="Asia/Shanghai",
        )
        await store.init()
        collector = StickerCollector(
            store,
            db=db,
            config_getter=lambda: cfg,
            time_fn=lambda: 1_780_000_000.0,
        )

        png_a = _make_png((64, 64), seed=201)
        png_b = _make_png((64, 64), seed=202)
        res_a, res_b = await asyncio.gather(
            collector.collect_bytes(
                png_a, source="auto_tool", group_id="10001", kind="sticker"
            ),
            collector.collect_bytes(
                png_b, source="auto_popular", group_id="10001", kind="sticker"
            ),
        )

        statuses = sorted([res_a.status, res_b.status])
        assert statuses == ["added", "daily_limit_reached"]
        assert await store.count_auto_collected_today() == 1
        rows = await store.list_stickers(include_disabled=True)
        assert len(rows) == 1
        # No orphan image file left on disk for the rejected concurrent winner-loser.
        disk_files = [p for p in stk_dir.iterdir() if p.is_file()]
        assert len(disk_files) == 1
        assert str(disk_files[0]) == rows[0].file_path


async def test_manual_delete_does_not_refund_quota_and_manual_import_is_exempt(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    stk_dir = tmp_path / "stickers"
    cfg = StickerConfig(
        storage_dir=stk_dir,
        auto_collect_daily_limit=2,
        auto_collect_cooldown_seconds=0,
    )
    async with Database(db_path) as db:
        store = StickerStore(
            db,
            cfg,
            time_fn=lambda: 1_780_000_000.0,
            timezone_name="Asia/Shanghai",
        )
        await store.init()

        r1, s1 = await store.add_sticker_bytes(
            _make_png((64, 64), seed=301), source="auto_tool", use_vlm=False
        )
        r2, s2 = await store.add_sticker_bytes(
            _make_png((64, 64), seed=302), source="auto_popular", use_vlm=False
        )
        assert s1 == "added" and r1 is not None
        assert s2 == "added" and r2 is not None
        assert await store.count_auto_collected_today() == 2

        # Delete via both delete_sticker and delete_stickers_batch
        assert await store.delete_sticker(r1.id) is True
        assert await store.delete_stickers_batch([r2.id]) == [r2.id]
        assert await store.list_stickers(include_disabled=True) == []

        # Quota must NOT be refunded!
        assert await store.count_auto_collected_today() == 2
        r3, s3 = await store.add_sticker_bytes(
            _make_png((64, 64), seed=303), source="auto_tool", use_vlm=False
        )
        assert r3 is None and s3 == "daily_limit_reached"

        # Manual / meme_pack / qq_favorite imports stay exempt and use zero quota.
        for idx, src in enumerate(("manual", "meme_pack", "qq_favorite")):
            rm, sm = await store.add_sticker_bytes(
                _make_png((64, 64), seed=310 + idx), source=src, use_vlm=False
            )
            assert sm == "added" and rm is not None
        assert await store.count_auto_collected_today() == 2


async def test_daily_limit_zero_disables_cap(tmp_path: Path) -> None:
    db_path = tmp_path / "unlimited.db"
    cfg = StickerConfig(
        storage_dir=tmp_path / "stickers",
        auto_collect_daily_limit=0,
        auto_collect_cooldown_seconds=0,
    )
    async with Database(db_path) as db:
        store = StickerStore(
            db,
            cfg,
            time_fn=lambda: 1_780_000_000.0,
            timezone_name="Asia/Shanghai",
        )
        await store.init()
        collector = StickerCollector(
            store,
            db=db,
            config_getter=lambda: cfg,
            time_fn=lambda: 1_780_000_000.0,
        )
        for idx in range(12):
            out = await collector.collect_bytes(
                _make_png((64, 64), seed=400 + idx),
                source="auto_tool" if idx % 2 == 0 else "auto_popular",
                group_id="10001",
                kind="sticker",
            )
            assert out.ok is True
        assert await store.count_auto_collected_today() == 12


async def test_webui_stickers_api_daily_quota(tmp_path: Path) -> None:
    db_path = tmp_path / "webui.db"
    cfg_path = tmp_path / "config.json"
    stk_dir = tmp_path / "stickers"
    cfg = AppConfig()
    cfg.db.path = str(db_path)
    cfg.stickers.storage_dir = stk_dir
    cfg.stickers.auto_collect_daily_limit = 5
    cfg.webui.auth_token = "tok124"
    cfg_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    async with Database(db_path) as db:
        store = StickerStore(
            db,
            cfg.stickers,
            time_fn=lambda: 1_780_000_000.0,
            timezone_name=cfg.session.timezone,
        )
        await store.init()
        r1, _ = await store.add_sticker_bytes(
            _make_png((64, 64), seed=501), source="auto_tool", use_vlm=False
        )
        r2, _ = await store.add_sticker_bytes(
            _make_png((64, 64), seed=502), source="auto_popular", use_vlm=False
        )
        assert r1 is not None and r2 is not None

        app = create_webui_app(
            cfg.webui,
            config_path=cfg_path,
            sticker_store=store,
        )
        client = app.test_client()
        headers = {
            "Authorization": "Bearer tok124",
            "Host": "127.0.0.1:6200",
        }

        resp = await client.get("/api/stickers", headers=headers)
        assert resp.status_code == 200
        data = await resp.get_json()
        assert data["auto_collect_daily_used"] == 2
        assert data["auto_collect_daily_limit"] == 5

        # Delete one sticker via API and verify used quota stays 2
        del_resp = await client.delete(f"/api/stickers/{r1.id}", headers=headers)
        assert del_resp.status_code == 200

        resp_after = await client.get("/api/stickers", headers=headers)
        assert resp_after.status_code == 200
        data_after = await resp_after.get_json()
        assert len(data_after["stickers"]) == 1
        assert data_after["auto_collect_daily_used"] == 2
        assert data_after["auto_collect_daily_limit"] == 5


def test_frontend_pure_dom_daily_quota_contract() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    html_text = (repo_root / "spectra/static/webui.html").read_text(encoding="utf-8")
    assert 'id="sticker-daily-quota-badge"' in html_text

    js_path = repo_root / "spectra/static/webui.js"
    js_text = js_path.read_text(encoding="utf-8")
    assert "innerHTML" not in js_text

    script = f"""
import {{ formatStickerDailyQuotaLabel }} from {json.dumps(js_path.as_uri())};
const chk = (cond, msg) => {{
  if (!cond) {{ console.error("FAIL:", msg); process.exit(1); }}
}};
chk(formatStickerDailyQuotaLabel(3, 10) === "今日自动收图 3/10", "normal quota");
chk(formatStickerDailyQuotaLabel(10, 10) === "今日自动收图 10/10", "reached quota");
chk(formatStickerDailyQuotaLabel(4, 0) === "今日自动收图 4（不限）", "unlimited quota");
console.log("OK");
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert proc.stdout.strip() == "OK"
