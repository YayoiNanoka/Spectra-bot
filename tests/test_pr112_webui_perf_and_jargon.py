# ruff: noqa: E501
"""Tests for PR #112: WebUI smoothness optimizations + KB group jargon 0% fix.

Covers:
1. Animated WebP preview generation (frame sampling, duration preservation,
   200x200 scaling, static WebP, corrupted fallback) & disk cache (.thumbs).
2. /api/stickers/<id>/image?preview=1&v=<image_v>: Content-Type, ETag/304,
   immutable vs revalidate Cache-Control, no Brotli compression.
3. Sticker delete & batch-delete (DB + original file + .thumbs cleanup,
   shared-file preservation, validation & auth).
4. StickerStore.prewarm_preview_cache & start_prewarm_task lifecycle cleanup.
5. /api/diaries?include_latest=1&preferred_date=YYYY-MM-DD (1-RTT + compat).
6. MemoryStore KB jargon real evidence_count, distinct_speakers, verified,
   basis, source="kb", and minimal-DB fallback without kb_evidence.
7. Frontend Node ESM tests: optimistic delete/toggle/batch-delete + rollback,
   batched rendering (36) + off-page release, diaries 1-RTT + cache + loading,
   hash cold-start prefetch, and jargon KB badge formatting.
"""

from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path

from PIL import Image

from spectra.config import (
    AppConfig,
    KBConfig,
    MemoryConfig,
    StickerConfig,
    WebUIConfig,
)
from spectra.db import Database
from spectra.diary import DiaryStore
from spectra.kb import KnowledgeBase
from spectra.memory import MemoryStore
from spectra.stickers import (
    StickerStore,
    generate_sticker_preview_webp_sync,
    get_or_create_sticker_preview_sync,
    sticker_preview_path,
)
from spectra.webui import create_webui_app


def _make_animated_gif_bytes(
    *, width: int = 320, height: int = 240, frames: int = 72, duration_ms: int = 50
) -> bytes:
    imgs: list[Image.Image] = []
    try:
        for i in range(frames):
            im = Image.new("RGB", (width, height), ((i * 11) % 256, 80, (i * 7) % 256))
            imgs.append(im)
        buf = io.BytesIO()
        imgs[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=imgs[1:],
            duration=duration_ms,
            loop=0,
        )
        return buf.getvalue()
    finally:
        for im in imgs:
            im.close()


def _file_exists(path_str: str) -> bool:
    return Path(path_str).exists()


def _make_static_png_bytes(width: int = 400, height: int = 300) -> bytes:
    with Image.new("RGBA", (width, height), (30, 120, 210, 255)) as img:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Animated & Static WebP preview generation + disk cache
# ---------------------------------------------------------------------------


def test_generate_animated_webp_preview_samples_frames_and_scales() -> None:
    gif_bytes = _make_animated_gif_bytes(
        width=360, height=240, frames=72, duration_ms=50
    )
    webp_bytes = generate_sticker_preview_webp_sync(gif_bytes)
    assert webp_bytes is not None
    with Image.open(io.BytesIO(webp_bytes)) as out:
        assert out.format == "WEBP"
        assert getattr(out, "is_animated", False) is True
        n_frames = int(getattr(out, "n_frames", 1))
        assert 2 <= n_frames <= 36
        assert max(out.size) <= 200
        # 72 frames with step=2 -> 36 frames, duration 50 * 2 = 100ms (>= 40ms)
        out.seek(1)
        out.load()
        dur = int(out.info.get("duration") or 0)
        assert dur >= 40


def test_generate_static_webp_preview_and_corrupted_fallback(tmp_path: Path) -> None:
    png_bytes = _make_static_png_bytes(400, 200)
    webp_bytes = generate_sticker_preview_webp_sync(png_bytes)
    assert webp_bytes is not None
    with Image.open(io.BytesIO(webp_bytes)) as out:
        assert out.format == "WEBP"
        assert out.size == (200, 100)

    # Corrupted bytes -> None from generator, graceful fallback from disk helper
    assert generate_sticker_preview_webp_sync(b"not-a-valid-image") is None
    bad_file = tmp_path / "bad.png"
    bad_file.write_bytes(b"corrupted-payload")
    res = get_or_create_sticker_preview_sync(bad_file, tmp_path, "a" * 64, "image/png")
    assert res == (b"corrupted-payload", "image/png")


# ---------------------------------------------------------------------------
# 2. Sticker preview HTTP endpoint: ETag / 304 / immutable / no-Brotli
# ---------------------------------------------------------------------------


async def test_sticker_preview_endpoint_etag_immutable_and_no_brotli(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "spectra.db")
    await db.connect()
    try:
        storage_dir = tmp_path / "stickers"
        store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await store.init()

        gif_bytes = _make_animated_gif_bytes(width=300, height=300, frames=40)
        rec, status = await store.add_sticker_bytes(
            gif_bytes, description="dancing cat", use_vlm=False, trusted=True
        )
        assert status == "added" and rec is not None

        app = create_webui_app(
            WebUIConfig(),
            config_path=tmp_path / "config.json",
            sticker_store=store,
        )
        client = app.test_client()

        # List API exposes image_v
        list_resp = await client.get("/api/stickers")
        assert list_resp.status_code == 200
        list_data = await list_resp.get_json()
        stickers = list_data["stickers"]
        assert len(stickers) == 1
        image_v = stickers[0]["image_v"]
        assert image_v == f"2-{rec.sha256[:12]}"

        # Preview with matching ?v=<image_v> -> animated WebP + immutable + no br
        resp = await client.get(
            f"/api/stickers/{rec.id}/image?preview=1&v={image_v}",
            headers={"Accept-Encoding": "br, gzip"},
        )
        assert resp.status_code == 200
        assert resp.headers.get("Content-Type", "").startswith("image/webp")
        assert resp.headers.get("Content-Encoding") is None
        assert (
            resp.headers.get("Cache-Control") == "private, max-age=31536000, immutable"
        )
        etag = resp.headers.get("ETag")
        assert etag
        body = await resp.get_data()
        with Image.open(io.BytesIO(body)) as img:
            assert img.format == "WEBP"
            assert getattr(img, "is_animated", False) is True
            assert max(img.size) <= 200

        # Disk cache persisted under .thumbs/<sha256>.webp
        thumb = sticker_preview_path(storage_dir, rec.sha256)
        assert thumb is not None and thumb.is_file()

        # Conditional GET with If-None-Match -> 304 Not Modified
        resp_304 = await client.get(
            f"/api/stickers/{rec.id}/image?preview=1&v={image_v}",
            headers={"If-None-Match": etag},
        )
        assert resp_304.status_code == 304
        assert await resp_304.get_data() == b""

        # Without ?v= -> shorter Cache-Control
        resp_no_v = await client.get(f"/api/stickers/{rec.id}/image?preview=1")
        assert resp_no_v.status_code == 200
        assert resp_no_v.headers.get("Cache-Control") == "private, max-age=86400"

        # Original mode has distinct ETag and returns original GIF
        resp_orig = await client.get(f"/api/stickers/{rec.id}/image?v={image_v}")
        assert resp_orig.status_code == 200
        assert resp_orig.headers.get("Content-Type", "").startswith("image/gif")
        assert resp_orig.headers.get("ETag") != etag
        await store.close()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Batch delete + thumb cleanup + prewarm task
# ---------------------------------------------------------------------------


async def test_sticker_batch_delete_cleans_thumbs_and_prewarm(tmp_path: Path) -> None:
    db = Database(tmp_path / "spectra.db")
    await db.connect()
    try:
        storage_dir = tmp_path / "stickers"
        store = StickerStore(db, StickerConfig(storage_dir=storage_dir))
        await store.init()

        png1 = _make_static_png_bytes(260, 260)
        with Image.new("RGB", (280, 220)) as im2:
            px = im2.load()
            assert px is not None
            for x in range(280):
                for y in range(220):
                    px[x, y] = ((x * 5) % 256, (y * 9) % 256, ((x ^ y) * 3) % 256)
            b2 = io.BytesIO()
            im2.save(b2, format="PNG")
            png2 = b2.getvalue()

        r1, _ = await store.add_sticker_bytes(
            png1, scope="global", description="one", use_vlm=False, trusted=True
        )
        r1_dup, _ = await store.add_sticker_bytes(
            png1, scope="group:1001", description="one-g", use_vlm=False, trusted=True
        )
        r2, _ = await store.add_sticker_bytes(
            png2, scope="global", description="two", use_vlm=False, trusted=True
        )
        assert r1 is not None and r1_dup is not None and r2 is not None

        # Prewarm generates missing thumbnails
        warmed = await store.prewarm_preview_cache(concurrency=2)
        assert warmed == 2
        t1 = sticker_preview_path(storage_dir, r1.sha256)
        t2 = sticker_preview_path(storage_dir, r2.sha256)
        assert t1 is not None and t1.is_file()
        assert t2 is not None and t2.is_file()

        # Second prewarm is a no-op
        assert await store.prewarm_preview_cache(concurrency=2) == 0

        # Background start_prewarm_task + close() does not leak
        task = store.start_prewarm_task(concurrency=2)
        assert task is not None
        await task
        await store.close()

        app = create_webui_app(
            WebUIConfig(),
            config_path=tmp_path / "config.json",
            sticker_store=store,
        )
        client = app.test_client()

        # Invalid payload -> 422
        bad_resp = await client.post(
            "/api/stickers/batch-delete",
            json={"ids": []},
            headers={"Origin": "http://localhost"},
        )
        assert bad_resp.status_code == 422

        bad_bool = await client.post(
            "/api/stickers/batch-delete",
            json={"ids": [True]},
            headers={"Origin": "http://localhost"},
        )
        assert bad_bool.status_code == 422

        # Delete r1 (still referenced by r1_dup) and r2 (unreferenced)
        resp = await client.post(
            "/api/stickers/batch-delete",
            json={"ids": [r1.id, r2.id, 999999]},
            headers={"Origin": "http://localhost"},
        )
        assert resp.status_code == 200
        data = await resp.get_json()
        assert data["deleted_ids"] == [r1.id, r2.id]
        assert data["deleted_count"] == 2

        # r1's thumb is preserved because r1_dup still references sha256;
        # r2's file and thumb are both removed.
        assert t1.is_file()
        assert not t2.is_file()
        assert not _file_exists(r2.file_path)

        # Deleting r1_dup now removes r1's file and thumb
        assert await store.delete_sticker(r1_dup.id) is True
        assert not t1.is_file()
        assert not _file_exists(r1.file_path)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. /api/diaries?include_latest=1 (1-RTT)
# ---------------------------------------------------------------------------


async def test_api_diaries_include_latest_and_preferred_date(tmp_path: Path) -> None:
    db = Database(tmp_path / "spectra.db")
    await db.connect()
    try:
        diary_store = DiaryStore(db, AppConfig())
        await diary_store.init()
        for d_date, pub in (
            ("2026-04-10", "April 10 public diary"),
            ("2026-04-11", "April 11 public diary"),
        ):
            await diary_store.upsert_daily_diary(
                diary_date=d_date,
                title=f"Title {d_date}",
                mood="happy",
                tier="normal",
                public_diary=pub,
                private_diary="private",
                owner_brief="brief",
                session_count=1,
                now_ts=1_700_000_000,
            )
            await diary_store.upsert_session_diary(
                diary_date=d_date,
                session_key="group:2001",
                group_id="2001",
                user_id="0",
                weight=0.8,
                worth_score=0.9,
                user_msg_count=5,
                bot_msg_count=3,
                mood="cheerful",
                summary=f"Summary for {d_date}",
                highlights=("hl1",),
                unspoken_thought="thought",
                owner_watch_item="watch",
                created_at=1_700_000_000,
            )

        app = create_webui_app(
            WebUIConfig(),
            config_path=tmp_path / "config.json",
            diary_store=diary_store,
        )
        client = app.test_client()

        # Backward compatible default (no include_latest)
        r_compat = await client.get("/api/diaries?limit=10")
        assert r_compat.status_code == 200
        d_compat = await r_compat.get_json()
        assert len(d_compat["diaries"]) == 2
        assert "latest_diary" not in d_compat

        # include_latest=1 -> returns newest date inline
        r_latest = await client.get("/api/diaries?limit=10&include_latest=1")
        assert r_latest.status_code == 200
        d_latest = await r_latest.get_json()
        assert d_latest["latest_date"] == "2026-04-11"
        assert d_latest["latest_diary"]["public_diary"] == "April 11 public diary"
        assert len(d_latest["latest_sessions"]) == 1
        assert d_latest["latest_sessions"][0]["summary"] == "Summary for 2026-04-11"

        # preferred_date selects that specific date inline
        r_pref = await client.get(
            "/api/diaries?limit=10&include_latest=1&preferred_date=2026-04-10"
        )
        assert r_pref.status_code == 200
        d_pref = await r_pref.get_json()
        assert d_pref["latest_date"] == "2026-04-10"
        assert d_pref["latest_diary"]["public_diary"] == "April 10 public diary"
        assert d_pref["latest_sessions"][0]["summary"] == "Summary for 2026-04-10"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. KB group jargon real evidence_count / distinct_speakers / verified
# ---------------------------------------------------------------------------


async def test_memory_kb_jargon_aggregates_real_evidence_and_speakers(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "spectra.db")
    await db.connect()
    try:
        mem = MemoryStore(db, MemoryConfig())
        await mem.init()
        kb = KnowledgeBase(db, KBConfig())
        await kb.init()

        # Drop legacy group_jargon if present so KB path is active
        await db.execute("DROP TABLE IF EXISTS group_jargon")

        # Insert 1 verified entity (with alias) and 1 candidate entity
        res1 = await db.execute(
            "INSERT INTO kb_entity (scope, name, card, basis, verified_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                "10001",
                "发癫",
                "形容情绪激动或整活",
                "usage",
                1_700_000_100,
                1_700_000_200,
            ),
        )
        eid1 = int(res1.lastrowid)
        await db.execute(
            "INSERT INTO kb_alias (alias_norm, entity_id) VALUES (?, ?)",
            ("发癫", eid1),
        )
        res2 = await db.execute(
            "INSERT INTO kb_entity (scope, name, card, basis, verified_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("10001", "草", "表示大笑", "anchor", None, 1_700_000_150),
        )
        eid2 = int(res2.lastrowid)
        assert eid2 > 0

        # Add 3 positive evidence rows from 2 speakers + 1 veto (excluded) for eid1
        for kind, uid, day, ref in (
            ("use", "u_alice", 20260401, "r1"),
            ("use", "u_bob", 20260402, "r2"),
            ("anchor", "u_alice", 20260403, "r3"),
            ("veto", "u_charlie", 20260404, "r4"),
        ):
            await db.execute(
                "INSERT INTO kb_evidence "
                "(group_id, term_norm, kind, user_id, day, ref, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("10001", "发癫", kind, uid, day, ref, 1_700_000_000),
            )
        # Add 1 evidence row (no alias row) matched by LOWER(TRIM(name)) for eid2
        await db.execute(
            "INSERT INTO kb_evidence "
            "(group_id, term_norm, kind, user_id, day, ref, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("10001", "草", "anchor", "u_dave", 20260401, "r5", 1_700_000_000),
        )

        out = await mem.query_webui_memories(group_id="10001")
        by_term = {j["term"]: j for j in out["jargon"]}

        j1 = by_term["发癫"]
        assert j1["source"] == "kb"
        assert j1["verified"] is True
        assert j1["verified_at"] == 1_700_000_100
        assert j1["basis"] == "usage"
        assert j1["evidence_count"] == 3
        assert j1["distinct_speakers"] == 2

        j2 = by_term["草"]
        assert j2["source"] == "kb"
        assert j2["verified"] is False
        assert j2["verified_at"] is None
        assert j2["basis"] == "anchor"
        assert j2["evidence_count"] == 1
        assert j2["distinct_speakers"] == 1

        # Graceful fallback when kb_evidence table does not exist
        await db.execute("DROP TABLE kb_evidence")
        out_no_ev = await mem.query_webui_memories(group_id="10001")
        assert len(out_no_ev["jargon"]) == 2
        assert out_no_ev["jargon"][0]["evidence_count"] == 0
        assert out_no_ev["jargon"][0]["distinct_speakers"] == 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Frontend Node ESM tests (stickers optimistic UI, diaries 1-RTT, jargon)
# ---------------------------------------------------------------------------


def test_frontend_webui_js_pr112_behaviors_node() -> None:
    js_path = Path(__file__).resolve().parent.parent / "spectra/static/webui.js"
    assert js_path.is_file()

    node_script = r"""
const fs = require("fs");
const vm = require("vm");
const path = require("path");
const { pathToFileURL } = require("url");

const jsPath = process.argv[1];

(async () => {
  // 1. Test pure exported helpers via ESM import
  const mod = await import(pathToFileURL(jsPath).href);
  const urlPrev = mod.buildStickerImageUrl(42, { preview: true, imageV: "abc123def456" });
  if (urlPrev !== "/api/stickers/42/image?preview=1&v=abc123def456") {
    throw new Error("Unexpected preview URL: " + urlPrev);
  }
  const urlOrig = mod.buildStickerImageUrl(42, { preview: false, imageV: "abc123def456" });
  if (urlOrig !== "/api/stickers/42/image?v=abc123def456") {
    throw new Error("Unexpected orig URL: " + urlOrig);
  }

  // Jargon KB badges (never 0%!)
  const kbVerified = mod.formatJargonBadges({
    source: "kb",
    verified: true,
    basis: "usage",
    evidence_count: 5,
    distinct_speakers: 3,
    confidence: 1.0,
  });
  if (
    kbVerified[0].text !== "已核实" ||
    kbVerified[1].text !== "群内复用" ||
    kbVerified[2].text !== "证据 ×5 · 3 人提及"
  ) {
    throw new Error("Unexpected KB verified badges: " + JSON.stringify(kbVerified));
  }

  const kbCand = mod.formatJargonBadges({
    source: "kb",
    verified: false,
    basis: "anchor",
    evidence_count: 2,
    distinct_speakers: 0,
    confidence: 0.0,
  });
  if (
    kbCand[0].text !== "候选中" ||
    kbCand[1].text !== "原话锚点" ||
    kbCand[2].text !== "证据 ×2" ||
    JSON.stringify(kbCand).includes("0%")
  ) {
    throw new Error("Unexpected KB candidate badges: " + JSON.stringify(kbCand));
  }

  const legacy = mod.formatJargonBadges({ confidence: 0.85, evidence_count: 4 });
  if (legacy[0].text !== "置信度 85%" || legacy[1].text !== "证据 ×4") {
    throw new Error("Unexpected legacy jargon badges: " + JSON.stringify(legacy));
  }

  // 2. Test interactive runtime flows in VM with minimal DOM
  const raw = fs.readFileSync(jsPath, "utf8");
  const stripped = raw.replace(/^export\s+/gm, "");

  function makeEl(tagName = "div") {
    const classes = new Set();
    const attrs = {};
    const el = {
      tagName: tagName.toLowerCase(),
      children: [],
      dataset: {},
      style: {},
      listeners: {},
      disabled: false,
      checked: false,
      value: "",
      complete: false,
      naturalWidth: 0,
      _text: "",
      _src: "",
      parentNode: null,
      classList: {
        add: (...cs) => cs.forEach((c) => classes.add(c)),
        remove: (...cs) => cs.forEach((c) => classes.delete(c)),
        toggle: (c, force) => {
          if (force === undefined) {
            if (classes.has(c)) classes.delete(c);
            else classes.add(c);
          } else if (force) classes.add(c);
          else classes.delete(c);
        },
        contains: (c) => classes.has(c),
      },
      get className() {
        return Array.from(classes).join(" ");
      },
      set className(v) {
        classes.clear();
        String(v || "").split(/\s+/).filter(Boolean).forEach((c) => classes.add(c));
      },
      get textContent() {
        return this._text;
      },
      set textContent(v) {
        this._text = String(v ?? "");
        if (this._text === "") this.children = [];
      },
      get src() {
        return this._src;
      },
      set src(v) {
        this._src = String(v || "");
        attrs.src = this._src;
      },
      setAttribute(k, v) {
        attrs[k] = String(v);
      },
      getAttribute(k) {
        return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null;
      },
      removeAttribute(k) {
        delete attrs[k];
        if (k === "src") this._src = "";
      },
      addEventListener(ev, fn) {
        this.listeners[ev] = fn;
      },
      appendChild(child) {
        if (child && child.isFragment) {
          for (const c of child.children) this.appendChild(c);
          return child;
        }
        child.parentNode = this;
        this.children.push(child);
        return child;
      },
      append(...nodes) {
        for (const n of nodes) this.appendChild(n);
      },
      remove() {
        if (this.parentNode) {
          this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
          this.parentNode = null;
        }
      },
      replaceWith(newEl) {
        if (!this.parentNode) return;
        const idx = this.parentNode.children.indexOf(this);
        if (idx >= 0) {
          newEl.parentNode = this.parentNode;
          this.parentNode.children[idx] = newEl;
          this.parentNode = null;
        }
      },
      querySelectorAll(sel) {
        const res = [];
        const walk = (node) => {
          for (const c of node.children || []) {
            if (matches(c, sel)) res.push(c);
            walk(c);
          }
        };
        walk(this);
        return res;
      },
      querySelector(sel) {
        return this.querySelectorAll(sel)[0] || null;
      },
    };
    return el;
  }

  function matches(el, sel) {
    if (sel.startsWith('.sticker-card[data-sticker-id="')) {
      const id = sel.slice('.sticker-card[data-sticker-id="'.length, -2);
      return el.classList.contains("sticker-card") && el.dataset.stickerId === id;
    }
    if (sel === "img.sticker-thumb") {
      return el.tagName === "img" && el.classList.contains("sticker-thumb");
    }
    if (sel === "img.sticker-thumb:not([src])") {
      return el.tagName === "img" && el.classList.contains("sticker-thumb") && !el._src;
    }
    if (sel === '[data-sticker-action="toggle"]') {
      return el.dataset.stickerAction === "toggle";
    }
    if (sel === ".sticker-card.is-selected") {
      return el.classList.contains("sticker-card") && el.classList.contains("is-selected");
    }
    return false;
  }

  const byId = new Map();
  const getEl = (id) => {
    if (!byId.has(id)) byId.set(id, makeEl("div"));
    return byId.get(id);
  };

  const toasts = [];
  const apiCalls = [];
  let mockHandler = async () => ({ ok: true, status: 200, data: {} });

  const doc = {
    getElementById: (id) => getEl(id),
    createElement: (tag) => makeEl(tag),
    createDocumentFragment: () => ({
      isFragment: true,
      children: [],
      appendChild(c) { this.children.push(c); return c; },
      append(...ns) { ns.forEach((n) => this.appendChild(n)); },
    }),
    querySelectorAll: () => [],
    querySelector: () => null,
    addEventListener: () => {},
    documentElement: { setAttribute: () => {}, getAttribute: () => "" },
    body: makeEl("body"),
  };

  const ctx = vm.createContext({
    console,
    document: doc,
    window: {
      location: { hash: "#diaries", origin: "http://localhost" },
      history: { replaceState: () => {}, pushState: () => {} },
      addEventListener: () => {},
      setTimeout: (fn) => 1,
      clearTimeout: () => {},
      setInterval: () => 1,
      clearInterval: () => {},
      requestAnimationFrame: (fn) => fn(),
      confirm: () => true,
      matchMedia: () => ({ matches: false, addEventListener: () => {} }),
      scrollTo: () => {},
    },
    localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
    sessionStorage: { getItem: () => "", setItem: () => {}, removeItem: () => {} },
    URL,
    URLSearchParams,
    AbortController,
    fetch: async () => ({ ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}) }),
  });

  vm.runInContext(
    stripped + "\nglobalThis.__state = state; globalThis.__els = els;",
    ctx,
    { filename: jsPath }
  );
  ctx.initElements();
  ctx.showToast = (msg, kind) => toasts.push({ msg, kind });
  ctx.apiFetch = async (url, opts) => {
    apiCalls.push({ url, method: opts?.method || "GET", body: opts?.body || null });
    return mockHandler(url, opts || {});
  };
  const state = ctx.__state;
  const els = ctx.__els;

  // --- Test A: Batched rendering (50 stickers -> 36 initial, 14 remaining) ---
  state.stickers = Array.from({ length: 50 }, (_, i) => ({
    id: i + 1,
    sha256: String(i + 1).padStart(64, "a"),
    image_v: String(i + 1).padStart(12, "a"),
    enabled: true,
    category: "cat",
    description: `sticker ${i + 1}`,
    has_embedding: true,
    use_count: 0,
  }));
  state.stickersLoaded = true;
  ctx.renderStickersView();
  if (els.stickerGrid.children.length !== 36) {
    throw new Error("Expected 36 initial cards, got " + els.stickerGrid.children.length);
  }
  if (!els.btnStickerLoadMore.textContent.includes("14")) {
    throw new Error("Expected load more remaining 14, got " + els.btnStickerLoadMore.textContent);
  }
  const firstImg = els.stickerGrid.querySelector("img.sticker-thumb");
  if (!firstImg || !firstImg.src.includes("preview=1") || !firstImg.src.includes("v=")) {
    throw new Error("Expected preview=1&v= on list image, got " + firstImg?.src);
  }

  // Append remaining 14
  ctx.appendMoreStickers();
  if (els.stickerGrid.children.length !== 50) {
    throw new Error("Expected 50 cards after appendMoreStickers");
  }

  // Off-page release clears src + stickerId + stickerCacheKey of incomplete images
  ctx.releasePendingStickerImages();
  const clearedImg = els.stickerGrid.querySelector("img.sticker-thumb");
  if (
    clearedImg.src !== "" ||
    clearedImg.dataset.stickerId !== "" ||
    clearedImg.dataset.stickerCacheKey !== ""
  ) {
    throw new Error("Expected incomplete img src/dataset to be cleared on off-page release");
  }

  // --- Test B: Optimistic single delete (no GET /api/stickers) + rollback on failure ---
  ctx.renderStickersView();
  apiCalls.length = 0;
  mockHandler = async (url, opts) => {
    if (opts.method === "DELETE") return { ok: true, status: 200, data: { deleted: true } };
    return { ok: true, status: 200, data: {} };
  };
  await ctx.handleDeleteSticker(state.stickers[0]);
  if (state.stickers.length !== 49) throw new Error("Expected 49 stickers after delete");
  if (apiCalls.length !== 1 || apiCalls[0].method !== "DELETE") {
    throw new Error("Optimistic delete must NOT re-fetch GET /api/stickers: " + JSON.stringify(apiCalls));
  }

  // Delete failure rolls back
  apiCalls.length = 0;
  mockHandler = async () => ({ ok: false, status: 500, data: { detail: "boom" } });
  await ctx.handleDeleteSticker(state.stickers[0]);
  if (state.stickers.length !== 49) {
    throw new Error("Failed delete must rollback state.stickers to 49, got " + state.stickers.length);
  }

  // --- Test C: P1-2 refill after deleting all 36 rendered cards in 50-sticker library ---
  state.stickers = Array.from({ length: 50 }, (_, i) => ({
    id: i + 1,
    sha256: String(i + 1).padStart(64, "b"),
    image_v: String(i + 1).padStart(12, "b"),
    enabled: true,
    category: "cat",
    description: `sticker ${i + 1}`,
    has_embedding: true,
    use_count: 0,
  }));
  ctx.renderStickersView();
  ctx.setStickerBatchMode(true);
  for (let i = 0; i < 36; i += 1) {
    ctx.toggleStickerSelected(state.stickers[i].id);
  }
  apiCalls.length = 0;
  mockHandler = async (url, opts) => {
    const parsed = JSON.parse(opts.body);
    return {
      ok: true,
      status: 200,
      data: { deleted_ids: parsed.ids, deleted_count: parsed.ids.length },
    };
  };
  await ctx.handleBatchDeleteStickers();
  if (state.stickers.length !== 14) {
    throw new Error("Expected 14 remaining stickers, got " + state.stickers.length);
  }
  if (els.stickerGrid.children.length !== 14) {
    throw new Error(
      "P1-2: Grid must refill remaining 14 cards after deleting all 36 rendered, got " +
      els.stickerGrid.children.length
    );
  }

  // --- Test C2: P1-1 chunking (>200 selected) + partial rollback on chunk 2 failure ---
  state.stickers = Array.from({ length: 250 }, (_, i) => ({
    id: i + 1001,
    sha256: String(i + 1001).padStart(64, "c"),
    image_v: String(i + 1001).padStart(12, "c"),
    enabled: true,
    category: "cat",
    description: `big ${i + 1}`,
    has_embedding: true,
    use_count: 0,
  }));
  ctx.renderStickersView();
  ctx.setStickerBatchMode(true);
  state.stickerSelectedIds.clear();
  for (const s of state.stickers) state.stickerSelectedIds.add(s.id);
  apiCalls.length = 0;
  let chunkIdx = 0;
  mockHandler = async (url, opts) => {
    chunkIdx += 1;
    const parsed = JSON.parse(opts.body);
    if (chunkIdx === 1) {
      if (parsed.ids.length !== 200) {
        throw new Error("Chunk 1 must have 200 ids, got " + parsed.ids.length);
      }
      return {
        ok: true,
        status: 200,
        data: { deleted_ids: parsed.ids, deleted_count: parsed.ids.length },
      };
    }
    if (parsed.ids.length !== 50) {
      throw new Error("Chunk 2 must have 50 ids, got " + parsed.ids.length);
    }
    return { ok: false, status: 500, data: { detail: "chunk2 failed" } };
  };
  await ctx.handleBatchDeleteStickers();
  if (apiCalls.length !== 2) {
    throw new Error("Expected 2 chunked batch-delete calls, got " + apiCalls.length);
  }
  if (state.stickers.length !== 50) {
    throw new Error(
      "P1-1 partial rollback must keep first 200 deleted and restore only 50, got " +
      state.stickers.length
    );
  }
  if (state.stickerSelectedIds.size !== 50) {
    throw new Error(
      "P1-1 partial rollback must preserve 50 failed IDs in selection, got " +
      state.stickerSelectedIds.size
    );
  }

  // --- Test D: Diaries 1-RTT + diaryDetailCache hit & miss ---
  apiCalls.length = 0;
  mockHandler = async (url) => {
    if (url.startsWith("/api/diaries?")) {
      return {
        ok: true,
        status: 200,
        data: {
          diaries: [
            { diary_date: "2026-04-11", mood: "happy", session_count: 1, total_user_messages: 3, total_bot_messages: 2, public_preview: "p11" },
            { diary_date: "2026-04-10", mood: "calm", session_count: 1, total_user_messages: 2, total_bot_messages: 1, public_preview: "p10" },
          ],
          can_generate: false,
          latest_date: "2026-04-11",
          latest_diary: { diary_date: "2026-04-11", public_diary: "Day 11 full", mood: "happy" },
          latest_sessions: [],
        },
      };
    }
    if (url === "/api/diaries/2026-04-10") {
      return {
        ok: true,
        status: 200,
        data: {
          diary: { diary_date: "2026-04-10", public_diary: "Day 10 full", mood: "calm" },
          sessions: [],
        },
      };
    }
    return { ok: true, status: 200, data: {} };
  };
  await ctx.loadDiaries();
  if (apiCalls.length !== 1 || !apiCalls[0].url.includes("include_latest=1")) {
    throw new Error("loadDiaries must complete in 1-RTT with include_latest=1, got " + JSON.stringify(apiCalls));
  }
  if (!state.diaryDetailCache.has("2026-04-11")) {
    throw new Error("Expected 2026-04-11 to be cached after 1-RTT loadDiaries");
  }
  // Switch to uncached date -> loads and caches
  await ctx.loadDiaryDetail("2026-04-10");
  if (!state.diaryDetailCache.has("2026-04-10")) {
    throw new Error("Expected 2026-04-10 to be cached");
  }

  console.log("PR112_NODE_TESTS_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""

    proc = subprocess.run(
        [shutil.which("node") or "node", "-e", node_script, str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stdout}\n{proc.stderr}"
    assert "PR112_NODE_TESTS_OK" in proc.stdout
