"""Tests for PR #101: WebUI first-load performance optimizations.

Covers:
1. ASGI compression middleware (brotli-asgi: br / gzip / identity / small / image / 304)
2. Static asset SHA-256 fingerprinting, immutable vs revalidate cache, RFC 9110 ETag/304
3. Authenticated private ETag caching on /api/config/schema and /api/config/defaults
4. /api/meta config_corrupted flag (valid, missing, corrupted, unauthenticated)
5. Frontend webui.js parallel bootstrap, lazy schema/config loading & in-flight dedup
"""

from __future__ import annotations

import gzip
import io
import json
import re
import shutil
import subprocess
from pathlib import Path

import brotli
import pytest
from PIL import Image

from spectra.config import AppConfig, StickerConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.stickers import StickerStore
from spectra.webui import (
    _INDEX_HTML_CSP,
    _if_none_match_matches,
    create_webui_app,
)


def _make_png_bytes(width: int = 128, height: int = 128) -> bytes:
    """Create a valid PNG image larger than the 512B compression threshold."""
    img = Image.new("RGB", (width, height))
    pixels = img.load()
    assert pixels is not None
    for x in range(width):
        for y in range(height):
            pixels[x, y] = (
                (x * 7 + y * 13) % 256,
                (x * 3 + y * 5) % 256,
                (x ^ y) % 256,
            )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    assert len(data) > 512
    return data


# ---------------------------------------------------------------------------
# 1. RFC 9110 If-None-Match helper
# ---------------------------------------------------------------------------


def test_if_none_match_rfc9110_matching() -> None:
    etag = '"a1b2c3d4e5f6"'
    assert _if_none_match_matches('"a1b2c3d4e5f6"', etag) is True
    assert _if_none_match_matches('W/"a1b2c3d4e5f6"', etag) is True
    assert (
        _if_none_match_matches('"000000000000", W/"a1b2c3d4e5f6", "ffffff"', etag)
        is True
    )
    assert _if_none_match_matches("*", etag) is True
    assert _if_none_match_matches('"deadbeef0000"', etag) is False
    assert _if_none_match_matches("", etag) is False
    assert _if_none_match_matches(None, etag) is False
    assert _if_none_match_matches("unquoted-junk", etag) is False


# ---------------------------------------------------------------------------
# 2. ASGI compression middleware (brotli-asgi)
# ---------------------------------------------------------------------------


async def test_brotli_gzip_and_identity_compression(tmp_path: Path) -> None:
    app = create_webui_app(WebUIConfig(), config_path=tmp_path / "config.json")
    client = app.test_client()

    # Identity (no Accept-Encoding) — still includes Vary: Accept-Encoding (RFC 9110)
    resp_plain = await client.get("/static/webui.js")
    assert resp_plain.status_code == 200
    assert "Content-Encoding" not in resp_plain.headers
    assert "Accept-Encoding" in resp_plain.headers.get("Vary", "")
    plain_bytes = await resp_plain.get_data()
    assert len(plain_bytes) > 10_000

    # Brotli (Vary must not be duplicated)
    resp_br = await client.get(
        "/static/webui.js",
        headers={"Accept-Encoding": "br, gzip, deflate"},
    )
    assert resp_br.status_code == 200
    assert resp_br.headers.get("Content-Encoding") == "br"
    vary_parts = [v.strip() for v in resp_br.headers.get("Vary", "").split(",")]
    assert vary_parts.count("Accept-Encoding") == 1
    br_bytes = await resp_br.get_data()
    assert len(br_bytes) < len(plain_bytes)
    assert brotli.decompress(br_bytes) == plain_bytes

    # Gzip fallback
    resp_gz = await client.get(
        "/static/webui.js",
        headers={"Accept-Encoding": "gzip, deflate"},
    )
    assert resp_gz.status_code == 200
    assert resp_gz.headers.get("Content-Encoding") == "gzip"
    assert "Accept-Encoding" in resp_gz.headers.get("Vary", "")
    gz_bytes = await resp_gz.get_data()
    assert len(gz_bytes) < len(plain_bytes)
    assert gzip.decompress(gz_bytes) == plain_bytes

    # JSON API (/api/config/schema) compressed with br
    resp_schema_br = await client.get(
        "/api/config/schema",
        headers={"Accept-Encoding": "br"},
    )
    assert resp_schema_br.status_code == 200
    assert resp_schema_br.headers.get("Content-Encoding") == "br"
    assert "Accept-Encoding" in resp_schema_br.headers.get("Vary", "")
    decoded_schema = json.loads(brotli.decompress(await resp_schema_br.get_data()))
    assert "properties" in decoded_schema

    # Small response (<512B) is NOT compressed
    resp_small = await client.get(
        "/api/meta",
        headers={"Accept-Encoding": "br, gzip"},
    )
    assert resp_small.status_code == 200
    assert "Content-Encoding" not in resp_small.headers


async def test_compression_skips_images_and_304(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    await db.connect()
    try:
        sticker_store = StickerStore(
            db, StickerConfig(storage_dir=str(tmp_path / "st"))
        )
        await sticker_store.init()
        png_bytes = _make_png_bytes()
        rec, status = await sticker_store.add_sticker_bytes(
            png_bytes,
            category="happy",
            description="test",
            emotion_tags=("happy",),
            usage_scenarios=("greeting",),
            ocr_text="",
            use_vlm=False,
        )
        assert status == "added" and rec is not None
        sticker_id = rec.id

        app = create_webui_app(
            WebUIConfig(),
            config_path=tmp_path / "config.json",
            sticker_store=sticker_store,
        )
        client = app.test_client()

        # Image endpoint must NOT be double-compressed even with br/gzip requested
        for enc in ("br", "gzip"):
            img_resp = await client.get(
                f"/api/stickers/{sticker_id}/image",
                headers={"Accept-Encoding": enc},
            )
            assert img_resp.status_code == 200
            assert "Content-Encoding" not in img_resp.headers
            assert await img_resp.get_data() == png_bytes

        # 304 Not Modified must NOT carry Content-Encoding and must have empty body
        first = await client.get("/static/webui.css")
        etag = first.headers["ETag"]
        for enc in ("br", "gzip"):
            resp_304 = await client.get(
                "/static/webui.css",
                headers={"Accept-Encoding": enc, "If-None-Match": etag},
            )
            assert resp_304.status_code == 304
            assert "Content-Encoding" not in resp_304.headers
            assert await resp_304.get_data() == b""
            assert resp_304.headers["ETag"] == etag
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Index HTML fingerprinting + Static strong cache + ETag / 304
# ---------------------------------------------------------------------------


async def test_index_html_fingerprinting_and_304(tmp_path: Path) -> None:
    app = create_webui_app(WebUIConfig(), config_path=tmp_path / "config.json")
    client = app.test_client()

    resp = await client.get("/")
    assert resp.status_code == 200
    assert resp.headers["Cache-Control"] == "no-cache"
    assert resp.headers["Content-Security-Policy"] == _INDEX_HTML_CSP
    html_etag = resp.headers.get("ETag", "")
    assert re.fullmatch(r'"[0-9a-f]{12}"', html_etag)

    html = await resp.get_data(as_text=True)
    css_match = re.search(r'href="/static/webui\.css\?v=([0-9a-f]{12})"', html)
    js_match = re.search(r'src="/static/webui\.js\?v=([0-9a-f]{12})"', html)
    assert css_match is not None
    assert js_match is not None
    css_hash = css_match.group(1)
    js_hash = js_match.group(1)

    # Matching If-None-Match -> 304 with security headers + ETag + Cache-Control
    resp_304 = await client.get("/", headers={"If-None-Match": html_etag})
    assert resp_304.status_code == 304
    assert await resp_304.get_data() == b""
    assert resp_304.headers["ETag"] == html_etag
    assert resp_304.headers["Cache-Control"] == "no-cache"
    assert resp_304.headers["Content-Security-Policy"] == _INDEX_HTML_CSP
    assert resp_304.headers["X-Content-Type-Options"] == "nosniff"
    assert resp_304.headers["X-Frame-Options"] == "DENY"
    assert resp_304.headers["Referrer-Policy"] == "no-referrer"

    # Fingerprinted static assets -> immutable 1-year cache
    js_imm = await client.get(f"/static/webui.js?v={js_hash}")
    assert js_imm.status_code == 200
    assert js_imm.headers["Cache-Control"] == "public, max-age=31536000, immutable"
    assert js_imm.headers["ETag"] == f'"{js_hash}"'

    css_imm = await client.get(f"/static/webui.css?v={css_hash}")
    assert css_imm.status_code == 200
    assert css_imm.headers["Cache-Control"] == "public, max-age=31536000, immutable"
    assert css_imm.headers["ETag"] == f'"{css_hash}"'

    # Unversioned or mismatched ?v -> must-revalidate
    js_unver = await client.get("/static/webui.js")
    assert js_unver.status_code == 200
    assert js_unver.headers["Cache-Control"] == "public, max-age=0, must-revalidate"
    assert js_unver.headers["ETag"] == f'"{js_hash}"'

    js_wrong_v = await client.get("/static/webui.js?v=000000000000")
    assert js_wrong_v.status_code == 200
    assert js_wrong_v.headers["Cache-Control"] == "public, max-age=0, must-revalidate"

    # Weak ETag & comma-separated list -> 304
    js_304_weak = await client.get(
        f"/static/webui.js?v={js_hash}",
        headers={"If-None-Match": f'"deadbeef0000", W/"{js_hash}", "111111111111"'},
    )
    assert js_304_weak.status_code == 304
    assert await js_304_weak.get_data() == b""
    assert js_304_weak.headers["ETag"] == f'"{js_hash}"'
    assert js_304_weak.headers["Cache-Control"] == "public, max-age=31536000, immutable"


# ---------------------------------------------------------------------------
# 4. /api/config/schema & /api/config/defaults private ETag + auth gate
# ---------------------------------------------------------------------------


async def test_schema_and_defaults_private_etag_and_auth_enforcement(
    tmp_path: Path,
) -> None:
    token = "secret-pr101-token"
    app = create_webui_app(
        WebUIConfig(auth_token=token),
        config_path=tmp_path / "config.json",
    )
    async with app.test_app():
        client = app.test_client()
        auth_headers = {"Authorization": f"Bearer {token}"}

        for endpoint in ("/api/config/schema", "/api/config/defaults"):
            # Unauthenticated must still return 401 even with If-None-Match: *
            unauth = await client.get(endpoint, headers={"If-None-Match": "*"})
            assert unauth.status_code == 401
            assert unauth.headers["Cache-Control"] == "no-store"
            assert "ETag" not in unauth.headers

            # Authenticated -> private, no-cache + strong ETag + Vary
            authed = await client.get(endpoint, headers=auth_headers)
            assert authed.status_code == 200
            assert authed.headers["Cache-Control"] == "private, no-cache"
            assert "public" not in authed.headers["Cache-Control"]
            assert "Accept-Encoding" in authed.headers.get("Vary", "")
            etag = authed.headers.get("ETag", "")
            assert re.fullmatch(r'"[0-9a-f]{12}"', etag)

            # Authenticated + matching If-None-Match -> 304
            cached = await client.get(
                endpoint,
                headers={**auth_headers, "If-None-Match": f"W/{etag}"},
            )
            assert cached.status_code == 304
            assert await cached.get_data() == b""
            assert cached.headers["ETag"] == etag
            assert cached.headers["Cache-Control"] == "private, no-cache"
            assert "Accept-Encoding" in cached.headers.get("Vary", "")

        # Sensitive/dynamic endpoints remain no-store
        for dynamic_ep in ("/api/meta", "/api/config", "/api/overview", "/api/chats"):
            r = await client.get(dynamic_ep, headers=auth_headers)
            assert r.status_code == 200
            assert r.headers["Cache-Control"] == "no-store"


# ---------------------------------------------------------------------------
# 5. /api/meta config_corrupted flag
# ---------------------------------------------------------------------------


async def test_meta_config_corrupted_flag(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    token = "tok-corrupt-check"
    app = create_webui_app(
        WebUIConfig(auth_token=token),
        config_path=cfg_path,
    )
    client = app.test_client()
    auth_headers = {"Authorization": f"Bearer {token}"}

    # 1. Missing config -> not corrupted
    r_missing = await client.get("/api/meta", headers=auth_headers)
    assert r_missing.status_code == 200
    assert (await r_missing.get_json())["config_corrupted"] is False

    # 2. Valid config -> not corrupted
    save_config(AppConfig(), cfg_path)
    r_valid = await client.get("/api/meta", headers=auth_headers)
    assert r_valid.status_code == 200
    assert (await r_valid.get_json())["config_corrupted"] is False

    # 3. Corrupted JSON syntax -> config_corrupted=True
    cfg_path.write_text("{not valid json", encoding="utf-8")
    r_bad_json = await client.get("/api/meta", headers=auth_headers)
    assert r_bad_json.status_code == 200
    assert (await r_bad_json.get_json())["config_corrupted"] is True

    # Unauthenticated must NOT leak config_corrupted
    r_unauth = await client.get("/api/meta")
    assert r_unauth.status_code == 200
    assert await r_unauth.get_json() == {
        "auth_required": True,
        "authenticated": False,
    }

    # 4. Schema validation failure -> config_corrupted=True
    cfg_path.write_text(json.dumps({"webui": {"port": "not-an-int"}}), encoding="utf-8")
    r_bad_schema = await client.get("/api/meta", headers=auth_headers)
    assert r_bad_schema.status_code == 200
    assert (await r_bad_schema.get_json())["config_corrupted"] is True


# ---------------------------------------------------------------------------
# 6. Frontend webui.js waterfall elimination & lazy-loading contract
# ---------------------------------------------------------------------------


def test_webui_js_lazy_load_and_parallel_bootstrap_contract() -> None:
    js_path = Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    js_text = js_path.read_text(encoding="utf-8")

    # Syntax check via Node if available
    node_bin = shutil.which("node")
    if node_bin is not None:
        proc = subprocess.run(
            [node_bin, "--check", str(js_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"

    # Verify apiFetch respects options.cache and schema/defaults pass no-cache
    assert 'cache: options.cache ?? "no-store"' in js_text
    assert 'apiFetch("/api/config/schema", { cache: "no-cache" })' in js_text
    assert 'apiFetch("/api/config/defaults", { cache: "no-cache" })' in js_text

    # Verify loadDryRunStatus resyncs chat session badges when on chats page
    dry_run_fn_match = re.search(
        r"async function loadDryRunStatus\([^)]*\)\s*\{(.*?)\n\}",
        js_text,
        re.DOTALL,
    )
    assert dry_run_fn_match is not None
    assert "syncChatSessionsDryRunFlags()" in dry_run_fn_match.group(1)

    # Verify ensureSchemaAndConfigLoaded exists with in-flight promise dedup
    assert "async function ensureSchemaAndConfigLoaded(" in js_text
    assert "state.schemaConfigPromise" in js_text

    # Verify bootstrap fires /api/overview in parallel before awaiting loadMeta
    bootstrap_match = re.search(
        r"async function bootstrap\(\)\s*\{(.*?)\n\}",
        js_text,
        re.DOTALL,
    )
    assert bootstrap_match is not None
    bootstrap_body = bootstrap_match.group(1)
    overview_idx = bootstrap_body.index('apiFetch("/api/overview")')
    meta_idx = bootstrap_body.index("await loadMeta()")
    assert overview_idx < meta_idx, (
        "bootstrap must fire /api/overview in parallel with loadMeta"
    )
    assert "state.meta.config_corrupted" in bootstrap_body
    # Must NOT unconditionally call loadSchemaAndConfig() on healthy overview landing
    assert "await loadSchemaAndConfig()" not in bootstrap_body

    # Verify authForm submit verifies via loadMeta() instead of blocking on schema load
    auth_submit_re = (
        r'els\.authForm\.addEventListener\("submit",\s*async\s*\(ev\)\s*=>\s*\{'
        r"(.*?)\n  \}\);"
    )
    auth_submit_match = re.search(
        auth_submit_re,
        js_text,
        re.DOTALL,
    )
    assert auth_submit_match is not None
    auth_submit_body = auth_submit_match.group(1)
    assert "await loadMeta()" in auth_submit_body
    assert "const ok = await loadSchemaAndConfig()" not in auth_submit_body
    assert "state.meta?.config_corrupted" in auth_submit_body

    # Verify switchPage("settings") lazy-loads and switchPage("chats") fetches dry-run
    assert "loadDryRunStatus" in js_text
    assert 'apiFetch("/api/napcat/dry-run")' in js_text

    # Verify handleSetDefaultPersona lazy-loads config when not yet loaded
    persona_default_match = re.search(
        r"async function handleSetDefaultPersona\(personaId\)\s*\{(.*?)\n\}",
        js_text,
        re.DOTALL,
    )
    assert persona_default_match is not None
    assert "ensureSchemaAndConfigLoaded()" in persona_default_match.group(1)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_webui_js_bootstrap_runtime_behavior_in_node() -> None:
    """Execute key bootstrap / lazy-load / dedup flows in Node with mocked DOM/fetch."""
    js_path = Path(__file__).resolve().parent.parent / "spectra" / "static" / "webui.js"
    # Extract and test ensureSchemaAndConfigLoaded dedup & bootstrap parallel behavior
    script = r"""
const fs = require("fs");
const vm = require("vm");

const src = fs.readFileSync(process.argv[1], "utf8");

function extractFn(name) {
  const re = new RegExp(`(?:async\\s+)?function\\s+${name}\\s*\\(`);
  const m = re.exec(src);
  if (!m) throw new Error(`Function ${name} not found`);
  // Skip parameter list (which may contain destructured `{ ... }`)
  let p = src.indexOf("(", m.index);
  let pDepth = 0;
  for (; p < src.length; p++) {
    if (src[p] === "(") pDepth++;
    else if (src[p] === ")") {
      pDepth--;
      if (pDepth === 0) break;
    }
  }
  let i = src.indexOf("{", p);
  let depth = 0;
  for (; i < src.length; i++) {
    if (src[i] === "{") depth++;
    else if (src[i] === "}") {
      depth--;
      if (depth === 0) return src.slice(m.index, i + 1);
    }
  }
  throw new Error(`Unclosed function ${name}`);
}

const bundle = [
  extractFn("apiFetch"),
  extractFn("renderSettingsLoadError"),
  extractFn("ensureSchemaAndConfigLoaded"),
  extractFn("applyOverviewResponse"),
  extractFn("bootstrap"),
].join("\n\n");

function makeFakeElement(tag) {
  let _text = "";
  const el = {
    tagName: tag,
    className: "",
    children: [],
    listeners: {},
    get textContent() {
      return _text;
    },
    set textContent(val) {
      _text = String(val ?? "");
      if (_text === "") this.children = [];
    },
    appendChild(child) {
      this.children.push(child);
      return child;
    },
    addEventListener(evt, fn) {
      this.listeners[evt] = fn;
    },
  };
  return el;
}

async function runScenario(name, setup) {
  const calls = [];
  const toasts = [];
  const authModals = [];
  let overviewRendered = 0;
  let napcatLoaded = 0;
  let schemaLoads = 0;
  let failSchemaCount = setup.failSchemaCount || 0;
  const formRoot = makeFakeElement("div");

  const ctx = {
    Promise,
    Error,
    String,
    Array,
    Boolean,
    Headers: globalThis.Headers,
    fetch: setup.fetch || (async () => ({
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => ({}),
    })),
    document: {
      createElement: (tag) => makeFakeElement(tag),
    },
    els: {
      formRoot,
    },
    state: {
      meta: null,
      schema: null,
      draftConfig: null,
      corruptedRecovery: null,
      schemaConfigLoaded: false,
      schemaConfigPromise: null,
      activePage: "overview",
      dryRunGroups: [],
      dryRunOverrides: {},
      overviewData: null,
    },
    initElements: () => {},
    loadChatAutoRefreshPref: () => true,
    syncChatAutoRefreshButton: () => {},
    applyPageDom: () => {},
    observeSettingsTopbarHeight: () => {},
    initTheme: () => {},
    bindEvents: () => {},
    getAuthToken: () => setup.token || "",
    openAuthModal: (msg) => authModals.push(msg),
    showToast: (msg, kind) => toasts.push({ msg, kind }),
    syncDryRunState: () => {},
    renderOverview: () => { overviewRendered++; },
    loadNapcatStatus: () => { napcatLoaded++; },
    loadMeta: async () => {
      calls.push("/api/meta");
      ctx.state.meta = setup.meta;
    },
    loadSchemaAndConfig: async () => {
      schemaLoads++;
      calls.push("loadSchemaAndConfig");
      await new Promise((r) => setTimeout(r, 15));
      if (failSchemaCount > 0) {
        failSchemaCount--;
        throw new Error("simulated network failure");
      }
      ctx.state.schema = { properties: {} };
      ctx.state.draftConfig = {};
      ctx.state.schemaConfigLoaded = true;
      return true;
    },
  };

  vm.createContext(ctx);
  vm.runInContext(bundle, ctx);
  // Override apiFetch for bootstrap scenarios unless testing apiFetch directly
  if (!setup.useRealApiFetch) {
    ctx.apiFetch = async (url) => {
      calls.push(url);
      if (url === "/api/overview") return setup.overviewRes;
      throw new Error("unexpected url " + url);
    };
  }
  await ctx.bootstrap();
  return {
    calls,
    toasts,
    authModals,
    overviewRendered,
    napcatLoaded,
    schemaLoads,
    getSchemaLoads: () => schemaLoads,
    formRoot,
    ctx,
  };
}

(async () => {
  // Scenario 1: Healthy landing -> parallel /api/overview + /api/meta, no schema load
  const s1 = await runScenario("healthy", {
    meta: { auth_required: false, authenticated: true, config_corrupted: false },
    overviewRes: { ok: true, status: 200, data: { dry_run: false } },
  });
  if (s1.schemaLoads !== 0) throw new Error("S1 should not load schema/config");
  if (s1.overviewRendered !== 1) throw new Error("S1 should render overview");
  if (s1.calls[0] !== "/api/overview" || s1.calls[1] !== "/api/meta") {
    throw new Error(
      "S1 should fire /api/overview in parallel with /api/meta, got " +
      JSON.stringify(s1.calls)
    );
  }

  // Scenario 2: Unauth -> /api/overview 401, no toast, auth modal opens
  const s2 = await runScenario("unauth", {
    meta: { auth_required: true, authenticated: false },
    overviewRes: { ok: false, status: 401, data: { error: "Unauthorized" } },
  });
  if (s2.authModals.length !== 1) throw new Error("S2 should open auth modal");
  if (s2.toasts.length !== 0) throw new Error("S2 must not show error toast on 401");
  if (s2.schemaLoads !== 0) throw new Error("S2 must not load schema/config");

  // Scenario 3: Corrupted config -> automatically calls loadSchemaAndConfig
  const s3 = await runScenario("corrupted", {
    meta: { auth_required: false, authenticated: true, config_corrupted: true },
    overviewRes: { ok: true, status: 200, data: {} },
  });
  if (s3.schemaLoads !== 1) {
    throw new Error("S3 must load schema/config for corrupted recovery");
  }
  if (s3.overviewRendered !== 0) {
    throw new Error("S3 must not render overview when config corrupted");
  }

  // Scenario 4: In-flight promise deduplication on ensureSchemaAndConfigLoaded
  const [r1, r2, r3] = await Promise.all([
    s1.ctx.ensureSchemaAndConfigLoaded(),
    s1.ctx.ensureSchemaAndConfigLoaded(),
    s1.ctx.ensureSchemaAndConfigLoaded(),
  ]);
  if (!r1 || !r2 || !r3) throw new Error("S4 dedup should resolve true");
  if (s1.getSchemaLoads() !== 1) {
    throw new Error(
      "S4 concurrent calls must dedup to 1 load, got " + s1.getSchemaLoads()
    );
  }
  // Subsequent call after loaded should be a no-op
  await s1.ctx.ensureSchemaAndConfigLoaded();
  if (s1.getSchemaLoads() !== 1) throw new Error("S4 cached call should not reload");

  // Scenario 5: Network failure in ensureSchemaAndConfigLoaded does not reject,
  // renders error/retry banner, and retry succeeds
  const s5 = await runScenario("fail-then-retry", {
    meta: { auth_required: false, authenticated: true, config_corrupted: false },
    overviewRes: { ok: true, status: 200, data: {} },
    failSchemaCount: 1,
  });
  const okFail = await s5.ctx.ensureSchemaAndConfigLoaded();
  if (okFail !== false) throw new Error("S5 should return false on failure");
  if (s5.toasts.length !== 1) throw new Error("S5 should toast on failure");
  if (s5.formRoot.children.length !== 1 ||
      !s5.formRoot.children[0].className.includes("banner-danger")) {
    throw new Error("S5 should render danger banner instead of staying in loading");
  }
  const retryBtn = s5.formRoot.children[0].children.find((c) => c.tagName === "button");
  if (!retryBtn || typeof retryBtn.listeners.click !== "function") {
    throw new Error("S5 should render clickable retry button");
  }
  const okRetry = await s5.ctx.ensureSchemaAndConfigLoaded();
  if (okRetry !== true) throw new Error("S5 retry should succeed");
  if (s5.getSchemaLoads() !== 2) throw new Error("S5 should have attempted 2 loads");

  // Scenario 6: apiFetch passes through cache option and defaults to no-store
  const fetchOpts = [];
  const s6 = await runScenario("apifetch-cache", {
    meta: { auth_required: false, authenticated: true, config_corrupted: false },
    overviewRes: { ok: true, status: 200, data: {} },
    useRealApiFetch: true,
    fetch: async (url, opts) => {
      fetchOpts.push({ url, cache: opts.cache });
      return {
        ok: true,
        status: 200,
        headers: { get: () => "application/json" },
        json: async () => ({}),
      };
    },
  });
  await s6.ctx.apiFetch("/api/config/schema", { cache: "no-cache" });
  await s6.ctx.apiFetch("/api/config");
  const schemaCall = fetchOpts.find((c) => c.url === "/api/config/schema");
  const cfgCall = fetchOpts.find((c) => c.url === "/api/config");
  if (!schemaCall || schemaCall.cache !== "no-cache") {
    throw new Error("S6 schema must pass cache: no-cache");
  }
  if (!cfgCall || cfgCall.cache !== "no-store") {
    throw new Error("S6 default apiFetch must remain cache: no-store");
  }

  console.log("ALL_NODE_SCENARIOS_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        [shutil.which("node") or "node", "-e", script, str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Node runtime test failed:\n{proc.stdout}\n{proc.stderr}"
    )
    assert "ALL_NODE_SCENARIOS_OK" in proc.stdout
