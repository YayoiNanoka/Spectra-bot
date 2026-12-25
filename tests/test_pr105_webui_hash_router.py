"""Tests for PR #105: WebUI native URL hash router & chat sessionStorage persistence.

Covers:
1. Direct Node ESM unit tests for VALID_WEBUI_PAGES, parsePageFromHash,
   isExplicitInvalidPageHash, syncPageHash, getStoredChatSessionKey,
   setStoredChatSessionKey.
2. Runtime behavior in Node for switchPage, hashchange (including authModal
   guard and chatReplayRunId cleanup), sessionStorage chat selection restore/fallback,
   bootstrap() parallel prefetch on #chats / #overview, direct landing on all 13 pages,
   401 auth flow staying on target hash page, and config_corrupted -> #settings.
3. Static contract checks against spectra/static/webui.js.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WEBUI_JS = _REPO_ROOT / "spectra" / "static" / "webui.js"


def test_webui_js_hash_router_static_contract() -> None:
    js_text = _WEBUI_JS.read_text(encoding="utf-8")

    node_bin = shutil.which("node")
    if node_bin is not None:
        proc = subprocess.run(
            [node_bin, "--check", str(_WEBUI_JS)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"

    # 13 pages in applyPageDom must match VALID_WEBUI_PAGES exactly
    apply_dom_match = re.search(
        r"function applyPageDom\(\)\s*\{(.*?)\n\}",
        js_text,
        re.DOTALL,
    )
    assert apply_dom_match is not None
    nav_pages = re.findall(r'\["([a-z-]+)",\s*els\.mode', apply_dom_match.group(1))
    assert nav_pages == [
        "overview",
        "chats",
        "eval-replay",
        "personas",
        "model-presets",
        "stickers",
        "diaries",
        "memories",
        "character-kb",
        "kb",
        "logs",
        "usage",
        "model-calls",
        "settings",
    ]

    assert "export const VALID_WEBUI_PAGES" in js_text
    assert "export function parsePageFromHash(" in js_text
    assert (
        'CHAT_ACTIVE_SESSION_STORAGE_KEY = "spectra_webui_chat_active_session"'
        in js_text
    )
    assert 'window.addEventListener("hashchange", handleHashChange)' in js_text
    assert 'window.addEventListener("popstate", handleHashChange)' in js_text
    assert "innerHTML" not in js_text


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_webui_js_hash_router_esm_pure_exports() -> None:
    """Import exported pure helpers directly from webui.js as a Node ES module."""
    script = r"""
const { pathToFileURL } = require("url");

(async () => {
  const mod = await import(pathToFileURL(process.argv[1]).href);

  const expectedPages = [
    "overview",
    "chats",
    "eval-replay",
    "personas",
    "model-presets",
    "stickers",
    "diaries",
    "memories",
    "character-kb",
    "kb",
    "logs",
    "usage",
    "model-calls",
    "settings",
  ];

  if (JSON.stringify(mod.VALID_WEBUI_PAGES) !== JSON.stringify(expectedPages)) {
    throw new Error(
      "VALID_WEBUI_PAGES mismatch: " + JSON.stringify(mod.VALID_WEBUI_PAGES)
    );
  }

  // parsePageFromHash: all 13 pages + formatting variants
  for (const p of expectedPages) {
    if (mod.parsePageFromHash(`#${p}`) !== p) {
      throw new Error(`parsePageFromHash(#${p}) failed`);
    }
    if (mod.parsePageFromHash(`#/${p}`) !== p) {
      throw new Error(`parsePageFromHash(#/${p}) failed`);
    }
    if (mod.parsePageFromHash(p) !== p) {
      throw new Error(`parsePageFromHash(${p}) failed`);
    }
    if (mod.parsePageFromHash(`  #/${p.toUpperCase()}/  `) !== p) {
      throw new Error(`parsePageFromHash uppercase/whitespace failed for ${p}`);
    }
    if (mod.isExplicitInvalidPageHash(`#${p}`) !== false) {
      throw new Error(`isExplicitInvalidPageHash should be false for #${p}`);
    }
  }

  // Empty / blank / unknown hashes
  for (const emptyHash of ["", "   ", "#", "#/", null, undefined]) {
    if (mod.parsePageFromHash(emptyHash) !== "overview") {
      throw new Error(`Empty hash ${String(emptyHash)} must fallback to overview`);
    }
    if (mod.isExplicitInvalidPageHash(emptyHash) !== false) {
      throw new Error(`Empty hash ${String(emptyHash)} must not be explicit invalid`);
    }
  }
  const badHashes = [
    "#nonexistent",
    "#/unknown",
    "#chats/group:100101",
    "#chats?id=100101",
  ];
  for (const badHash of badHashes) {
    if (mod.parsePageFromHash(badHash) !== "overview") {
      throw new Error(`Invalid hash ${badHash} must fallback to overview`);
    }
    if (mod.isExplicitInvalidPageHash(badHash) !== true) {
      throw new Error(`Invalid hash ${badHash} must be flagged explicit invalid`);
    }
  }

  // syncPageHash with mocked window.location & window.history
  const historyOps = [];
  globalThis.window = {
    location: { hash: "" },
    history: {
      pushState: (_s, _t, url) => {
        historyOps.push({ op: "push", url });
        globalThis.window.location.hash = url;
      },
      replaceState: (_s, _t, url) => {
        historyOps.push({ op: "replace", url });
        globalThis.window.location.hash = url;
      },
    },
  };

  if (mod.syncPageHash("chats") !== true) {
    throw new Error("syncPageHash(chats) should push");
  }
  if (mod.syncPageHash("chats") !== false) {
    throw new Error("syncPageHash(chats) when already #chats must be a no-op");
  }
  if (mod.syncPageHash("settings", { replace: true }) !== true) {
    throw new Error("syncPageHash(settings, replace) should replace");
  }
  if (mod.syncPageHash("not-a-page", { replace: true }) !== true) {
    throw new Error("syncPageHash(invalid, replace) should normalize to #overview");
  }
  if (
    JSON.stringify(historyOps) !==
    JSON.stringify([
      { op: "push", url: "#chats" },
      { op: "replace", url: "#settings" },
      { op: "replace", url: "#overview" },
    ])
  ) {
    throw new Error("Unexpected historyOps: " + JSON.stringify(historyOps));
  }
  delete globalThis.window;

  // getStoredChatSessionKey / setStoredChatSessionKey
  const store = new Map();
  globalThis.sessionStorage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  };
  if (mod.getStoredChatSessionKey() !== "") {
    throw new Error("Initial stored chat session key must be empty");
  }
  mod.setStoredChatSessionKey("group:100101");
  if (mod.getStoredChatSessionKey() !== "group:100101") {
    throw new Error("Stored chat session key did not persist");
  }
  if (store.get("spectra_webui_chat_active_session") !== "group:100101") {
    throw new Error("Storage key name mismatch");
  }
  mod.setStoredChatSessionKey("");
  if (mod.getStoredChatSessionKey() !== "") {
    throw new Error("Clearing stored chat session key failed");
  }

  // Graceful fallback when sessionStorage throws (private mode / blocked storage)
  globalThis.sessionStorage = {
    getItem: () => {
      throw new Error("SecurityError");
    },
    setItem: () => {
      throw new Error("QuotaExceededError");
    },
    removeItem: () => {
      throw new Error("SecurityError");
    },
  };
  if (mod.getStoredChatSessionKey() !== "") {
    throw new Error("getStoredChatSessionKey must swallow storage errors");
  }
  mod.setStoredChatSessionKey("group:100102"); // must not throw
  delete globalThis.sessionStorage;

  console.log("ESM_EXPORTS_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        [shutil.which("node") or "node", "-e", script, str(_WEBUI_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Node ESM export test failed:\n{proc.stdout}\n{proc.stderr}"
    )
    assert "ESM_EXPORTS_OK" in proc.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_webui_js_hash_router_runtime_flows_in_node() -> None:
    """Test switchPage, hashchange, sessionStorage, parallel bootstrap & auth."""
    script = r"""
const fs = require("fs");
const vm = require("vm");

const src = fs.readFileSync(process.argv[1], "utf8");

function extractConst(name) {
  const re = new RegExp(`(?:export\\s+)?const\\s+${name}\\s*=`);
  const m = re.exec(src);
  if (!m) throw new Error(`Const ${name} not found`);
  let i = m.index;
  // Find terminating semicolon at bracket/paren depth 0
  let pDepth = 0;
  let bDepth = 0;
  for (; i < src.length; i++) {
    const ch = src[i];
    if (ch === "(") pDepth++;
    else if (ch === ")") pDepth--;
    else if (ch === "[") bDepth++;
    else if (ch === "]") bDepth--;
    else if (ch === ";" && pDepth === 0 && bDepth === 0) {
      return src.slice(m.index, i + 1).replace(/^export\s+/, "");
    }
  }
  throw new Error(`Unterminated const ${name}`);
}

function extractFn(name) {
  const re = new RegExp(`(?:export\\s+)?(?:async\\s+)?function\\s+${name}\\s*\\(`);
  const m = re.exec(src);
  if (!m) throw new Error(`Function ${name} not found`);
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
      if (depth === 0) {
        return src.slice(m.index, i + 1).replace(/^export\s+/, "");
      }
    }
  }
  throw new Error(`Unclosed function ${name}`);
}

// Extract authForm submit listener from bindEvents to test the real auth flow
function extractAuthSubmitFn() {
  const marker = 'els.authForm.addEventListener("submit", async (ev) => {';
  const start = src.indexOf(marker);
  if (start === -1) throw new Error("authForm submit listener not found");
  const arrowStart = src.indexOf("async (ev) => {", start);
  let i = src.indexOf("{", arrowStart);
  let depth = 0;
  for (; i < src.length; i++) {
    if (src[i] === "{") depth++;
    else if (src[i] === "}") {
      depth--;
      if (depth === 0) {
        const body = src.slice(arrowStart, i + 1);
        return `var submitAuthForm = ${body};`;
      }
    }
  }
  throw new Error("Unclosed authForm submit listener");
}

const bundle = [
  extractConst("CHAT_ACTIVE_SESSION_STORAGE_KEY"),
  extractConst("VALID_WEBUI_PAGES"),
  extractConst("VALID_WEBUI_PAGE_SET"),
  extractFn("normalizeHashPageToken"),
  extractFn("parsePageFromHash"),
  extractFn("isExplicitInvalidPageHash"),
  extractFn("syncPageHash"),
  extractFn("getStoredChatSessionKey"),
  extractFn("setStoredChatSessionKey"),
  extractFn("isAuthModalOpen"),
  extractFn("applyDryRunResponse"),
  extractFn("loadDryRunStatus"),
  extractFn("buildChatSessionsParams"),
  extractFn("selectChatSession"),
  extractFn("loadChatSessions"),
  extractFn("loadPageData"),
  extractFn("handleHashChange"),
  extractFn("switchPage"),
  extractFn("applyOverviewResponse"),
  extractFn("bootstrap"),
  extractAuthSubmitFn(),
].join("\n\n");

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    toggle: (c, force) => {
      if (force === undefined) {
        if (set.has(c)) set.delete(c);
        else set.add(c);
      } else if (force) set.add(c);
      else set.delete(c);
    },
    contains: (c) => set.has(c),
  };
}

function createHarness(opts = {}) {
  const apiCalls = [];
  const loaderCalls = [];
  const historyOps = [];
  const pageDomFrames = [];
  const toasts = [];
  const authModals = [];
  const pollingEvents = [];
  let replayResetCount = 0;
  let popoverCloseCount = 0;
  let authToken = opts.token || "";
  const store = new Map(Object.entries(opts.sessionStorage || {}));
  const windowListeners = {};

  const authModalEl = {
    classList: makeClassList(opts.authModalOpen ? [] : ["hidden"]),
  };

  const win = {
    location: { hash: opts.initialHash || "" },
    history: {
      pushState: (_s, _t, url) => {
        historyOps.push({ op: "push", url });
        win.location.hash = url;
      },
      replaceState: (_s, _t, url) => {
        historyOps.push({ op: "replace", url });
        win.location.hash = url;
      },
    },
    addEventListener: (evt, fn) => {
      windowListeners[evt] = fn;
    },
  };

  const ctx = {
    Promise,
    Error,
    String,
    Array,
    Boolean,
    Object,
    Set,
    Map,
    URLSearchParams,
    window: win,
    sessionStorage: {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => store.set(k, String(v)),
      removeItem: (k) => store.delete(k),
    },
    document: {
      createElement: (tag) => ({ tagName: tag, className: "", textContent: "" }),
    },
    els: {
      authModal: authModalEl,
      authInput: { value: opts.submitToken || "valid-token" },
      authError: { classList: makeClassList(["hidden"]) },
      rawEditor: { value: "" },
      formRoot: { textContent: "", appendChild: () => {} },
    },
    state: {
      meta: opts.meta || null,
      schema: null,
      draftConfig: null,
      corruptedRecovery: null,
      schemaConfigLoaded: false,
      activePage: "overview",
      settingsSubMode: "visual",
      dryRunLoaded: false,
      dryRun: false,
      dryRunGroups: [],
      dryRunOverrides: {},
      overviewData: null,
      logsAutoRefresh: Boolean(opts.logsAutoRefresh),
      chatAutoRefresh: true,
      chatTypeFilter: "all",
      chatSessionQuery: "",
      chatReplayRunId: opts.chatReplayRunId || null,
      chatReplayRunMeta: opts.chatReplayRunId ? { run_id: opts.chatReplayRunId } : null,
      chatSessionsReqSeq: 0,
      chatSessions: [],
      chatSessionsSignature: "",
      chatActiveSessionKey: "",
      chatActiveSession: null,
      chatSelectedTraceId: "",
      chatMessages: [],
      chatEpisodes: [],
      chatTopicFilter: null,
      chatTopicsMap: new Map(),
      chatTopicsSignature: "",
      chatOldestId: null,
      chatHasMore: false,
      chatLoadingMore: false,
      chatMsgsLoading: false,
      chatTracesById: new Map(),
      chatTracesByMsgId: new Map(),
      chatCallBadgesByTraceId: new Map(),
      chatTracePayloadCache: new Map(),
      chatBgReqSeq: 0,
      chatBgLoading: false,
      chatBgCalls: [],
      chatProfileReqSeq: 0,
      chatSubview: "stream",
    },
    initElements: () => {},
    loadChatAutoRefreshPref: () => true,
    syncChatAutoRefreshButton: () => {},
    applyPageDom: () => {
      pageDomFrames.push(ctx.state.activePage);
    },
    observeSettingsTopbarHeight: () => {},
    initTheme: () => {},
    bindEvents: () => {},
    closeMobileRail: () => {},
    stopNapcatPolling: () => pollingEvents.push("stopNapcat"),
    stopChatPolling: () => pollingEvents.push("stopChat"),
    startChatPolling: () => pollingEvents.push("startChat"),
    stopStickerPolling: () => pollingEvents.push("stopSticker"),
    stopLogsPolling: () => pollingEvents.push("stopLogs"),
    startLogsPolling: () => pollingEvents.push("startLogs"),
    stopAllPolling: () => pollingEvents.push("stopAll"),
    closeChatMemberPopover: () => {
      popoverCloseCount++;
    },
    resetChatroomStateForModeSwitch: () => {
      replayResetCount++;
      ctx.state.chatActiveSessionKey = "";
      ctx.state.chatActiveSession = null;
    },
    syncChatReplayBannerDom: () => {},
    parseRawEditorJson: () => ({ ok: false }),
    clearLocalWidgetState: () => {},
    setRawError: () => {},
    recomputeDirty: () => {},
    renderSidebar: () => {},
    renderForm: () => {},
    reclampChatColumns: () => {},
    syncChatTypeTabsDom: () => {},
    appendReplayRunIdParam: (params) => {
      if (ctx.state.chatReplayRunId) {
        params.set("replay_run_id", ctx.state.chatReplayRunId);
      }
    },
    buildChatSessionsSignature: (list) => list.map((s) => s.session_key).join(","),
    clearChatUnreadNewPill: () => {},
    closeChatTraceDrawer: () => {},
    renderChatTopicBar: () => {},
    renderChatSessionList: () => {},
    renderActiveChatHeader: () => {},
    syncChatSessionsDryRunFlags: () => {},
    syncDryRunState: (dryRun, groups, overrides) => {
      ctx.state.dryRunLoaded = true;
      ctx.state.dryRun = Boolean(dryRun);
      ctx.state.dryRunGroups = groups || [];
      ctx.state.dryRunOverrides = overrides || {};
    },
    renderOverview: () => loaderCalls.push("renderOverview"),
    loadNapcatStatus: () => loaderCalls.push("loadNapcatStatus"),
    loadOverview: async () => {
      loaderCalls.push("loadOverview");
    },
    loadEvalReplayPage: async () => {
      loaderCalls.push("loadEvalReplayPage");
    },
    loadPersonas: async () => {
      loaderCalls.push("loadPersonas");
    },
    loadModelPresets: async () => {
      loaderCalls.push("loadModelPresets");
    },
    loadStickers: async () => {
      loaderCalls.push("loadStickers");
    },
    loadDiaries: async () => {
      loaderCalls.push("loadDiaries");
    },
    loadMemories: async () => {
      loaderCalls.push("loadMemories");
    },
    refreshActiveLogsView: async () => {
      loaderCalls.push("refreshActiveLogsView");
    },
    loadUsage: async () => {
      loaderCalls.push("loadUsage");
    },
    loadModelCallsPage: async () => {
      loaderCalls.push("loadModelCallsPage");
    },
    loadCharacterKb: async () => {
      loaderCalls.push("loadCharacterKb");
    },
    loadKbPage: async () => {
      loaderCalls.push("loadKbPage");
    },
    loadChatMessages: async () => {
      loaderCalls.push(`loadChatMessages:${ctx.state.chatActiveSessionKey}`);
    },
    loadChatBgCalls: async () => {
      loaderCalls.push("loadChatBgCalls");
    },
    selectChatTrace: async () => {},
    ensureSchemaAndConfigLoaded: async (args) => {
      loaderCalls.push(`ensureSchemaAndConfigLoaded:${Boolean(args?.force)}`);
      ctx.state.schemaConfigLoaded = true;
      ctx.state.schema = { properties: {} };
      ctx.state.draftConfig = {};
      return true;
    },
    getAuthToken: () => authToken,
    setAuthToken: (tok) => {
      authToken = tok || "";
    },
    openAuthModal: (msg) => {
      authModals.push(msg);
      authModalEl.classList.remove("hidden");
    },
    closeAuthModal: () => {
      authModalEl.classList.add("hidden");
    },
    showToast: (msg, kind) => {
      toasts.push({ msg, kind });
    },
    loadMeta: async () => {
      apiCalls.push("/api/meta");
      if (typeof opts.loadMeta === "function") {
        ctx.state.meta = await opts.loadMeta(authToken);
      } else {
        ctx.state.meta = opts.meta;
      }
    },
    apiFetch: async (url) => {
      apiCalls.push(url);
      if (typeof opts.apiFetch === "function") {
        return opts.apiFetch(url, authToken);
      }
      return { ok: true, status: 200, data: {} };
    },
  };

  vm.createContext(ctx);
  vm.runInContext(bundle, ctx);

  return {
    ctx,
    win,
    store,
    apiCalls,
    loaderCalls,
    historyOps,
    pageDomFrames,
    toasts,
    authModals,
    pollingEvents,
    getReplayResetCount: () => replayResetCount,
    getPopoverCloseCount: () => popoverCloseCount,
  };
}

(async () => {
  // 1. Direct landing on #chats:
  //    - first applyPageDom frame is "chats" (no flash of overview)
  //    - NO /api/overview request
  //    - /api/chats and /api/napcat/dry-run fired in parallel BEFORE /api/meta
  //    - restores stored sessionStorage session_key ("group:100102")
  //    - URL hash never contains session_key
  const hChats = createHarness({
    initialHash: "#chats",
    sessionStorage: { spectra_webui_chat_active_session: "group:100102" },
    meta: { auth_required: false, authenticated: true, config_corrupted: false },
    apiFetch: async (url) => {
      if (url.startsWith("/api/chats")) {
        return {
          ok: true,
          status: 200,
          data: {
            sessions: [
              { session_key: "group:100101", title: "Room A" },
              { session_key: "group:100102", title: "Room B" },
            ],
          },
        };
      }
      if (url === "/api/napcat/dry-run") {
        return {
          ok: true,
          status: 200,
          data: { dry_run: false, dry_run_groups: [], dry_run_overrides: {} },
        };
      }
      throw new Error("Unexpected apiFetch on #chats: " + url);
    },
  });
  await hChats.ctx.bootstrap();
  if (hChats.pageDomFrames[0] !== "chats") {
    throw new Error("T1 first frame must be chats, got " + hChats.pageDomFrames[0]);
  }
  if (hChats.apiCalls.includes("/api/overview")) {
    throw new Error("T1 must NOT request /api/overview on #chats");
  }
  const metaIdx = hChats.apiCalls.indexOf("/api/meta");
  const chatsIdx = hChats.apiCalls.findIndex((u) => u.startsWith("/api/chats"));
  const dryIdx = hChats.apiCalls.indexOf("/api/napcat/dry-run");
  if (!(chatsIdx >= 0 && dryIdx >= 0 && chatsIdx < metaIdx && dryIdx < metaIdx)) {
    throw new Error(
      "T1 must prefetch /api/chats and /api/napcat/dry-run in parallel: " +
      JSON.stringify(hChats.apiCalls)
    );
  }
  if (hChats.ctx.state.chatActiveSessionKey !== "group:100102") {
    throw new Error(
      "T1 must restore stored session group:100102, got " +
      hChats.ctx.state.chatActiveSessionKey
    );
  }
  if (!hChats.pollingEvents.includes("startChat")) {
    throw new Error("T1 must start chat polling after #chats bootstrap");
  }
  if (
    hChats.win.location.hash.includes("100102") ||
    hChats.win.location.hash.includes("group")
  ) {
    throw new Error("T1 privacy violation: session_key leaked to URL hash");
  }

  // 2. Stored session missing from server list -> graceful fallback to first session
  const hFallback = createHarness({
    initialHash: "#chats",
    sessionStorage: { spectra_webui_chat_active_session: "group:999999" },
    meta: { auth_required: false, authenticated: true, config_corrupted: false },
    apiFetch: async (url) => {
      if (url.startsWith("/api/chats")) {
        return {
          ok: true,
          status: 200,
          data: {
            sessions: [
              { session_key: "group:100101", title: "Room A" },
              { session_key: "group:100102", title: "Room B" },
            ],
          },
        };
      }
      return { ok: true, status: 200, data: { dry_run: false } };
    },
  });
  await hFallback.ctx.bootstrap();
  if (hFallback.ctx.state.chatActiveSessionKey !== "group:100101") {
    throw new Error("T2 must fallback to first session group:100101");
  }
  if (hFallback.store.get("spectra_webui_chat_active_session") !== "group:100101") {
    throw new Error("T2 selecting fallback live session should update sessionStorage");
  }

  // 3. Replay mode must NOT overwrite sessionStorage when selecting a session
  hFallback.ctx.state.chatReplayRunId = "run-42";
  hFallback.ctx.selectChatSession("group:100199");
  if (hFallback.store.get("spectra_webui_chat_active_session") !== "group:100101") {
    throw new Error("T3 replay mode must NOT overwrite sessionStorage");
  }

  // 4. popstate & hashchange leaving #chats clean polling, popover & chatReplayRunId
  //    and double-firing (popstate + hashchange) is strictly idempotent
  hFallback.historyOps.length = 0;
  hFallback.pollingEvents.length = 0;
  hFallback.loaderCalls.length = 0;
  hFallback.win.location.hash = "#usage";
  hFallback.ctx.handleHashChange();
  hFallback.ctx.handleHashChange();
  if (hFallback.ctx.state.activePage !== "usage") {
    throw new Error("T4 popstate/hashchange should switch to usage");
  }
  if (hFallback.historyOps.length !== 0) {
    throw new Error("T4 popstate/hashchange must not pushState");
  }
  if (!hFallback.pollingEvents.includes("stopChat")) {
    throw new Error("T4 leaving chats via popstate/hashchange must stopChatPolling");
  }
  if (hFallback.getPopoverCloseCount() < 1) {
    throw new Error("T4 leaving chats via popstate/hashchange must close popover");
  }
  if (
    hFallback.ctx.state.chatReplayRunId !== null ||
    hFallback.getReplayResetCount() < 1
  ) {
    throw new Error("T4 leaving chats must clear chatReplayRunId");
  }
  const usageLoads = hFallback.loaderCalls.filter((c) => c === "loadUsage").length;
  if (usageLoads !== 1) {
    throw new Error(
      "T4 double popstate+hashchange must loadUsage once, got " + usageLoads
    );
  }

  // 5. switchPage updates hash, deduplicates same page, supports replaceHash
  hFallback.historyOps.length = 0;
  hFallback.ctx.switchPage("personas");
  hFallback.ctx.switchPage("personas");
  hFallback.ctx.switchPage("logs", { replaceHash: true });
  if (
    JSON.stringify(hFallback.historyOps) !==
    JSON.stringify([
      { op: "push", url: "#personas" },
      { op: "replace", url: "#logs" },
    ])
  ) {
    throw new Error(
      "T5 switchPage historyOps mismatch: " + JSON.stringify(hFallback.historyOps)
    );
  }

  // 6. 401 on #chats: opens auth modal once, zero toasts, hashchange while open
  //    updates activePage/DOM only, and auth submit loads the target hash page!
  const hAuth = createHarness({
    initialHash: "#chats",
    submitToken: "fresh-token",
    loadMeta: async (tok) =>
      tok === "fresh-token"
        ? { auth_required: true, authenticated: true, config_corrupted: false }
        : { auth_required: true, authenticated: false },
    apiFetch: async (url, tok) => {
      if (tok !== "fresh-token") {
        return { ok: false, status: 401, data: { error: "Unauthorized" } };
      }
      if (url.startsWith("/api/chats")) {
        return {
          ok: true,
          status: 200,
          data: { sessions: [{ session_key: "group:100101" }] },
        };
      }
      return { ok: true, status: 200, data: { dry_run: false } };
    },
  });
  await hAuth.ctx.bootstrap();
  if (hAuth.authModals.length !== 1) {
    throw new Error(
      "T6 must open auth modal exactly once, got " + hAuth.authModals.length
    );
  }
  if (hAuth.toasts.length !== 0) {
    throw new Error(
      "T6 must not emit error toasts on 401 prefetch, got " +
      JSON.stringify(hAuth.toasts)
    );
  }
  if (hAuth.ctx.state.activePage !== "chats") {
    throw new Error("T6 must keep activePage=chats while waiting for login");
  }
  // While auth modal is open, hashchange to #usage must NOT trigger loadUsage
  hAuth.loaderCalls.length = 0;
  hAuth.win.location.hash = "#usage";
  hAuth.ctx.handleHashChange();
  if (hAuth.ctx.state.activePage !== "usage") {
    throw new Error("T6 hashchange while auth modal open must update activePage");
  }
  if (hAuth.loaderCalls.length !== 0) {
    throw new Error("T6 hashchange while auth modal open must NOT trigger API loaders");
  }
  // Switch back to #chats while modal open, then submit auth form -> loads chats
  hAuth.win.location.hash = "#chats";
  hAuth.ctx.handleHashChange();
  await hAuth.ctx.submitAuthForm({ preventDefault: () => {} });
  if (hAuth.ctx.isAuthModalOpen()) {
    throw new Error("T6 auth modal should close after successful login");
  }
  if (hAuth.ctx.state.chatActiveSessionKey !== "group:100101") {
    throw new Error("T6 post-login must load #chats and select session");
  }
  if (hAuth.apiCalls.includes("/api/overview")) {
    throw new Error("T6 post-login on #chats must NOT request /api/overview");
  }

  // 7. config_corrupted === true on #chats -> redirects to #settings via replaceState
  const hCorrupt = createHarness({
    initialHash: "#chats",
    meta: { auth_required: false, authenticated: true, config_corrupted: true },
    apiFetch: async () => ({ ok: true, status: 200, data: { sessions: [] } }),
  });
  await hCorrupt.ctx.bootstrap();
  if (hCorrupt.ctx.state.activePage !== "settings") {
    throw new Error("T7 config_corrupted must switch activePage to settings");
  }
  if (hCorrupt.win.location.hash !== "#settings") {
    throw new Error("T7 config_corrupted must replace hash with #settings");
  }
  if (!hCorrupt.historyOps.some((h) => h.op === "replace" && h.url === "#settings")) {
    throw new Error("T7 config_corrupted must use replaceState for #settings");
  }
  if (!hCorrupt.loaderCalls.includes("ensureSchemaAndConfigLoaded:true")) {
    throw new Error("T7 config_corrupted must force-load schema & config");
  }

  // 8. Invalid initial hash (#nonexistent) -> normalizes to #overview via replaceState,
  //    while empty hash ("") keeps URL clean without replaceState
  const hBadHash = createHarness({
    initialHash: "#nonexistent",
    meta: { auth_required: false, authenticated: true, config_corrupted: false },
    apiFetch: async (url) => {
      if (url === "/api/overview") {
        return { ok: true, status: 200, data: { dry_run: false } };
      }
      throw new Error("Unexpected url " + url);
    },
  });
  await hBadHash.ctx.bootstrap();
  if (hBadHash.win.location.hash !== "#overview") {
    throw new Error("T8 invalid initial hash must normalize to #overview");
  }
  if (!hBadHash.historyOps.some((h) => h.op === "replace" && h.url === "#overview")) {
    throw new Error("T8 invalid initial hash must use replaceState");
  }

  const hEmptyHash = createHarness({
    initialHash: "",
    meta: { auth_required: false, authenticated: true, config_corrupted: false },
    apiFetch: async () => ({ ok: true, status: 200, data: { dry_run: false } }),
  });
  await hEmptyHash.ctx.bootstrap();
  if (hEmptyHash.historyOps.length !== 0 || hEmptyHash.win.location.hash !== "") {
    throw new Error("T8 empty hash must stay clean without polluting address bar");
  }

  // 9. Direct landing on all other non-overview pages (no /api/overview fired)
  const pageToLoader = [
    ["eval-replay", "loadEvalReplayPage"],
    ["personas", "loadPersonas"],
    ["model-presets", "loadModelPresets"],
    ["stickers", "loadStickers"],
    ["diaries", "loadDiaries"],
    ["memories", "loadMemories"],
    ["character-kb", "loadCharacterKb"],
    ["kb", "loadKbPage"],
    ["logs", "refreshActiveLogsView"],
    ["usage", "loadUsage"],
    ["model-calls", "loadModelCallsPage"],
    ["settings", "ensureSchemaAndConfigLoaded:false"],
  ];
  for (const [page, expectedLoader] of pageToLoader) {
    const h = createHarness({
      initialHash: `#${page}`,
      logsAutoRefresh: true,
      meta: { auth_required: false, authenticated: true, config_corrupted: false },
    });
    await h.ctx.bootstrap();
    if (h.pageDomFrames[0] !== page) {
      throw new Error(`T9 #${page} first frame mismatch: ${h.pageDomFrames[0]}`);
    }
    if (h.apiCalls.includes("/api/overview")) {
      throw new Error(`T9 #${page} must NOT request /api/overview`);
    }
    if (!h.loaderCalls.includes(expectedLoader)) {
      throw new Error(
        `T9 #${page} expected ${expectedLoader}, got ${JSON.stringify(h.loaderCalls)}`
      );
    }
    if (page === "logs" && !h.pollingEvents.includes("startLogs")) {
      throw new Error("T9 #logs with logsAutoRefresh must startLogsPolling");
    }
  }

  console.log("ALL_PR105_RUNTIME_SCENARIOS_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        [shutil.which("node") or "node", "-e", script, str(_WEBUI_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Node PR #105 runtime test failed:\n{proc.stdout}\n{proc.stderr}"
    )
    assert "ALL_PR105_RUNTIME_SCENARIOS_OK" in proc.stdout
