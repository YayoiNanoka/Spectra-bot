"""Tests for PR #111: WebUI group profile nickname & avatar display in memories."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from spectra.config import AppConfig, MemoryConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.memory import MemoryStore
from spectra.messages import MessageStore
from spectra.webui import create_webui_app

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WEBUI_JS = _REPO_ROOT / "spectra" / "static" / "webui.js"
_WEBUI_CSS = _REPO_ROOT / "spectra" / "static" / "webui.css"


class _AsyncStubAdapter:
    """Stub adapter with async get_group_name (including an error case)."""

    def __init__(
        self,
        names: dict[str, str],
        *,
        fail_gids: set[str] | None = None,
    ) -> None:
        self._names = dict(names)
        self._fail_gids = set(fail_gids or ())

    async def get_group_name(self, group_id: str) -> str:
        if group_id in self._fail_gids:
            raise RuntimeError("simulated NapCat timeout")
        return self._names.get(group_id, "")


class _SyncStubAdapter:
    """Stub adapter with synchronous get_group_name."""

    def __init__(self, names: dict[str, str]) -> None:
        self._names = dict(names)

    def get_group_name(self, group_id: str) -> str:
        return self._names.get(group_id, "")


async def _seed_stores(
    tmp_path: Path,
    *,
    db_path: Path | None = None,
) -> tuple[Database, MemoryStore, MessageStore, Path]:
    db = Database(db_path or (tmp_path / "spectra.db"))
    await db.connect()
    try:
        mem_store = MemoryStore(db, MemoryConfig())
        await mem_store.init()
        msg_store = MessageStore(db)
        await msg_store.init()
        cfg_path = tmp_path / "config.json"
        save_config(AppConfig(), cfg_path)
    except Exception:
        await db.close()
        raise
    return db, mem_store, msg_store, cfg_path


async def test_api_memories_and_group_profile_resolve_names_live_async(
    tmp_path: Path,
) -> None:
    db, mem_store, msg_store, cfg_path = await _seed_stores(tmp_path)
    try:
        # 100101: has profile + message
        await mem_store.upsert_group_profile_summary(
            "100101",
            summary="【群定位与氛围】活跃的技术测试交流群。",
            last_source_msg_id=1,
            now=2000,
        )
        await msg_store.append_message(
            group_id="100101",
            user_id="200101",
            sender_name="测试成员甲",
            role="user",
            content="大家好",
            created_at=2100,
        )
        # 100102: messages-only group (no profile), adapter raises error
        await msg_store.append_message(
            group_id="100102",
            user_id="200102",
            sender_name="测试成员乙",
            role="user",
            content="新群报道",
            created_at=2200,
        )
        # 100103: appears in memory item source_group_id
        await mem_store.add_memory(
            kind="fact",
            content="测试交流群C每周五晚上例会。",
            visibility="public",
            source_group_id="100103",
            now=2300,
        )
        # 100104: appears in group jargon
        await mem_store.upsert_jargon(
            "100104",
            "测试黑话",
            "示例含义",
            now=2400,
        )

        adapter = _AsyncStubAdapter(
            {
                "100101": "测试交流群A",
                "100103": "测试交流群C",
                "100104": "测试黑话群D",
                "100105": "筛选目标群E",
            },
            fail_gids={"100102"},
        )
        app = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            memory_store=mem_store,
            message_store=msg_store,
            adapter=adapter,  # type: ignore[arg-type]
        )
        async with app.test_app() as test_app:
            client = test_app.test_client()

            resp = await client.get("/api/memories")
            assert resp.status_code == 200
            data: dict[str, Any] = await resp.get_json()

            # Top-level group_names keeps only non-empty resolved names
            assert data["group_names"] == {
                "100101": "测试交流群A",
                "100103": "测试交流群C",
                "100104": "测试黑话群D",
            }
            assert "100102" not in data["group_names"]

            avail_map = {g["group_id"]: g for g in data["available_groups"]}
            assert avail_map["100101"]["group_name"] == "测试交流群A"
            assert avail_map["100102"]["group_name"] == ""

            groups_map = {g["group_id"]: g for g in data["groups"]}
            assert groups_map["100101"]["group_name"] == "测试交流群A"

            # Querying a filtered group_id that has no rows still resolves its name
            resp_filtered = await client.get("/api/memories?group_id=100105")
            assert resp_filtered.status_code == 200
            data_filtered: dict[str, Any] = await resp_filtered.get_json()
            assert data_filtered["group_names"]["100105"] == "筛选目标群E"

            # /api/profiles/group/<gid> returns group_name & gracefully degrades
            resp_prof = await client.get("/api/profiles/group/100101")
            assert resp_prof.status_code == 200
            prof_data: dict[str, Any] = await resp_prof.get_json()
            assert prof_data["group_name"] == "测试交流群A"

            resp_fail = await client.get("/api/profiles/group/100102")
            assert resp_fail.status_code == 200
            fail_data: dict[str, Any] = await resp_fail.get_json()
            assert fail_data["group_name"] == ""
    finally:
        await db.close()


async def test_api_memories_and_group_profile_resolve_names_sync_adapter(
    tmp_path: Path,
) -> None:
    db, mem_store, msg_store, cfg_path = await _seed_stores(tmp_path)
    try:
        await mem_store.upsert_group_profile_summary(
            "100201",
            summary="【群定位与氛围】同步适配器测试群。",
            last_source_msg_id=1,
            now=3000,
        )
        adapter = _SyncStubAdapter({"100201": "同步测试群"})
        app = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            memory_store=mem_store,
            message_store=msg_store,
            adapter=adapter,  # type: ignore[arg-type]
        )
        async with app.test_app() as test_app:
            client = test_app.test_client()
            resp = await client.get("/api/memories")
            assert resp.status_code == 200
            data: dict[str, Any] = await resp.get_json()
            assert data["group_names"] == {"100201": "同步测试群"}
            assert data["groups"][0]["group_name"] == "同步测试群"

            resp_prof = await client.get("/api/profiles/group/100201")
            assert resp_prof.status_code == 200
            prof_data: dict[str, Any] = await resp_prof.get_json()
            assert prof_data["group_name"] == "同步测试群"
    finally:
        await db.close()


async def test_api_memories_and_group_profile_resolve_names_replay_mode(
    tmp_path: Path,
) -> None:
    eval_dir = tmp_path / "eval_data"
    run_id = "run_pr111_test"
    run_dir = eval_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    replay_db_path = run_dir / "replay.db"

    # Seed replay.db with group profile + messages, then close before read-only open
    replay_db, mem_store, msg_store, cfg_path = await _seed_stores(
        tmp_path, db_path=replay_db_path
    )
    try:
        await mem_store.upsert_group_profile_summary(
            "100301",
            summary="【群定位与氛围】回放模式测试群。",
            last_source_msg_id=1,
            now=4000,
        )
        await msg_store.append_message(
            group_id="100301",
            user_id="200301",
            sender_name="回放用户",
            role="user",
            content="回放消息",
            created_at=4100,
        )
    finally:
        await replay_db.close()

    meta = {
        "run_id": run_id,
        "status": "completed",
        "groups": {"100301": "回放测试交流群"},
    }
    (run_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )

    # Even if live adapter has different names, replay mode must use replay group_names
    live_adapter = _AsyncStubAdapter({"100301": "不应使用的实盘群名"})
    app = create_webui_app(
        WebUIConfig(),
        config_path=cfg_path,
        adapter=live_adapter,  # type: ignore[arg-type]
        eval_dir=eval_dir,
    )
    async with app.test_app() as test_app:
        client = test_app.test_client()

        resp = await client.get(f"/api/memories?run_id={run_id}")
        assert resp.status_code == 200
        data: dict[str, Any] = await resp.get_json()
        assert data["read_only"] is True
        assert data["group_names"] == {"100301": "回放测试交流群"}
        assert data["available_groups"][0]["group_name"] == "回放测试交流群"
        assert data["groups"][0]["group_name"] == "回放测试交流群"

        resp_prof = await client.get(f"/api/profiles/group/100301?run_id={run_id}")
        assert resp_prof.status_code == 200
        prof_data: dict[str, Any] = await resp_prof.get_json()
        assert prof_data["read_only"] is True
        assert prof_data["group_name"] == "回放测试交流群"


def test_webui_static_contract_group_profile_name_avatar() -> None:
    js_text = _WEBUI_JS.read_text(encoding="utf-8")
    css_text = _WEBUI_CSS.read_text(encoding="utf-8")

    assert "innerHTML" not in js_text
    assert ".memory-group-identity" in css_text
    assert ".memory-group-avatar" in css_text
    assert ".memory-group-pill-avatar" in css_text

    node_bin = shutil.which("node")
    if node_bin is not None:
        proc = subprocess.run(
            [node_bin, "--check", str(_WEBUI_JS)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_webui_js_memories_direct_landing_group_name_and_avatar_runtime() -> None:
    """Node ESM runtime test verifying #memories direct landing without chatSessions."""
    script = r"""
import fs from "node:fs";
import vm from "node:vm";

const src = fs.readFileSync(process.argv[1], "utf8");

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

const bundle = [
  extractFn("syncSelectOptions"),
  extractFn("normalizeKnownGroupName"),
  extractFn("getKnownGroupDisplayName"),
  extractFn("formatMemoryGroupOptionLabel"),
  extractFn("makeMemoryGroupBadge"),
  extractFn("buildMemoryGroupIdentity"),
  extractFn("renderMemoryGroupPills"),
  extractFn("renderMemories"),
  extractFn("loadMemories"),
  extractFn("renderChatGroupProfileDrawer"),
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
    toArray: () => Array.from(set),
  };
}

function makeEl(tag) {
  const el = {
    tagName: String(tag || "div").toUpperCase(),
    _className: "",
    classList: makeClassList(),
    dataset: {},
    attributes: {},
    children: [],
    _textContent: "",
    value: "",
    title: "",
    alt: "",
    src: "",
    type: "",
    checked: false,
    listeners: {},
    get className() {
      return this._className;
    },
    set className(val) {
      this._className = String(val || "");
      this.classList = makeClassList(this._className.split(/\s+/).filter(Boolean));
    },
    get textContent() {
      return this._textContent;
    },
    set textContent(val) {
      this._textContent = String(val ?? "");
      if (this._textContent === "") this.children = [];
    },
    get options() {
      return this.children.filter((c) => c.tagName === "OPTION");
    },
    appendChild(child) {
      if (child && child.tagName === "#FRAGMENT") {
        for (const c of child.children) this.children.push(c);
        child.children = [];
      } else if (child) {
        this.children.push(child);
      }
      return child;
    },
    append(...nodes) {
      for (const n of nodes) this.appendChild(n);
    },
    setAttribute(k, v) {
      this.attributes[k] = String(v);
    },
    addEventListener(ev, fn) {
      (this.listeners[ev] ||= []).push(fn);
    },
  };
  return el;
}

function collectNodes(root, pred, out = []) {
  if (!root) return out;
  if (pred(root)) out.push(root);
  for (const ch of root.children || []) collectNodes(ch, pred, out);
  return out;
}

const avatarCalls = [];
const state = {
  chatSessions: [], // Direct landing on #memories: chatSessions not loaded!
  memoriesData: null,
  memoriesSubTab: "groups",
  memoriesReqSeq: 0,
  memoriesGroupOnlyProfiled: false,
  memoriesGroupOnlyRel: false,
  chatReplayRunId: "",
};

const els = {
  memoryStatusFilter: makeEl("select"),
  memoryKindFilter: makeEl("select"),
  memoryGroupFilter: makeEl("select"),
  memoryUserFilter: makeEl("select"),
  memoryQueryFilter: makeEl("input"),
  memoryGroupPills: makeEl("div"),
  memoryCountBadge: makeEl("span"),
  memoriesTabItems: makeEl("button"),
  memoriesTabGroups: makeEl("button"),
  memoriesTabJargon: makeEl("button"),
  memoriesTabUsers: makeEl("button"),
  memoriesList: makeEl("div"),
  chatDrawerBody: makeEl("div"),
  chatDrawerMeta: makeEl("div"),
};
els.memoryStatusFilter.value = "active";

const mockMemoriesPayload = {
  enabled: true,
  affinity_config: { enabled: true, min_score: 0, max_score: 120, default_score: 50 },
  group_names: {
    "100101": "测试交流群A",
    "100102": "未画像群B",
    "100103": "黑话测试群C",
  },
  available_groups: [
    { group_id: "100101", group_name: "测试交流群A", msg_count: 12, has_profile: true },
    { group_id: "100102", group_name: "未画像群B", msg_count: 3, has_profile: false },
    { group_id: "100199", group_name: "", msg_count: 1, has_profile: false },
  ],
  groups: [
    {
      group_id: "100101",
      group_name: "测试交流群A",
      summary: "【群定位与氛围】活跃技术群。",
      updated_at: 1700000000,
    },
    {
      group_id: "100199",
      group_name: "",
      summary: "【群定位与氛围】无群名兜底群。",
      updated_at: 1700000100,
    },
  ],
  items: [
    {
      id: 1,
      kind: "group_fact",
      visibility: "public",
      status: "active",
      source_group_id: "100101",
      content: "周五例会",
      confidence: 0.9,
      evidence_count: 2,
      has_embedding: true,
      updated_at: 1700000000,
    },
    {
      id: 2,
      kind: "group_fact",
      visibility: "public",
      status: "active",
      source_group_id: "100199",
      content: "未知群名条目",
      confidence: 0.8,
      evidence_count: 1,
      has_embedding: false,
      updated_at: 1700000000,
    },
  ],
  jargon: [
    {
      group_id: "100103",
      term: "测试黑话",
      meaning: "测试解释",
      confidence: 0.85,
      evidence_count: 3,
      updated_at: 1700000000,
    },
    {
      group_id: "100199",
      term: "兜底黑话",
      meaning: "兜底解释",
      confidence: 0.7,
      evidence_count: 1,
      updated_at: 1700000000,
    },
  ],
  users: [],
  counts: { active_items: 2, groups_count: 2, jargon_count: 2, users_count: 0 },
  filter_options: { group_ids: ["100101", "100102", "100199"], user_ids: [] },
};

const ctx = {
  state,
  els,
  URLSearchParams,
  MEMORY_KIND_META: { group_fact: { label: "群事实", cls: "persona-badge" } },
  MEMORY_VIS_META: { public: { label: "公开", cls: "pill" } },
  document: {
    createElement: (tag) => makeEl(tag),
    createDocumentFragment: () => makeEl("#FRAGMENT"),
  },
  applyMemoriesSubTabDom: () => {},
  formatBindingTimestamp: (ts) => `ts:${ts}`,
  makeDiaryBadge: (text, cls) => {
    const span = makeEl("span");
    span.className = cls || "pill";
    span.textContent = text;
    return span;
  },
  makeChatBadge: (text, cls) => {
    const span = makeEl("span");
    span.className = cls || "badge";
    span.textContent = text;
    return span;
  },
  makeProfileField: (label, val) => {
    const div = makeEl("div");
    div.textContent = `${label}:${val || ""}`;
    return div;
  },
  renderStructuredProfile: (box, text) => {
    box.textContent = text;
  },
  hasRelationshipSlot: () => false,
  buildMemoryUserCard: () => makeEl("article"),
  bindAvatarImgSrc: (imgEl, kind, targetId) => {
    avatarCalls.push({ className: imgEl.className, kind, targetId });
    imgEl.src = `/api/avatar/${kind}/${targetId}`;
  },
  apiFetch: async () => ({ ok: true, status: 200, data: mockMemoriesPayload }),
  openAuthModal: () => {},
  showToast: () => {},
  jumpToMemories: () => {},
};

vm.runInNewContext(bundle, ctx);

(async () => {
  // 1. Direct landing on #memories (state.chatSessions is empty!)
  await ctx.loadMemories();

  // Check getKnownGroupDisplayName resolves from memoriesData without chatSessions
  if (ctx.getKnownGroupDisplayName("100101") !== "测试交流群A") {
    throw new Error("getKnownGroupDisplayName(100101) failed");
  }
  if (ctx.getKnownGroupDisplayName("100199") !== "") {
    throw new Error("getKnownGroupDisplayName(100199) should be empty");
  }

  // Check dropdown options show `${groupName} (${gid})` or fallback `群 ${gid}`
  const optLabels = els.memoryGroupFilter.options.map((o) => [o.value, o.textContent]);
  const expectedOpts = [
    ["", "全部群聊"],
    ["100101", "测试交流群A (100101)"],
    ["100102", "未画像群B (100102)"],
    ["100199", "群 100199"],
  ];
  if (JSON.stringify(optLabels) !== JSON.stringify(expectedOpts)) {
    throw new Error("memoryGroupFilter options mismatch: " + JSON.stringify(optLabels));
  }

  // Check group pills: avatar + nickname + hover title
  const pills = els.memoryGroupPills.children;
  if (pills.length !== 4) {
    throw new Error(`Expected 4 pills (全部 + 3 groups), got ${pills.length}`);
  }
  const pillA = pills[1];
  const pillAAvatars = collectNodes(
    pillA,
    (n) => n.tagName === "IMG" && n.classList.contains("memory-group-pill-avatar")
  );
  if (pillAAvatars.length !== 1 || pillAAvatars[0].src !== "/api/avatar/group/100101") {
    throw new Error("Pill A missing group avatar");
  }
  if (pillA.title !== "测试交流群A (100101)") {
    throw new Error("Pill A title mismatch: " + pillA.title);
  }
  const pillATexts = collectNodes(pillA, (n) => n.tagName === "SPAN").map(
    (s) => s.textContent
  );
  if (!pillATexts.includes("测试交流群A")) {
    throw new Error("Pill A label should show nickname: " + JSON.stringify(pillATexts));
  }

  const pillFallback = pills[3];
  if (pillFallback.title !== "群 100199") {
    throw new Error("Fallback pill title mismatch: " + pillFallback.title);
  }

  // Check group profile cards: identity + avatar + bold name + mono gid pill
  const groupCards = els.memoriesList.children;
  if (groupCards.length !== 2) {
    throw new Error(`Expected 2 group cards, got ${groupCards.length}`);
  }
  const cardA = groupCards[0];
  const cardAId = collectNodes(cardA, (n) =>
    n.classList.contains("memory-group-identity")
  );
  const cardAAvatar = collectNodes(
    cardA,
    (n) => n.tagName === "IMG" && n.classList.contains("memory-group-avatar")
  );
  const cardAStrong = collectNodes(cardA, (n) => n.tagName === "STRONG");
  const cardAPills = collectNodes(
    cardA,
    (n) => n.classList.contains("pill") && n.classList.contains("mono")
  );
  if (
    cardAId.length !== 1 ||
    cardAAvatar.length !== 1 ||
    cardAAvatar[0].src !== "/api/avatar/group/100101"
  ) {
    throw new Error("Group card A missing identity/avatar");
  }
  if (cardAStrong[0].textContent !== "测试交流群A") {
    throw new Error("Group card A title mismatch: " + cardAStrong[0].textContent);
  }
  if (!cardAPills.some((p) => p.textContent === "100101")) {
    throw new Error("Group card A missing mono group_id pill");
  }

  const cardFallback = groupCards[1];
  const cardFallbackStrong = collectNodes(cardFallback, (n) => n.tagName === "STRONG");
  if (cardFallbackStrong[0].textContent !== "群聊 100199") {
    throw new Error(
      "Fallback group card title mismatch: " + cardFallbackStrong[0].textContent
    );
  }

  // 2. Placeholder card for selected unprofiled group 100102
  state.memoriesData = { ...mockMemoriesPayload, groups: [] };
  els.memoryGroupFilter.value = "100102";
  ctx.renderMemories();
  const placeholderCard = els.memoriesList.children[0];
  const phAvatars = collectNodes(
    placeholderCard,
    (n) => n.tagName === "IMG" && n.classList.contains("memory-group-avatar")
  );
  const phStrong = collectNodes(placeholderCard, (n) => n.tagName === "STRONG");
  if (phAvatars.length !== 1 || phAvatars[0].src !== "/api/avatar/group/100102") {
    throw new Error("Placeholder card missing group avatar");
  }
  if (phStrong[0].textContent !== "未画像群B") {
    throw new Error("Placeholder card title mismatch: " + phStrong[0].textContent);
  }

  // 3. Long-term memory items tab: group badge shows group name + title `群 ${gid}`
  state.memoriesData = mockMemoriesPayload;
  els.memoryGroupFilter.value = "";
  state.memoriesSubTab = "items";
  ctx.renderMemories();
  const item0Badges = collectNodes(
    els.memoriesList.children[0],
    (n) => n.tagName === "SPAN"
  );
  const namedItemBadge = item0Badges.find((b) => b.textContent === "测试交流群A");
  if (!namedItemBadge || namedItemBadge.title !== "群 100101") {
    throw new Error("Item group badge should display nickname with title 群 100101");
  }
  const item1Badges = collectNodes(
    els.memoriesList.children[1],
    (n) => n.tagName === "SPAN"
  );
  if (
    !item1Badges.some((b) => b.textContent === "群 100199" && b.title === "群 100199")
  ) {
    throw new Error("Fallback item group badge mismatch");
  }

  // 4. Jargon tab: group badge shows group name + title `群 ${gid}`
  state.memoriesSubTab = "jargon";
  ctx.renderMemories();
  const jargon0Badges = collectNodes(
    els.memoriesList.children[0],
    (n) => n.tagName === "SPAN"
  );
  const namedJargonBadge = jargon0Badges.find((b) => b.textContent === "黑话测试群C");
  if (!namedJargonBadge || namedJargonBadge.title !== "群 100103") {
    throw new Error("Jargon group badge should display nickname with title 群 100103");
  }
  const jargon1Badges = collectNodes(
    els.memoriesList.children[1],
    (n) => n.tagName === "SPAN"
  );
  if (
    !jargon1Badges.some((b) => b.textContent === "群 100199" && b.title === "群 100199")
  ) {
    throw new Error("Fallback jargon group badge mismatch");
  }

  // 5. Chatroom group profile drawer prefers API group_name over stale display_name
  ctx.renderChatGroupProfileDrawer(
    {
      group_id: "100101",
      group_name: "接口最新群昵称",
      profile: { summary: "【群定位与氛围】测试", updated_at: 1700000000 },
      member_total: 5,
      profiled_member_count: 2,
    },
    { group_id: "100101", display_name: "群 100101" }
  );
  const drawerNames = collectNodes(els.chatDrawerBody, (n) =>
    n.classList.contains("chat-profile-drawer-name")
  );
  const drawerSubs = collectNodes(els.chatDrawerBody, (n) =>
    n.classList.contains("chat-profile-drawer-sub")
  );
  const drawerAvatars = collectNodes(
    els.chatDrawerBody,
    (n) => n.tagName === "IMG" && n.classList.contains("chat-profile-drawer-avatar")
  );
  if (drawerNames[0]?.textContent !== "接口最新群昵称") {
    throw new Error(
      "Drawer should prefer API group_name: " + drawerNames[0]?.textContent
    );
  }
  if (!drawerSubs[0]?.textContent.includes("100101")) {
    throw new Error("Drawer sub should include group_id");
  }
  if (
    drawerAvatars.length !== 1 ||
    drawerAvatars[0].src !== "/api/avatar/group/100101"
  ) {
    throw new Error("Drawer avatar not bound properly");
  }

  // Verify bindAvatarImgSrc was called for group avatars
  const hasCardAvatar = avatarCalls.some(
    (c) =>
      c.kind === "group" &&
      c.targetId === "100101" &&
      c.className === "memory-group-avatar"
  );
  if (!hasCardAvatar) {
    throw new Error("bindAvatarImgSrc not invoked for memory-group-avatar");
  }
  const hasPillAvatar = avatarCalls.some(
    (c) =>
      c.kind === "group" &&
      c.targetId === "100101" &&
      c.className === "memory-group-pill-avatar"
  );
  if (!hasPillAvatar) {
    throw new Error("bindAvatarImgSrc not invoked for memory-group-pill-avatar");
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script, str(_WEBUI_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Node ESM runtime test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
