"""PR #131: Stickers UI polish — layout width, collapsible import drawer,
compact copilot chrome + themed scrollbars + pure-DOM light markdown,
hot stickers toolbar + 36/batch pagination, and dense card/batch UX.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "spectra" / "static"
WEBUI_HTML = STATIC_DIR / "webui.html"
WEBUI_CSS = STATIC_DIR / "webui.css"
WEBUI_JS = STATIC_DIR / "webui.js"


def _css_block(css_text: str, selector: str) -> str:
    pattern = re.compile(rf"{re.escape(selector)}\s*\{{([^}}]*)\}}", re.MULTILINE)
    m = pattern.search(css_text)
    assert m is not None, f"CSS block not found for selector: {selector}"
    return m.group(1)


def test_pr131_css_layout_and_theme_contracts() -> None:
    css_text = WEBUI_CSS.read_text(encoding="utf-8")

    # 1. Relaxed #stickers-view width & compact copilot column (380-400px)
    stickers_view_block = _css_block(css_text, "#stickers-view")
    assert "max-width: none;" in stickers_view_block
    assert "width: 100%;" in stickers_view_block

    workspace_block = _css_block(css_text, ".sticker-workspace")
    m_var = re.search(r"--sticker-copilot-w:\s*(\d+)px;", workspace_block)
    assert m_var is not None, workspace_block
    copilot_w = int(m_var.group(1))
    assert 380 <= copilot_w <= 400, f"Expected copilot width 380..400, got {copilot_w}"
    assert (
        "grid-template-columns: minmax(0, 1fr) 16px var(--sticker-copilot-w);"
        in workspace_block
    )

    # 2. Subtabs fit-content instead of stretching full width
    subtabs_block = _css_block(css_text, ".sticker-subtabs")
    assert "align-self: flex-start;" in subtabs_block
    assert "width: fit-content;" in subtabs_block

    # 3. Copilot adaptive height, custom pill switch, and themed thin scrollbars
    copilot_panel_block = _css_block(css_text, ".sticker-copilot-panel")
    assert "calc(100vh - 104px)" in copilot_panel_block
    assert "min-height: 420px;" in copilot_panel_block

    assert ".sticker-switch-track {" in css_text
    assert ".sticker-switch-input:checked + .sticker-switch-track {" in css_text

    assert "scrollbar-width: thin;" in css_text
    assert "scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);" in css_text
    assert ".sticker-copilot-messages::-webkit-scrollbar" in css_text
    assert ".sticker-copilot-input::-webkit-scrollbar" in css_text

    # 4. Hot toolbar sort select does not stretch full width
    hot_sort_block = _css_block(css_text, ".sticker-hot-sort-select")
    assert "width: auto;" in hot_sort_block
    assert "flex: 0 0 auto;" in hot_sort_block
    assert "max-width: 155px;" in hot_sort_block

    # 5. Subtle visible select ring + compact card thumb preserving object-fit: contain
    select_btn_block = _css_block(css_text, ".sticker-select-btn")
    assert "opacity: 0.42;" in select_btn_block

    thumb_wrap_block = _css_block(css_text, ".sticker-thumb-wrap")
    assert "height: 158px;" in thumb_wrap_block
    thumb_block = _css_block(css_text, ".sticker-thumb")
    assert "object-fit: contain;" in thumb_block


def test_pr131_html_and_js_structural_contracts() -> None:
    html_text = WEBUI_HTML.read_text(encoding="utf-8")
    js_text = WEBUI_JS.read_text(encoding="utf-8")

    # Zero innerHTML anywhere in webui.js
    assert "innerHTML" not in js_text

    # Collapsible import drawer default hidden, preserving all original IDs
    assert 'id="btn-sticker-import-toggle"' in html_text
    assert 'aria-expanded="false"' in html_text
    assert 'aria-controls="sticker-import-drawer"' in html_text
    assert (
        'id="sticker-import-drawer" class="sticker-import-drawer hidden"' in html_text
    )
    for orig_id in (
        'id="sticker-pack-dir"',
        'id="btn-sticker-import"',
        'id="btn-sticker-sync-qq"',
        'id="sticker-import-progress"',
        'id="sticker-import-bar"',
    ):
        assert orig_id in html_text

    # Copilot header removed, controls compressed to 2 rows with original IDs preserved
    assert "sticker-copilot-header" not in html_text
    for copilot_id in (
        'id="sticker-copilot-panel"',
        'id="sticker-copilot-session-select"',
        'id="sticker-copilot-new-btn"',
        'id="sticker-copilot-delete-btn"',
        'id="sticker-copilot-close"',
        'id="sticker-copilot-model-select"',
        'id="sticker-copilot-auto-apply"',
    ):
        assert copilot_id in html_text

    # Hot stickers load-more wrapper & button
    assert 'id="sticker-hot-load-more-wrap"' in html_text
    assert 'id="btn-sticker-hot-load-more"' in html_text

    # No duplicate "退出多选": btnStickerBatchMode hides when batch bar is shown
    sync_fn_start = js_text.index("function syncStickerBatchBarDom()")
    sync_fn_body = js_text[sync_fn_start : sync_fn_start + 1200]
    assert 'els.btnStickerBatchMode.textContent = "批量管理";' in sync_fn_body
    assert (
        'els.btnStickerBatchMode.classList.toggle("hidden", showBatchBar);'
        in sync_fn_body
    )
    assert "退出多选" not in sync_fn_body


def test_pr131_node_pure_dom_markdown_and_hot_pagination() -> None:
    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required"

    chk = subprocess.run(
        [node_bin, "--check", str(WEBUI_JS)],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert chk.returncode == 0, chk.stderr

    esm_script = f"""
import assert from "node:assert/strict";
import {{
  STICKER_HOT_RENDER_BATCH_SIZE,
  computeHotStickerBatchSlice,
  renderCopilotMarkdownContent,
}} from {json.dumps(WEBUI_JS.as_uri())};

// Minimal pure-DOM mock for Node testing (zero innerHTML)
function makeFakeDoc() {{
  class FakeNode {{
    constructor(nodeType, tagOrText) {{
      this.nodeType = nodeType;
      this.tagName = nodeType === 1 ? tagOrText.toUpperCase() : null;
      this.children = [];
      this._text = nodeType === 3 ? String(tagOrText) : "";
      this.className = "";
      this.dataset = {{}};
      this.listeners = {{}};
      this.ownerDocument = doc;
    }}
    appendChild(child) {{
      this.children.push(child);
      return child;
    }}
    addEventListener(ev, fn) {{
      this.listeners[ev] = this.listeners[ev] || [];
      this.listeners[ev].push(fn);
    }}
    click() {{
      for (const fn of this.listeners.click || []) fn();
    }}
    get textContent() {{
      if (this.nodeType === 3) return this._text;
      if (this.children.length === 0) return this._text;
      return this.children.map((c) => c.textContent).join("");
    }}
    set textContent(v) {{
      this.children = [];
      this._text = String(v ?? "");
    }}
  }}
  const doc = {{
    createElement(tag) {{
      return new FakeNode(1, tag);
    }},
    createTextNode(text) {{
      return new FakeNode(3, text);
    }},
  }};
  return doc;
}}

function walkElements(node, out = []) {{
  if (node.nodeType === 1) out.push(node);
  for (const ch of node.children || []) walkElements(ch, out);
  return out;
}}

// 1) Pure-DOM Light Markdown: headings, lists, bold, inline code, #123 refs
const doc = makeFakeDoc();
const root = doc.createElement("div");
const clicked = [];
const sampleMd = [
  "## 盘点结果",
  "### 待核实清单",
  "- **#12 蓝胖鱼**：建议修改 `category` 为 `meme`",
  "- 普通项引用 #456 与 `literal #789`",
  "",
  "1. 第一步核实 #99",
  "2. 第二步保留原图",
  "",
  "总结：**已完成**，请检查 #12。",
].join("\\n");

renderCopilotMarkdownContent(sampleMd, root, {{
  onRefClick: (id) => clicked.push(id),
  doc,
}});

const allEls = walkElements(root);
assert.equal(allEls.filter((e) => e.tagName === "H4").length, 1);
assert.equal(allEls.filter((e) => e.tagName === "H5").length, 1);
assert.equal(allEls.filter((e) => e.tagName === "UL").length, 1);
assert.equal(allEls.filter((e) => e.tagName === "OL").length, 1);
assert.equal(allEls.filter((e) => e.tagName === "LI").length, 4);
assert.equal(allEls.filter((e) => e.tagName === "STRONG").length, 2);
assert.equal(allEls.filter((e) => e.tagName === "CODE").length, 3);

// #789 inside backticks must stay literal code, NOT become a button
const refBtns = allEls.filter(
  (e) => e.tagName === "BUTTON" && e.className.includes("sticker-ref-link")
);
assert.deepEqual(
  refBtns.map((b) => b.dataset.stickerId),
  ["12", "456", "99", "12"]
);
refBtns[0].click();
refBtns[1].click();
assert.deepEqual(clicked, [12, 456]);

// 2) XSS safety: raw HTML tags must NEVER become DOM elements
const xssRoot = doc.createElement("div");
const xssPayload =
  '测试 <script>alert(1)</script> 和 ' +
  '**<img src=x onerror=alert(2)>** 与 `<svg onload=alert(3)>` #88';
renderCopilotMarkdownContent(xssPayload, xssRoot, {{ doc }});
const xssEls = walkElements(xssRoot);
const forbiddenTags = new Set(["SCRIPT", "IMG", "SVG", "IFRAME", "A"]);
for (const el of xssEls) {{
  assert.equal(
    forbiddenTags.has(el.tagName),
    false,
    `Forbidden tag created: ${{el.tagName}}`
  );
}}
assert.ok(xssRoot.textContent.includes("<script>alert(1)</script>"));
assert.ok(xssRoot.textContent.includes("<img src=x onerror=alert(2)>"));

// 3) Hot stickers 36/batch pagination helper
assert.equal(STICKER_HOT_RENDER_BATCH_SIZE, 36);

const s0 = computeHotStickerBatchSlice(99, 0);
assert.equal(s0.nextEnd, 36);
assert.equal(s0.remaining, 99);
assert.equal(s0.remainingAfterNext, 63);
assert.equal(s0.hasMore, true);

const s1 = computeHotStickerBatchSlice(99, 36);
assert.equal(s1.nextEnd, 72);
assert.equal(s1.remaining, 63);
assert.equal(s1.buttonLabel, "加载更多（剩余 63 张）");

const s2 = computeHotStickerBatchSlice(99, 72);
assert.equal(s2.nextEnd, 99);
assert.equal(s2.remaining, 27);
assert.equal(s2.remainingAfterNext, 0);
assert.equal(s2.hasMore, true);

const sDone = computeHotStickerBatchSlice(99, 99);
assert.equal(sDone.hasMore, false);
assert.equal(sDone.remaining, 0);

const sEmpty = computeHotStickerBatchSlice(0, 0);
assert.equal(sEmpty.hasMore, false);
assert.equal(sEmpty.nextEnd, 0);

console.log("PR131_NODE_OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", esm_script],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PR131_NODE_OK" in proc.stdout
