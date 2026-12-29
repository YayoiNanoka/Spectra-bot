"""PR #134: Make Sticker Copilot panel resizable like chatroom Trace drawer."""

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
    pattern = re.compile(rf"^{re.escape(selector)}\s*\{{([^}}]*)\}}", re.MULTILINE)
    m = pattern.search(css_text)
    assert m is not None, f"CSS block not found for selector: {selector}"
    return m.group(1)


def test_pr134_html_separator_contract() -> None:
    html_text = WEBUI_HTML.read_text(encoding="utf-8")

    # Resizer sits inside #sticker-workspace between library pane and copilot panel
    ws_idx = html_text.index('id="sticker-workspace"')
    lib_idx = html_text.index('class="sticker-library-pane"', ws_idx)
    resizer_idx = html_text.index('id="sticker-copilot-resizer"', lib_idx)
    panel_idx = html_text.index('id="sticker-copilot-panel"', resizer_idx)
    assert ws_idx < lib_idx < resizer_idx < panel_idx

    resizer_tag_end = html_text.index(">", resizer_idx)
    resizer_tag = html_text[resizer_idx - 20 : resizer_tag_end + 1]
    for attr in (
        'id="sticker-copilot-resizer"',
        'class="sticker-copilot-resizer"',
        'role="separator"',
        'aria-orientation="vertical"',
        'aria-controls="sticker-copilot-panel"',
        'aria-label="调整表情包助手宽度"',
        'aria-valuemin="320"',
        'aria-valuemax="780"',
        'aria-valuenow="388"',
        'tabindex="0"',
        'title="拖拽调整宽度，双击恢复默认"',
    ):
        assert attr in resizer_tag, f"Missing attribute {attr} in {resizer_tag}"


def test_pr134_css_resizer_and_responsive_contracts() -> None:
    css_text = WEBUI_CSS.read_text(encoding="utf-8")

    workspace_block = _css_block(css_text, ".sticker-workspace")
    assert "--sticker-copilot-w: 388px;" in workspace_block
    assert (
        "grid-template-columns: minmax(0, 1fr) 16px var(--sticker-copilot-w);"
        in workspace_block
    )
    assert "column-gap: 0;" in workspace_block
    assert "row-gap: 16px;" in workspace_block
    assert "overflow: hidden" not in workspace_block

    collapsed_block = _css_block(css_text, ".sticker-workspace.is-copilot-collapsed")
    assert "grid-template-columns: minmax(0, 1fr);" in collapsed_block

    collapsed_resizer_block = _css_block(
        css_text, ".sticker-workspace.is-copilot-collapsed .sticker-copilot-resizer"
    )
    assert "display: none;" in collapsed_resizer_block

    resizer_block = _css_block(css_text, ".sticker-copilot-resizer")
    for decl in (
        "position: sticky;",
        "top: 12px;",
        "width: 16px;",
        "height: calc(100vh - 104px);",
        "min-height: 420px;",
        "max-height: calc(100vh - 88px);",
        "cursor: col-resize;",
        "touch-action: none;",
        "background: transparent;",
        "z-index: 5;",
    ):
        assert decl in resizer_block, f"Missing {decl} in .sticker-copilot-resizer"

    after_block = _css_block(css_text, ".sticker-copilot-resizer::after")
    assert "left: 7px;" in after_block
    assert "width: 2px;" in after_block
    assert "border-radius: 2px;" in after_block

    assert ".sticker-copilot-resizer:hover::after," in css_text
    assert ".sticker-copilot-resizer:focus-visible::after," in css_text
    assert ".sticker-copilot-resizer.is-dragging::after {" in css_text

    # Responsive <= 1100px hides resizer and preserves fixed overlay panel
    media_idx = css_text.rindex("@media (max-width: 1100px)")
    media_tail = css_text[media_idx:]
    assert ".sticker-copilot-resizer {" in media_tail
    assert "display: none !important;" in media_tail
    assert ".sticker-copilot-panel {" in media_tail
    assert "position: fixed;" in media_tail


def test_pr134_zero_innerhtml_and_chat_resizer_untouched() -> None:
    js_text = WEBUI_JS.read_text(encoding="utf-8")
    assert "innerHTML" not in js_text
    assert "function initChatColumnResizers()" in js_text


def test_pr134_node_resizer_unit_tests() -> None:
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
  STICKER_COPILOT_W_KEY,
  STICKER_COPILOT_W_DEFAULT,
  STICKER_COPILOT_W_MIN,
  STICKER_COPILOT_W_MAX,
  STICKER_LIBRARY_MIN_W,
  STICKER_RESIZER_W,
  clampStickerCopilotWidth,
  computeStickerCopilotMaxWidth,
  createStickerCopilotResizerController,
}} from {json.dumps(WEBUI_JS.as_uri())};

// 1) Constants & pure clamp helper
assert.equal(STICKER_COPILOT_W_KEY, "spectra_sticker_copilot_w");
assert.equal(STICKER_COPILOT_W_DEFAULT, 388);
assert.equal(STICKER_COPILOT_W_MIN, 320);
assert.equal(STICKER_COPILOT_W_MAX, 780);
assert.equal(STICKER_LIBRARY_MIN_W, 320);
assert.equal(STICKER_RESIZER_W, 16);

// Zero-width hidden workspace guard
assert.equal(clampStickerCopilotWidth(388, 0), 388);
assert.equal(clampStickerCopilotWidth(640, 0), 640);
assert.equal(clampStickerCopilotWidth(999, 0), 780);
assert.equal(clampStickerCopilotWidth(100, 0), 320);
assert.equal(clampStickerCopilotWidth(Number.NaN, 0), 388);
assert.equal(computeStickerCopilotMaxWidth(0), 780);

// Wide desktop workspace
assert.equal(clampStickerCopilotWidth(520, 1400), 520);
assert.equal(clampStickerCopilotWidth(900, 1400), 780);
assert.equal(clampStickerCopilotWidth(200, 1400), 320);
assert.equal(computeStickerCopilotMaxWidth(1400), 780);

// Constrained workspace: library >= 320 + resizer 16
assert.equal(clampStickerCopilotWidth(700, 900), 564);
assert.equal(computeStickerCopilotMaxWidth(900), 564);

// Narrow workspace where maxW < 320 clamps gracefully without collapsing below 240
assert.equal(clampStickerCopilotWidth(700, 600), 264);
assert.equal(clampStickerCopilotWidth(700, 400), 240);

// Helper mocks for stateful controller tests
function makeClassList() {{
  const set = new Set();
  return {{
    add: (c) => set.add(c),
    remove: (c) => set.delete(c),
    contains: (c) => set.has(c),
  }};
}}

function makeElement(initialWidth = 0) {{
  const attrs = new Map();
  const styles = new Map();
  const listeners = new Map();
  return {{
    clientWidth: initialWidth,
    classList: makeClassList(),
    capturedPointers: [],
    style: {{
      setProperty: (k, v) => styles.set(k, String(v)),
      getPropertyValue: (k) => styles.get(k) || "",
    }},
    setAttribute: (k, v) => attrs.set(k, String(v)),
    getAttribute: (k) => attrs.get(k) ?? null,
    getBoundingClientRect: () => ({{
      width: Number.parseFloat(styles.get("--sticker-copilot-w") || "0") || 0,
    }}),
    setPointerCapture(pid) {{
      this.capturedPointers.push(pid);
    }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    }},
    removeEventListener(type, fn) {{
      listeners.get(type)?.delete(fn);
    }},
    dispatch(type, ev = {{}}) {{
      for (const fn of Array.from(listeners.get(type) || [])) {{
        fn(ev);
      }}
    }},
  }};
}}

function makeStorage(initial = {{}}) {{
  const map = new Map(Object.entries(initial));
  return {{
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
    removeItem: (k) => map.delete(k),
    dump: () => Object.fromEntries(map.entries()),
  }};
}}

class FakeResizeObserver {{
  static instances = [];
  constructor(cb) {{
    this.cb = cb;
    this.observed = [];
    this.disconnected = false;
    FakeResizeObserver.instances.push(this);
  }}
  observe(el) {{
    this.observed.push(el);
  }}
  disconnect() {{
    this.disconnected = true;
  }}
  trigger() {{
    this.cb();
  }}
}}

// 2) Preferred width vs temporary narrow reclamp + zero-width hidden guard
{{
  FakeResizeObserver.instances = [];
  const storage = makeStorage({{ [STICKER_COPILOT_W_KEY]: "700" }});
  const workspace = makeElement(0); // initially hidden tab
  const panel = {{
    getBoundingClientRect: () => ({{
      width:
        Number.parseFloat(
          workspace.style.getPropertyValue("--sticker-copilot-w")
        ) || 388,
    }}),
  }};
  const resizer = makeElement(16);
  const doc = {{ body: {{ classList: makeClassList() }} }};
  const win = {{ innerWidth: 1440 }};

  const ctrl = createStickerCopilotResizerController({{
    workspace,
    panel,
    resizer,
    storage,
    win,
    doc,
    ResizeObserverCtor: FakeResizeObserver,
  }});

  // Zero-width hidden initial load must preserve saved 700 without overwriting storage
  assert.equal(workspace.style.getPropertyValue("--sticker-copilot-w"), "700px");
  assert.equal(resizer.getAttribute("aria-valuenow"), "700");
  assert.equal(resizer.getAttribute("aria-valuemax"), "780");
  assert.equal(storage.getItem(STICKER_COPILOT_W_KEY), "700");
  assert.equal(ctrl.getPreferredWidth(), 700);
  assert.equal(FakeResizeObserver.instances.length, 1);

  // Switch to Stickers tab on a narrower 900px workspace -> temporary reclamp to 564
  workspace.clientWidth = 900;
  FakeResizeObserver.instances[0].trigger();
  assert.equal(workspace.style.getPropertyValue("--sticker-copilot-w"), "564px");
  assert.equal(resizer.getAttribute("aria-valuenow"), "564");
  assert.equal(resizer.getAttribute("aria-valuemax"), "564");
  // Saved preference must NOT be overwritten during temporary narrow reclamp
  assert.equal(storage.getItem(STICKER_COPILOT_W_KEY), "700");
  assert.equal(ctrl.getPreferredWidth(), 700);

  // Hidden again (clientWidth = 0) -> ignored
  workspace.clientWidth = 0;
  FakeResizeObserver.instances[0].trigger();
  assert.equal(workspace.style.getPropertyValue("--sticker-copilot-w"), "564px");
  assert.equal(storage.getItem(STICKER_COPILOT_W_KEY), "700");

  // Window widens back to 1400 -> preferred 700 is restored automatically
  workspace.clientWidth = 1400;
  FakeResizeObserver.instances[0].trigger();
  assert.equal(workspace.style.getPropertyValue("--sticker-copilot-w"), "700px");
  assert.equal(resizer.getAttribute("aria-valuenow"), "700");
  assert.equal(resizer.getAttribute("aria-valuemax"), "780");

  // 3) Keyboard accessibility: ArrowLeft (+24), ArrowRight (-24), Home (reset 388)
  let prevented = 0;
  const keyEv = (key) => ({{
    key,
    preventDefault() {{
      prevented += 1;
    }},
  }});

  resizer.dispatch("keydown", keyEv("ArrowLeft"));
  assert.equal(prevented, 1);
  assert.equal(workspace.style.getPropertyValue("--sticker-copilot-w"), "724px");
  assert.equal(resizer.getAttribute("aria-valuenow"), "724");
  assert.equal(storage.getItem(STICKER_COPILOT_W_KEY), "724");

  resizer.dispatch("keydown", keyEv("ArrowRight"));
  assert.equal(prevented, 2);
  assert.equal(workspace.style.getPropertyValue("--sticker-copilot-w"), "700px");
  assert.equal(storage.getItem(STICKER_COPILOT_W_KEY), "700");

  resizer.dispatch("keydown", keyEv("Home"));
  assert.equal(prevented, 3);
  assert.equal(workspace.style.getPropertyValue("--sticker-copilot-w"), "388px");
  assert.equal(resizer.getAttribute("aria-valuenow"), "388");
  assert.equal(storage.getItem(STICKER_COPILOT_W_KEY), null);
  assert.equal(ctrl.getPreferredWidth(), 388);

  // 4) Pointer drag left enlarges, pointerup persists; dblclick resets
  let pointerPrevented = 0;
  resizer.dispatch("pointerdown", {{
    button: 0,
    clientX: 1000,
    pointerId: 7,
    preventDefault() {{
      pointerPrevented += 1;
    }},
  }});
  assert.equal(pointerPrevented, 1);
  assert.deepEqual(resizer.capturedPointers, [7]);
  assert.equal(resizer.classList.contains("is-dragging"), true);
  assert.equal(doc.body.classList.contains("is-chat-resizing"), true);

  // Drag left by 100px => 388 + 100 = 488
  resizer.dispatch("pointermove", {{ clientX: 900 }});
  assert.equal(workspace.style.getPropertyValue("--sticker-copilot-w"), "488px");
  assert.equal(resizer.getAttribute("aria-valuenow"), "488");
  // Not persisted until clean pointerup
  assert.equal(storage.getItem(STICKER_COPILOT_W_KEY), null);

  resizer.dispatch("pointerup", {{}});
  assert.equal(resizer.classList.contains("is-dragging"), false);
  assert.equal(doc.body.classList.contains("is-chat-resizing"), false);
  assert.equal(storage.getItem(STICKER_COPILOT_W_KEY), "488");
  assert.equal(ctrl.getPreferredWidth(), 488);

  // 5) abortActiveDrag cleans up without persisting
  resizer.dispatch("pointerdown", {{
    button: 0,
    clientX: 900,
    pointerId: 8,
    preventDefault() {{}},
  }});
  resizer.dispatch("pointermove", {{ clientX: 800 }});
  assert.equal(resizer.classList.contains("is-dragging"), true);
  ctrl.abortActiveDrag();
  assert.equal(resizer.classList.contains("is-dragging"), false);
  assert.equal(doc.body.classList.contains("is-chat-resizing"), false);
  assert.equal(storage.getItem(STICKER_COPILOT_W_KEY), "488");

  // 6) Crossing <=1100px responsive breakpoint aborts active drag
  resizer.dispatch("pointerdown", {{
    button: 0,
    clientX: 900,
    pointerId: 9,
    preventDefault() {{}},
  }});
  assert.equal(resizer.classList.contains("is-dragging"), true);
  win.innerWidth = 1024;
  FakeResizeObserver.instances[0].trigger();
  assert.equal(resizer.classList.contains("is-dragging"), false);
  assert.equal(doc.body.classList.contains("is-chat-resizing"), false);
  win.innerWidth = 1440;

  // 7) dblclick restores 388 and removes localStorage key
  resizer.dispatch("dblclick", {{}});
  assert.equal(workspace.style.getPropertyValue("--sticker-copilot-w"), "388px");
  assert.equal(storage.getItem(STICKER_COPILOT_W_KEY), null);
  assert.equal(ctrl.getPreferredWidth(), 388);

  ctrl.destroy();
  assert.equal(FakeResizeObserver.instances[0].disconnected, true);
}}

console.log("PR134_NODE_OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", esm_script],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PR134_NODE_OK" in proc.stdout
