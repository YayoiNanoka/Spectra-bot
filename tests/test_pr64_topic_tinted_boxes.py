"""Regression tests for PR #64: group chat topic-tinted message runs."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_js_function(js: str, func_name: str) -> str:
    """Extract a top-level JS function declaration by balanced braces."""
    marker = f"function {func_name}("
    start = js.index(marker)
    brace_start = js.index("{", start)
    depth = 0
    for idx in range(brace_start, len(js)):
        ch = js[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return js[start : idx + 1]
    raise AssertionError(f"Unbalanced braces in {func_name}")


def test_build_chat_topic_runs_node_behavior() -> None:
    js = (_REPO_ROOT / "spectra/static/webui.js").read_text(encoding="utf-8")
    fn_runs = _extract_js_function(js, "buildChatTopicRuns")
    fn_color = _extract_js_function(js, "getTopicColorIndex")

    node_script = f"""
import assert from "node:assert/strict";

{fn_color}
{fn_runs}

// 1. Empty / invalid inputs
assert.deepEqual(buildChatTopicRuns([]), []);
assert.deepEqual(buildChatTopicRuns(null), []);
assert.deepEqual(buildChatTopicRuns(undefined), []);

// 2. Adjacent same topic_id merges; loose null messages stay bare and break adjacency
const msgs = [
  {{ id: 1, topic_id: 10 }},
  {{ id: 2, topic_id: 10 }},
  {{ id: 3, topic_id: null }},
  {{ id: 4, topic_id: undefined }},
  {{ id: 5, topic_id: 10 }},
  {{ id: 6, topic_id: 11 }},
  {{ id: 7, topic_id: 0 }},
  {{ id: 8, topic_id: 0 }},
  {{ id: 9, topic_id: Number.NaN }},
];
const runs = buildChatTopicRuns(msgs);
assert.equal(runs.length, 6);
assert.equal(runs[0].topicId, 10);
assert.deepEqual(runs[0].messages.map((m) => m.id), [1, 2]);
assert.equal(runs[1].topicId, null);
assert.deepEqual(runs[1].messages.map((m) => m.id), [3, 4]);
assert.equal(runs[2].topicId, 10);
assert.deepEqual(runs[2].messages.map((m) => m.id), [5]);
assert.equal(runs[3].topicId, 11);
assert.deepEqual(runs[3].messages.map((m) => m.id), [6]);
assert.equal(runs[4].topicId, 0);
assert.deepEqual(runs[4].messages.map((m) => m.id), [7, 8]);
assert.equal(runs[5].topicId, null);
assert.deepEqual(runs[5].messages.map((m) => m.id), [9]);

// 3. Color index maps cleanly into 0..7
for (let id = 0; id < 24; id += 1) {{
  assert.equal(getTopicColorIndex(id), id % 8);
}}
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stderr}\n{proc.stdout}"


def test_render_chat_stream_group_topic_bands_and_private_episodes() -> None:
    js = (_REPO_ROOT / "spectra/static/webui.js").read_text(encoding="utf-8")
    render_fn = _extract_js_function(js, "renderChatStream")

    # Group branch uses buildChatTopicRuns and wraps non-null runs in .chat-topic-band
    assert "if (isGroupChat)" in render_fn
    assert "const topicRuns = buildChatTopicRuns(filtered);" in render_fn
    assert "if (run.topicId == null)" in render_fn
    assert (
        "band.className = `chat-topic-band chat-topic-band--c${getTopicColorIndex("
        in render_fn
    )
    assert "band.dataset.topicId = String(run.topicId);" in render_fn
    assert 'if (topic && topic.status === "archived")' in render_fn
    assert 'band.classList.add("is-archived");' in render_fn
    assert "if (state.chatTopicFilter === run.topicId)" in render_fn
    assert 'band.classList.add("is-filtered-active");' in render_fn

    # Inline topic pills on bubbles remain intact
    assert "chat-topic-pill is-inline topic-color-" in render_fn

    # Private branch keeps episode bands untouched
    assert "buildChatEpisodeGroups(filtered)" in render_fn
    assert "chat-episode-band--a" in render_fn
    assert "chat-episode-band--b" in render_fn

    # Incremental polling re-renders on topic backfill & status transition
    poll_fn = _extract_js_function(js, "pollChatIncremental")
    assert "msgTopicsChanged" in poll_fn
    assert "topicsChanged" in poll_fn
    assert "renderChatStream();" in poll_fn


def test_topic_band_css_palette_states_and_themes() -> None:
    css = (_REPO_ROOT / "spectra/static/webui.css").read_text(encoding="utf-8")

    # Base .chat-topic-band rules
    base_m = re.search(r"\.chat-topic-band\s*\{([^}]*)\}", css)
    assert base_m is not None
    base_body = base_m.group(1)
    assert "border-radius: 10px;" in base_body
    assert "border-left: 3px solid" in base_body
    assert "min-width: 0;" in base_body
    assert "max-width: 100%;" in base_body

    # Archived dashed rail & filtered-active highlight
    arch_m = re.search(r"\.chat-topic-band\.is-archived\s*\{([^}]*)\}", css)
    assert arch_m is not None
    assert "border-left-style: dashed;" in arch_m.group(1)

    filt_m = re.search(r"\.chat-topic-band\.is-filtered-active\s*\{([^}]*)\}", css)
    assert filt_m is not None
    assert "--topic-band-bg-alpha:" in filt_m.group(1)
    assert "--topic-band-rail-alpha:" in filt_m.group(1)

    # Light theme overrides for base, archived, filtered-active
    assert '[data-theme="light"] .chat-topic-band {' in css
    assert '[data-theme="light"] .chat-topic-band.is-archived {' in css
    assert '[data-theme="light"] .chat-topic-band.is-filtered-active {' in css

    # All 8 colors defined for both dark and light themes
    for idx in range(8):
        assert f".chat-topic-band--c{idx} {{" in css
        assert f'[data-theme="light"] .chat-topic-band--c{idx} {{' in css

    # Private episode band styles remain untouched
    assert ".chat-episode-band {" in css
    assert ".chat-episode-band--a {" in css
    assert ".chat-episode-band--b {" in css


def test_strict_csp_and_security_hygiene() -> None:
    js = (_REPO_ROOT / "spectra/static/webui.js").read_text(encoding="utf-8")
    html = (_REPO_ROOT / "spectra/static/webui.html").read_text(encoding="utf-8")

    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "res.json("):
        assert forbidden not in js, f"Forbidden pattern {forbidden!r} in webui.js"

    # Strict CSP: no inline <script> body or on*= event handlers in webui.html
    for m in re.finditer(r"<script\b([^>]*)>(.*?)</script>", html, re.S | re.I):
        attrs, body = m.group(1), m.group(2).strip()
        assert "src=" in attrs.lower(), "Inline <script> without src found"
        assert body == "", "Inline <script> body must be empty"
    assert not re.search(r"\son[a-z]+\s*=", html, re.I)
