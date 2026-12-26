"""Tests for PR #133: LLM timeout floor, multi-turn ref/proposal preservation,
error/retry deduplication, ref collapse, scroll preservation & GFM markdown.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from spectra.config import LLMConfig, StickerConfig
from spectra.db import Database
from spectra.llm import LLMResponse
from spectra.sticker_agent import (
    MAX_TOOL_ROUNDS,
    STICKER_AGENT_MIN_LLM_TIMEOUT_SEC,
    STICKER_AGENT_SYSTEM_PROMPT,
    StickerAgentStore,
    StickerCopilotAgent,
)
from spectra.stickers import StickerStore
from spectra.webui import STICKER_AGENT_TURN_TIMEOUT_SEC

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "spectra" / "static"
WEBUI_JS = STATIC_DIR / "webui.js"
WEBUI_CSS = STATIC_DIR / "webui.css"


class _TimeoutAwareLLM:
    """Fake LLM that accepts timeout_sec and records every call."""

    def __init__(
        self,
        responses: list[LLMResponse] | None = None,
        *,
        timeout_sec: Any = 60.0,
    ) -> None:
        self._responses = list(responses or [])
        self.config = LLMConfig(
            api_key="sk-test",
            model="claude-sonnet-test",
            api_format="anthropic",
            default_max_tokens=4096,
        )
        # Allow injecting arbitrary timeout_sec values (including edge cases)
        object.__setattr__(self.config, "timeout_sec", timeout_sec)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = (),
        scene: str = "",
        role_label: str = "",
        session_key: str | None = None,
        max_tokens: int | None = None,
        timeout_sec: float | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tool_names": [t.name for t in tools],
                "max_tokens": max_tokens,
                "timeout_sec": timeout_sec,
            }
        )
        if not self._responses:
            return LLMResponse(content="已完成。", model=self.config.model)
        return self._responses.pop(0)


class _StrictLegacyStubLLM:
    """Fake LLM whose complete() signature omits timeout_sec and **kwargs."""

    def __init__(self) -> None:
        self.config = LLMConfig(
            api_key="sk-test",
            model="legacy-stub",
            api_format="openai",
        )
        self.called = False

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = (),
        scene: str = "",
        role_label: str = "",
        session_key: str | None = None,
    ) -> LLMResponse:
        self.called = True
        return LLMResponse(content="stub ok", model=self.config.model)


class _FailThenSucceedLLM:
    """Fake LLM that raises on the first call and succeeds on retry."""

    def __init__(self) -> None:
        self.config = LLMConfig(
            api_key="sk-test",
            model="flaky-test",
            api_format="openai",
        )
        self.calls: list[list[dict[str, Any]]] = []
        self._fail_once = True

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = (),
        scene: str = "",
        role_label: str = "",
        session_key: str | None = None,
        max_tokens: int | None = None,
        timeout_sec: float | None = None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if self._fail_once:
            self._fail_once = False
            raise RuntimeError("simulated transient ReadTimeout")
        return LLMResponse(content="重试后成功完成。", model=self.config.model)


@pytest.mark.asyncio
async def test_p0_1_llm_timeout_floor_rounds_and_prompt_rules(tmp_path: Path) -> None:
    assert STICKER_AGENT_MIN_LLM_TIMEOUT_SEC == 180.0
    assert MAX_TOOL_ROUNDS == 16
    assert STICKER_AGENT_TURN_TIMEOUT_SEC == 420.0

    # Prompt must explicitly forbid parallel propose_sticker_edits calls in one round
    assert "每轮回复最多只发起 1 次 `propose_sticker_edits` 调用" in (
        STICKER_AGENT_SYSTEM_PROMPT
    )
    assert "绝不要在同一轮回复中并行发起多个 `propose_sticker_edits` 调用" in (
        STICKER_AGENT_SYSTEM_PROMPT
    )

    db_path = tmp_path / "bot.db"
    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=tmp_path / "stickers"))
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()
        sess = await a_store.create_session()
        sid = sess["session_id"]

        # 1) Configured 60s -> floored to 180s
        llm_60 = _TimeoutAwareLLM(timeout_sec=60.0)
        agent_60 = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=llm_60,  # type: ignore[arg-type]
        )
        assert agent_60._resolve_llm_timeout_sec() == 180.0

        # Check propose_sticker_edits ToolSpec description too
        tools = agent_60._build_tools(
            auto_apply=False,
            proposals_out=[],
            applied_records_by_id={},
            vision_counter_box=[0],
        )
        edit_tool = next(t for t in tools if t.name == "propose_sticker_edits")
        assert "每轮回复最多只发起 1 次 `propose_sticker_edits` 调用" in (
            edit_tool.description
        )
        assert "绝不要在同一轮回复中并行发起多个 `propose_sticker_edits` 调用" in (
            edit_tool.description
        )

        await agent_60.run_turn(sid, content="你好")
        assert len(llm_60.calls) == 1
        assert llm_60.calls[0]["timeout_sec"] == 180.0

        # 2) Configured 300s -> respected (> 180s)
        llm_300 = _TimeoutAwareLLM(timeout_sec=300.0)
        agent_300 = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=llm_300,  # type: ignore[arg-type]
        )
        assert agent_300._resolve_llm_timeout_sec() == 300.0

        # 3) Edge cases: bool / negative / NaN / None -> floored to 180s
        for bad_val in (True, False, 0, -10.0, float("nan"), float("inf"), "999", None):
            llm_bad = _TimeoutAwareLLM(timeout_sec=bad_val)
            agent_bad = StickerCopilotAgent(
                sticker_store=s_store,
                agent_store=a_store,
                llm_client=llm_bad,  # type: ignore[arg-type]
            )
            assert agent_bad._resolve_llm_timeout_sec() == 180.0

        # 4) Legacy stub omitting timeout_sec / max_tokens must not crash
        stub_llm = _StrictLegacyStubLLM()
        agent_stub = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=stub_llm,  # type: ignore[arg-type]
        )
        res = await agent_stub.run_turn(sid, content="兼容旧 stub")
        assert stub_llm.called is True
        assert res.assistant_message["content"] == "stub ok"


@pytest.mark.asyncio
async def test_p0_2_build_history_preserves_34_refs_and_proposal_ids(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=tmp_path / "stickers"))
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()
        agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=_TimeoutAwareLLM(),  # type: ignore[arg-type]
        )

        # 34 sticker IDs from Turn 1 plus invalid entries that must be ignored
        thirty_four_ids = list(range(162, 128, -1))
        assert len(thirty_four_ids) == 34

        # 55 items in a proposal to verify >50 truncation with "..."
        many_prop_items = [{"id": i} for i in range(1, 56)]
        history = [
            {
                "role": "user",
                "content": "这批图都是高松灯，帮我整理描述",
                "referenced_ids": thirty_four_ids + [True, False, 0, -5],
            },
            {
                "role": "assistant",
                "content": "已提交第一批修改提案。",
                "proposals": [
                    {
                        "proposal_id": "prop_abc123",
                        "type": "edit",
                        "status": "pending",
                        "items": [{"id": 162}, {"id": 161}, {"id": 160}],
                    },
                    {
                        "proposal_id": "prop_big55",
                        "type": "edit",
                        "status": "applied",
                        "items": many_prop_items,
                    },
                ],
            },
        ]

        msgs = agent._build_history_messages(
            history,
            current_user_content="继续处理剩下的表情包",
            referenced_context=[],
            referenced_ids=[],
            auto_apply=False,
        )
        # system + prior user + prior assistant + current user
        assert len(msgs) == 4

        prior_user_text = msgs[1]["content"]
        assert "[本轮引用表情包 ID（共 34 张）：" in prior_user_text
        for sid in thirty_four_ids:
            assert f"#{sid}" in prior_user_text
        assert "#0" not in prior_user_text
        assert "#-5" not in prior_user_text

        prior_asst_text = msgs[2]["content"]
        assert "[edit提案(prop_abc123):3项(#162,#161,#160),状态=pending]" in (
            prior_asst_text
        )
        assert "[edit提案(prop_big55):55项(#1," in prior_asst_text
        assert "#50,...),状态=applied]" in prior_asst_text
        assert "#51" not in prior_asst_text


@pytest.mark.asyncio
async def test_p1_1_run_turn_deduplicates_unanswered_trailing_user_retry(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bot.db"
    async with Database(db_path) as db:
        s_store = StickerStore(db, StickerConfig(storage_dir=tmp_path / "stickers"))
        await s_store.init()
        a_store = StickerAgentStore(db)
        await a_store.init()
        sess = await a_store.create_session()
        sid = sess["session_id"]

        flaky_llm = _FailThenSucceedLLM()
        agent = StickerCopilotAgent(
            sticker_store=s_store,
            agent_store=a_store,
            llm_client=flaky_llm,  # type: ignore[arg-type]
        )

        # First attempt persists user message then fails mid-turn
        with pytest.raises(RuntimeError, match="ReadTimeout"):
            await agent.run_turn(sid, content="帮我核实 #12", referenced_ids=[12, 15])

        msgs_after_fail = await a_store.list_messages(sid)
        assert len(msgs_after_fail) == 1
        assert msgs_after_fail[0]["role"] == "user"
        first_user_id = msgs_after_fail[0]["id"]

        # Retry with identical content & referenced_ids: must REUSE first_user_id
        res_retry = await agent.run_turn(
            sid, content="  帮我核实 #12  ", referenced_ids=[12, 15]
        )
        assert res_retry.user_message["id"] == first_user_id
        assert res_retry.assistant_message["content"] == "重试后成功完成。"

        msgs_after_retry = await a_store.list_messages(sid)
        assert [m["role"] for m in msgs_after_retry] == ["user", "assistant"]
        assert msgs_after_retry[0]["id"] == first_user_id

        # LLM history on retry must NOT contain duplicate user messages
        retry_llm_msgs = flaky_llm.calls[1]
        user_roles = [m for m in retry_llm_msgs if m["role"] == "user"]
        assert len(user_roles) == 1

        # Distinct follow-up message (same text after assistant reply) creates a NEW row
        res_followup = await agent.run_turn(
            sid, content="帮我核实 #12", referenced_ids=[12, 15]
        )
        assert res_followup.user_message["id"] != first_user_id
        msgs_final = await a_store.list_messages(sid)
        assert [m["role"] for m in msgs_final] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]


def test_pr133_static_contracts_and_node_unit_tests() -> None:
    js_text = WEBUI_JS.read_text(encoding="utf-8")
    css_text = WEBUI_CSS.read_text(encoding="utf-8")

    # Zero innerHTML anywhere in webui.js
    assert "innerHTML" not in js_text
    # UTF-8 trailing decoder flush on SSE done
    assert "buf += decoder.decode();" in js_text
    # CSS contracts for GFM tables & ref toggle pill
    assert ".sticker-md-table-wrap {" in css_text
    assert ".sticker-md-table {" in css_text
    assert ".sticker-copilot-msg-ref-toggle {" in css_text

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
  renderCopilotMarkdownContent,
  buildStickerCopilotErrorMessage,
  reconcileCopilotMessagesOnServerMessage,
  computeCopilotMessageRefSlice,
  snapshotCopilotScrollPositions,
  restoreCopilotScrollPositions,
}} from {json.dumps(WEBUI_JS.as_uri())};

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
      this.parentNode = null;
      this.scrollTop = 0;
    }}
    appendChild(child) {{
      child.parentNode = this;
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

const doc = makeFakeDoc();

// 1) Nested `code` inside **bold** + #id mention inside **bold**
const boldRoot = doc.createElement("div");
const boldClicks = [];
renderCopilotMarkdownContent(
  "请**分两批提交 `propose_sticker_edits` 提案卡片（含 #42 与 `literal #99`）**即可。",
  boldRoot,
  {{ onRefClick: (id) => boldClicks.push(id), doc }}
);
const boldEls = walkElements(boldRoot);
const strongs = boldEls.filter((e) => e.tagName === "STRONG");
assert.equal(strongs.length, 1);
const codesInStrong = walkElements(strongs[0]).filter((e) => e.tagName === "CODE");
assert.deepEqual(
  codesInStrong.map((c) => c.textContent),
  ["propose_sticker_edits", "literal #99"]
);
assert.equal(boldRoot.textContent.includes("`"), false);
const refsInStrong = walkElements(strongs[0]).filter(
  (e) => e.tagName === "BUTTON" && e.className.includes("sticker-ref-link")
);
assert.deepEqual(refsInStrong.map((b) => b.dataset.stickerId), ["42"]);
refsInStrong[0].click();
assert.deepEqual(boldClicks, [42]);

// 2) GFM Markdown table rendering + inline formatting + XSS safety
const tableRoot = doc.createElement("div");
const tableClicks = [];
const tableMd = [
  "核查结果如下：",
  "| ID | 角色与字段 | 备注 |",
  "| --- | :--- | ---: |",
  "| #162 | **高松灯 `description`** | <script>alert(1)</script> |",
  "| #161 | `ocr_text` 保留 | 含转义 \\\\| 竖线 |",
  "",
  "核对完毕。",
].join("\\n");

renderCopilotMarkdownContent(tableMd, tableRoot, {{
  onRefClick: (id) => tableClicks.push(id),
  doc,
}});
const tableEls = walkElements(tableRoot);
assert.equal(tableEls.filter((e) => e.className === "sticker-md-table-wrap").length, 1);
assert.equal(tableEls.filter((e) => e.tagName === "TABLE").length, 1);
assert.equal(tableEls.filter((e) => e.tagName === "THEAD").length, 1);
assert.equal(tableEls.filter((e) => e.tagName === "TBODY").length, 1);
assert.equal(tableEls.filter((e) => e.tagName === "TH").length, 3);
assert.equal(tableEls.filter((e) => e.tagName === "TD").length, 6);
assert.equal(tableEls.filter((e) => e.tagName === "SCRIPT").length, 0);
assert.ok(tableRoot.textContent.includes("<script>alert(1)</script>"));
assert.ok(tableRoot.textContent.includes("含转义 | 竖线"));

const tableRefs = tableEls.filter(
  (e) => e.tagName === "BUTTON" && e.className.includes("sticker-ref-link")
);
assert.deepEqual(tableRefs.map((b) => b.dataset.stickerId), ["162", "161"]);
tableRefs[0].click();
assert.deepEqual(tableClicks, [162]);

// 2b) Single-dash GFM separator row (| - | :-: | - |)
const shortSepRoot = doc.createElement("div");
renderCopilotMarkdownContent(
  "| A | B |\\n| - | :-: |\\n| 1 | 2 |",
  shortSepRoot,
  {{ doc }}
);
assert.equal(
  walkElements(shortSepRoot).filter((e) => e.tagName === "TABLE").length,
  1
);

// 3) Error bubble creation + retry deduplication helper
const errMsg = buildStickerCopilotErrorMessage({{
  sessionId: "sess_1",
  content: "模型调用超时",
  retryContent: "整理这 34 张",
  retryRefs: [162, 161],
  toolSteps: [{{ step_id: "s1", tool: "get_stickers", status: "done" }}],
  id: -1001,
}});
assert.equal(errMsg.is_error, true);
assert.equal(errMsg.role, "assistant");
assert.equal(errMsg.retry_content, "整理这 34 张");
assert.deepEqual(errMsg.retry_refs, [162, 161]);
assert.equal(errMsg.tool_steps.length, 1);

// 3a) Retry without page refresh: removes transient error bubble & orphaned optUser1
const optUser1 = {{
  id: -1000, role: "user", content: "整理这 34 张", referenced_ids: [162, 161],
}};
const optUser2 = {{
  id: -2000, role: "user", content: "整理这 34 张", referenced_ids: [162, 161],
}};
const srvUser = {{
  id: 10, role: "user", content: "整理这 34 张", referenced_ids: [162, 161],
}};
const srvAsst = {{ id: 11, role: "assistant", content: "已整理完毕" }};
const reconciled1 = reconcileCopilotMessagesOnServerMessage(
  [optUser1, errMsg, optUser2],
  {{ optimisticUser: optUser2, userMessage: srvUser, assistantMessage: srvAsst }}
);
assert.deepEqual(reconciled1.map((m) => m.id), [10, 11]);

// 3b) Retry after refresh (server user #10 already loaded): dedupes earlier #10
const optUser3 = {{
  id: -3000, role: "user", content: "整理这 34 张", referenced_ids: [162, 161],
}};
const reconciled2 = reconcileCopilotMessagesOnServerMessage(
  [srvUser, optUser3],
  {{ optimisticUser: optUser3, userMessage: srvUser, assistantMessage: srvAsst }}
);
assert.deepEqual(reconciled2.map((m) => m.id), [10, 11]);

// 3c) Retry when inline #12 mention was merged by backend (opt refs [] vs srv [12])
const inlineOpt1 = {{
  id: -4000, role: "user", content: "帮我核实 #12", referenced_ids: [],
}};
const inlineErr = buildStickerCopilotErrorMessage({{
  sessionId: "sess_1",
  content: "超时",
  retryContent: "帮我核实 #12",
  retryRefs: [],
  id: -4001,
}});
const inlineOpt2 = {{
  id: -4002, role: "user", content: "帮我核实 #12", referenced_ids: [],
}};
const inlineSrvUser = {{
  id: 20, role: "user", content: "帮我核实 #12", referenced_ids: [12],
}};
const inlineSrvAsst = {{ id: 21, role: "assistant", content: "已核实 #12" }};
const reconciledInline = reconcileCopilotMessagesOnServerMessage(
  [inlineOpt1, inlineErr, inlineOpt2],
  {{
    optimisticUser: inlineOpt2,
    userMessage: inlineSrvUser,
    assistantMessage: inlineSrvAsst,
  }}
);
assert.deepEqual(reconciledInline.map((m) => m.id), [20, 21]);

// 3d) Different follow-up message B after failed message A preserves errMsgA
const optA = {{ id: -5000, role: "user", content: "消息 A", referenced_ids: [] }};
const errA = buildStickerCopilotErrorMessage({{
  sessionId: "sess_1",
  content: "消息 A 失败",
  retryContent: "消息 A",
  retryRefs: [],
  id: -5001,
}});
const optB = {{ id: -5002, role: "user", content: "消息 B", referenced_ids: [] }};
const srvB = {{ id: 30, role: "user", content: "消息 B", referenced_ids: [] }};
const asstB = {{ id: 31, role: "assistant", content: "消息 B 回复" }};
const reconciledDiff = reconcileCopilotMessagesOnServerMessage(
  [optA, errA, optB],
  {{ optimisticUser: optB, userMessage: srvB, assistantMessage: asstB }}
);
assert.deepEqual(reconciledDiff.map((m) => m.id), [-5000, -5001, 30, 31]);

// 4) Sent user message 34-ref collapse logic
const thirtyFour = Array.from({{ length: 34 }}, (_, i) => 162 - i);
const collapsed = computeCopilotMessageRefSlice(thirtyFour, false);
assert.equal(collapsed.visibleIds.length, 8);
assert.equal(collapsed.hiddenCount, 26);
assert.equal(collapsed.collapsible, true);
assert.equal(collapsed.expanded, false);

const expanded = computeCopilotMessageRefSlice(thirtyFour, true);
assert.equal(expanded.visibleIds.length, 34);
assert.equal(expanded.hiddenCount, 0);
assert.equal(expanded.collapsible, true);
assert.equal(expanded.expanded, true);

const small = computeCopilotMessageRefSlice([1, 2, 3], false);
assert.equal(small.visibleIds.length, 3);
assert.equal(small.collapsible, false);

// 5) Scroll position snapshot & restore
function makeMockScrollTree(containerTop, propTops) {{
  const itemsEls = Object.entries(propTops).map(([pid, st]) => ({{
    scrollTop: st,
    closest(sel) {{
      if (!sel.includes("data-proposal-id")) return null;
      return {{ dataset: {{ proposalId: pid }} }};
    }},
  }}));
  return {{
    scrollTop: containerTop,
    itemsEls,
    querySelectorAll() {{
      return itemsEls;
    }},
  }};
}}

const beforeTree = makeMockScrollTree(420, {{ prop_a: 185, prop_b: 90 }});
const snap = snapshotCopilotScrollPositions(beforeTree);
assert.equal(snap.containerScrollTop, 420);
assert.equal(snap.proposalScrollTops.get("prop_a"), 185);
assert.equal(snap.proposalScrollTops.get("prop_b"), 90);

const afterTree = makeMockScrollTree(0, {{ prop_a: 0, prop_b: 0 }});
restoreCopilotScrollPositions(afterTree, snap);
assert.equal(afterTree.scrollTop, 420);
assert.equal(afterTree.itemsEls[0].scrollTop, 185);
assert.equal(afterTree.itemsEls[1].scrollTop, 90);

console.log("PR133_NODE_OK");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", esm_script],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PR133_NODE_OK" in proc.stdout
