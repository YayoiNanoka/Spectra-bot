"""Tests for PR #107: global msg_uuid, copy UX, and begin_dialogs auto-collapse."""

from __future__ import annotations

import re
import shutil
import sqlite3
import subprocess
from pathlib import Path

from spectra.config import AppConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.messages import (
    _MIGRATIONS as _MSG_MIGRATIONS,
)
from spectra.messages import (
    MessageStore,
    generate_message_uuid,
)
from spectra.model_calls import ModelCallStore
from spectra.model_transport import ModelCallEvent, TokenUsage
from spectra.personas import PersonaStore, detect_begin_dialogs_prefix_count
from spectra.trace import TraceEntry, TracePayloadStore
from spectra.webui import create_webui_app

REPO_ROOT = Path(__file__).resolve().parent.parent
WEBUI_JS = REPO_ROOT / "spectra" / "static" / "webui.js"
WEBUI_HTML = REPO_ROOT / "spectra" / "static" / "webui.html"
WEBUI_CSS = REPO_ROOT / "spectra" / "static" / "webui.css"

_UUID_RE = re.compile(r"^msg_[0-9a-f]{12}$")


def test_generate_message_uuid_format_and_uniqueness() -> None:
    generated = [generate_message_uuid() for _ in range(500)]
    for uid in generated:
        assert _UUID_RE.fullmatch(uid), f"unexpected msg_uuid format: {uid!r}"
    assert len(set(generated)) == len(generated)


async def test_messages_v6_to_v7_migration_and_idempotent_backfill(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_v6.db"
    async with Database(db_path) as db:
        # Apply only v1..v6 migrations to simulate pre-PR107 database.
        await db.migrate("messages", _MSG_MIGRATIONS[:6])
        await db.execute(
            "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
            "created_at, media_json, is_dry_run, recalled) "
            "VALUES ('10001', '20001', 'Alice', 'user', '历史群消息', "
            "1700000001, '[]', 0, 0)"
        )
        await db.execute(
            "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
            "created_at, media_json, is_dry_run, recalled) "
            "VALUES (NULL, '20002', 'Bob', 'user', '历史私聊消息', "
            "1700000002, '[]', 0, 0)"
        )
        await db.execute(
            "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
            "created_at, media_json, is_dry_run, recalled) "
            "VALUES ('10001', '99999', 'Spectra', 'assistant', '历史干跑回复', "
            "1700000003, '[]', 1, 0)"
        )

    # Upgrade via MessageStore.init()
    async with Database(db_path) as db:
        store = MessageStore(db)
        await store.init()

        r1 = await store.get_message(1)
        r2 = await store.get_message(2)
        r3 = await store.get_message(3)
        assert r1 is not None and r2 is not None and r3 is not None
        assert r1.content == "历史群消息"
        assert r2.content == "历史私聊消息"
        assert r3.content == "历史干跑回复" and r3.is_dry_run is True

        uuids_first = [r1.msg_uuid, r2.msg_uuid, r3.msg_uuid]
        for uid in uuids_first:
            assert _UUID_RE.fullmatch(uid)
        assert len(set(uuids_first)) == 3

        # Re-running init() must be idempotent and keep existing UUIDs intact.
        await store.init()
        r1_again = await store.get_message(1)
        r2_again = await store.get_message(2)
        r3_again = await store.get_message(3)
        assert r1_again is not None and r2_again is not None and r3_again is not None
        assert [r1_again.msg_uuid, r2_again.msg_uuid, r3_again.msg_uuid] == uuids_first


async def test_new_messages_auto_uuid_lookup_and_search(tmp_path: Path) -> None:
    async with Database(tmp_path / "msgs.db") as db:
        store = MessageStore(db)
        await store.init()

        rec_group = await store.append_message_record(
            group_id="10001",
            user_id="20001",
            sender_name="Alice",
            role="user",
            content="群聊普通消息",
            created_at=1700000100,
        )
        rec_priv = await store.append_message_record(
            group_id=None,
            user_id="20002",
            sender_name="Bob",
            role="user",
            content="私聊普通消息",
            created_at=1700000101,
        )
        dry_id = await store.append_message(
            group_id="10001",
            user_id="99999",
            sender_name="Spectra",
            role="assistant",
            content="干跑回复内容",
            created_at=1700000102,
            is_dry_run=True,
        )
        rec_dry = await store.get_message(dry_id)
        assert rec_dry is not None

        for rec in (rec_group, rec_priv, rec_dry):
            assert _UUID_RE.fullmatch(rec.msg_uuid)
        assert len({rec_group.msg_uuid, rec_priv.msg_uuid, rec_dry.msg_uuid}) == 3

        # Exact lookup (with surrounding whitespace)
        found = await store.get_message_by_uuid(f"  {rec_group.msg_uuid}  ")
        assert found is not None
        assert found.id == rec_group.id
        assert found.msg_uuid == rec_group.msg_uuid
        assert await store.get_message_by_uuid("") is None
        assert await store.get_message_by_uuid("msg_000000000000") is None

        # Chatroom search by full msg_uuid and prefix
        page_full = await store.get_chat_messages_page(
            group_id="10001", user_id=None, q=rec_dry.msg_uuid
        )
        assert len(page_full["messages"]) == 1
        assert page_full["messages"][0]["id"] == rec_dry.id
        assert page_full["messages"][0]["msg_uuid"] == rec_dry.msg_uuid

        page_prefix = await store.get_chat_messages_page(
            group_id="10001", user_id=None, q=rec_group.msg_uuid[:10]
        )
        assert any(m["id"] == rec_group.id for m in page_prefix["messages"])

        after_hits = await store.get_chat_messages_after(
            "group:10001", 0, q=rec_dry.msg_uuid
        )
        assert len(after_hits) == 1
        assert after_hits[0].id == rec_dry.id


async def test_readonly_legacy_db_without_msg_uuid_column_safe_reads(
    tmp_path: Path,
) -> None:
    """Simulate a historical read-only eval_replay DB lacking the msg_uuid column."""
    legacy_path = tmp_path / "replay_legacy.db"
    conn = sqlite3.connect(str(legacy_path))
    try:
        conn.executescript(
            """
            CREATE TABLE _migrations (
                module TEXT PRIMARY KEY,
                version INTEGER NOT NULL
            );
            INSERT INTO _migrations (module, version) VALUES ('messages', 6);
            """
        )
        for step in _MSG_MIGRATIONS[:6]:
            conn.executescript(step)
        conn.execute(
            "INSERT INTO messages (group_id, user_id, sender_name, role, content, "
            "created_at, media_json, is_dry_run, recalled) "
            "VALUES ('10001', '20001', 'LegacyUser', 'user', '旧回放消息', "
            "1700000200, '[]', 0, 0)"
        )
        conn.commit()
    finally:
        conn.close()

    async with Database(legacy_path, read_only=True, immutable=True) as ro_db:
        store = MessageStore(ro_db)
        # init() on read_only DB must not attempt migration or backfill writes.
        await store.init()

        rec = await store.get_message(1)
        assert rec is not None
        assert rec.content == "旧回放消息"
        assert rec.msg_uuid == ""

        assert await store.get_message_by_uuid("msg_1234567890ab") is None

        grp = await store.get_group_messages("10001", limit=10)
        assert len(grp) == 1 and grp[0].msg_uuid == ""

        page = await store.get_chat_messages_page(
            group_id="10001", user_id=None, q="旧回放"
        )
        assert len(page["messages"]) == 1
        assert page["messages"][0]["msg_uuid"] == ""

        after = await store.get_chat_messages_after("group:10001", 0, q="旧回放")
        assert len(after) == 1 and after[0].msg_uuid == ""


def test_detect_begin_dialogs_prefix_count_exact_and_zero_false_positives() -> None:
    bd_short = ("你好呀", "哈喽！")
    bd_long = ("你好呀", "哈喽！", "今天天气不错", "是呀挺舒服的")
    known = [bd_short, bd_long]

    # Longest exact match wins
    msgs_long = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "你好呀"},
        {"role": "assistant", "content": "哈喽！"},
        {"role": "user", "content": "今天天气不错"},
        {"role": "assistant", "content": "是呀挺舒服的"},
        {"role": "user", "content": "真实聊天"},
    ]
    assert detect_begin_dialogs_prefix_count(msgs_long, known) == 4

    # Shorter exact match
    msgs_short = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "你好呀"},
        {"role": "assistant", "content": "哈喽！"},
        {"role": "user", "content": "别的真实消息"},
    ]
    assert detect_begin_dialogs_prefix_count(msgs_short, known) == 2

    # Non-matching text -> 0
    msgs_mismatch = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "你好呀"},
        {"role": "assistant", "content": "不一样的内容"},
        {"role": "user", "content": "真实聊天"},
    ]
    assert detect_begin_dialogs_prefix_count(msgs_mismatch, known) == 0

    # First message is not system -> 0
    assert (
        detect_begin_dialogs_prefix_count(
            [
                {"role": "user", "content": "你好呀"},
                {"role": "assistant", "content": "哈喽！"},
                {"role": "user", "content": "真实聊天"},
            ],
            known,
        )
        == 0
    )

    # Wrong alternating role -> 0
    assert (
        detect_begin_dialogs_prefix_count(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "你好呀"},
                {"role": "user", "content": "哈喽！"},
            ],
            known,
        )
        == 0
    )

    # Non-string multimodal content -> 0
    assert (
        detect_begin_dialogs_prefix_count(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [{"type": "text", "text": "你好呀"}]},
                {"role": "assistant", "content": "哈喽！"},
            ],
            known,
        )
        == 0
    )

    # Too short (< 3 messages) -> 0
    assert (
        detect_begin_dialogs_prefix_count(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "你好呀"},
            ],
            known,
        )
        == 0
    )


async def test_webui_msg_uuid_and_begin_dialogs_endpoints(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "webui_pr107.db"
    cfg.session.prompts_dir = tmp_path / "prompts"
    cfg.trace.path = tmp_path / "trace.jsonl"
    cfg.webui = WebUIConfig(enabled=True, auth_token="tok_pr107")
    cfg_path = tmp_path / "config.yaml"
    save_config(cfg, cfg_path)

    async with Database(cfg.db.path) as db:
        msg_store = MessageStore(db)
        await msg_store.init()
        persona_store = PersonaStore(db, prompts_dir=cfg.session.prompts_dir)
        await persona_store.init()
        tp_store = TracePayloadStore(db)
        await tp_store.init()

        begin_dialogs = ("你是谁呀", "我是测试助手呀~", "你会干嘛", "陪你聊天呀")
        await persona_store.create_persona(
            persona_id="demo_persona",
            system_prompt="测试人设提示词",
            begin_dialogs=begin_dialogs,
        )

        rec1 = await msg_store.append_message_record(
            group_id="10001",
            user_id="20001",
            sender_name="Alice",
            role="user",
            content="第一条测试消息",
            created_at=1700001000,
        )
        rec2 = await msg_store.append_message_record(
            group_id="10001",
            user_id="99999",
            sender_name="Spectra",
            role="assistant",
            content="第二条回复消息",
            created_at=1700001005,
        )

        mc_store = ModelCallStore(cfg.db.path)
        try:
            llm_msgs = [
                {"role": "system", "content": "测试人设提示词"},
                {"role": "user", "content": "你是谁呀"},
                {"role": "assistant", "content": "我是测试助手呀~"},
                {"role": "user", "content": "你会干嘛"},
                {"role": "assistant", "content": "陪你聊天呀"},
                {"role": "user", "content": "第一条测试消息"},
            ]
            call_id = mc_store.record(
                ModelCallEvent(
                    scene="speaker",
                    role_label="speaker",
                    protocol="openai",
                    provider_host="api.example.com",
                    endpoint_path="/v1/chat/completions",
                    model="test-model",
                    status="ok",
                    http_status=200,
                    started_at=1700001001.0,
                    latency_ms=120.0,
                    usage=TokenUsage(),
                    request_payload={"model": "test-model", "messages": llm_msgs},
                    response_payload={
                        "choices": [{"message": {"content": "第二条回复消息"}}]
                    },
                    reasoning_content="",
                    output_text="第二条回复消息",
                    error_code="",
                    error_body="",
                    trace_id="trace_pr107_infer",
                    session_key="group:10001",
                )
            )
            assert call_id is not None
            mc_store.flush()

            # Trace 1: legacy trace without stored begin_dialogs_count -> inferred as 4
            entry_infer = TraceEntry(
                trace_id="trace_pr107_infer",
                timestamp="2026-01-01T00:00:00Z",
                session_key="group:10001",
                group_id="10001",
                user_id="20001",
                batch_size=1,
                batch_db_ids=[rec1.id],
                batch_mentioned=True,
                should_reply=True,
                shadow=False,
                reason="mention",
                effort="default",
                decision_latency_ms=10.0,
                reply_db_id=rec2.id,
                has_payload=True,
            )
            await tp_store.save_payload(
                entry_infer,
                {
                    "context": {
                        "persona_id": "demo_persona",
                        "llm_input_messages": llm_msgs,
                    }
                },
            )

            # Trace 2: explicit begin_dialogs_count preserved even if text differs
            entry_explicit = TraceEntry(
                trace_id="trace_pr107_explicit",
                timestamp="2026-01-01T00:01:00Z",
                session_key="group:10001",
                group_id="10001",
                user_id="20001",
                batch_size=1,
                batch_db_ids=[rec1.id],
                batch_mentioned=True,
                should_reply=True,
                shadow=False,
                reason="mention",
                effort="default",
                decision_latency_ms=10.0,
                reply_db_id=rec2.id,
                has_payload=True,
            )
            await tp_store.save_payload(
                entry_explicit,
                {
                    "context": {
                        "persona_id": "deleted_persona",
                        "begin_dialogs_count": 2,
                        "llm_input_messages": [
                            {"role": "system", "content": "old"},
                            {"role": "user", "content": "old u"},
                            {"role": "assistant", "content": "old a"},
                            {"role": "user", "content": "real"},
                        ],
                    }
                },
            )

            app = create_webui_app(
                cfg.webui,
                config_path=cfg_path,
                message_store=msg_store,
                persona_store=persona_store,
                trace_payload_store=tp_store,
                model_call_store=mc_store,
            )
            client = app.test_client()
            headers = {"Authorization": "Bearer tok_pr107"}

            # 1. Paginated /api/chats/<sk>/messages includes msg_uuid
            r_page = await client.get(
                "/api/chats/group:10001/messages", headers=headers
            )
            assert r_page.status_code == 200
            d_page = await r_page.get_json()
            assert [m["msg_uuid"] for m in d_page["messages"]] == [
                rec1.msg_uuid,
                rec2.msg_uuid,
            ]

            # 2. Incremental after_id includes msg_uuid
            r_inc = await client.get(
                f"/api/chats/group:10001/messages?after_id={rec1.id}", headers=headers
            )
            assert r_inc.status_code == 200
            d_inc = await r_inc.get_json()
            assert len(d_inc["messages"]) == 1
            assert d_inc["messages"][0]["msg_uuid"] == rec2.msg_uuid

            # 3. Direct by-uuid endpoint: auth required, 200 hit, 404 miss
            r_unauth = await client.get(f"/api/chats/messages/by-uuid/{rec1.msg_uuid}")
            assert r_unauth.status_code == 401

            r_hit = await client.get(
                f"/api/chats/messages/by-uuid/{rec1.msg_uuid}", headers=headers
            )
            assert r_hit.status_code == 200
            d_hit = await r_hit.get_json()
            assert d_hit["session_key"] == "group:10001"
            assert d_hit["msg_uuid"] == rec1.msg_uuid
            assert d_hit["message"]["id"] == rec1.id
            assert d_hit["message"]["content"] == "第一条测试消息"

            r_miss = await client.get(
                "/api/chats/messages/by-uuid/msg_deadbeef0000", headers=headers
            )
            assert r_miss.status_code == 404

            # 4. /api/model-calls/<call_id> returns begin_dialogs_count = 4
            r_mc = await client.get(f"/api/model-calls/{call_id}", headers=headers)
            assert r_mc.status_code == 200
            d_mc = await r_mc.get_json()
            assert d_mc["begin_dialogs_count"] == 4

            # 5. /api/traces/<trace_id> infers context.begin_dialogs_count & model_calls
            r_t1 = await client.get("/api/traces/trace_pr107_infer", headers=headers)
            assert r_t1.status_code == 200
            d_t1 = await r_t1.get_json()
            assert d_t1["payload"]["context"]["begin_dialogs_count"] == 4
            assert len(d_t1["model_calls"]) == 1
            assert d_t1["model_calls"][0]["begin_dialogs_count"] == 4

            # 6. /api/traces/<trace_id> preserves explicit begin_dialogs_count = 2
            r_t2 = await client.get("/api/traces/trace_pr107_explicit", headers=headers)
            assert r_t2.status_code == 200
            d_t2 = await r_t2.get_json()
            assert d_t2["payload"]["context"]["begin_dialogs_count"] == 2
        finally:
            mc_store.close()


def test_webui_frontend_msg_uuid_trace_copy_and_begin_dialogs_collapse_runtime() -> (
    None
):
    js_src = WEBUI_JS.read_text(encoding="utf-8")
    html_src = WEBUI_HTML.read_text(encoding="utf-8")
    css_src = WEBUI_CSS.read_text(encoding="utf-8")

    # 1. Node syntax check & zero innerHTML
    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required for JS runtime test"
    chk = subprocess.run(
        [node_bin, "--check", str(WEBUI_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, f"node --check failed: {chk.stderr}"
    assert "innerHTML" not in js_src

    # 2. HTML & CSS hooks present
    assert 'id="btn-chat-copy-trace-id"' in html_src
    assert js_src.count('els.btnChatCopyTraceId.addEventListener("click"') == 1
    assert ".chat-msg-uuid-btn" in css_src
    assert ".mc-begin-dialogs-group" in css_src
    assert ".mc-begin-dialog-badge" in css_src

    # 3. Node ESM runtime test exercising actual webui.js functions
    def _extract_fn(src: str, start_sig: str, end_sig: str) -> str:
        s_idx = src.index(start_sig)
        e_idx = src.index(end_sig, s_idx)
        return src[s_idx:e_idx]

    copy_fn = _extract_fn(
        js_src,
        "async function copyTextToClipboard(",
        "\nfunction formatChatTime(",
    )
    mc_inspector_fn = _extract_fn(
        js_src,
        "function renderModelCallInspector(",
        "\nfunction renderModelCallWaterfall(",
    )
    # Extract the chat-msg-uuid-btn block from renderChatStream to execute directly
    uuid_btn_start = js_src.index("const msgUuid = String(msg.msg_uuid")
    uuid_btn_end = js_src.index("if (isRecalled) {", uuid_btn_start)
    uuid_btn_block = js_src[uuid_btn_start:uuid_btn_end]

    # Extract trace llm_input_messages block from renderChatTraceDrawer
    trace_llm_marker = (
        "if (Array.isArray(llmMsgs) && llmMsgs.length > 0) {\n"
        '          const sub = document.createElement("div");'
    )
    trace_llm_start = js_src.index(trace_llm_marker)
    trace_llm_end = js_src.index("body.append(sub, list);", trace_llm_start) + len(
        "body.append(sub, list);"
    )
    trace_llm_block = js_src[trace_llm_start:trace_llm_end] + "\n}"

    # Extract trace ID copy button wiring
    trace_copy_marker = (
        "if (els.btnChatCopyTraceId) {\n    els.btnChatCopyTraceId.addEventListener"
    )
    trace_copy_start = js_src.index(trace_copy_marker)
    trace_copy_end = js_src.index("if (els.btnChatCopyLlmMsgs) {", trace_copy_start)
    trace_copy_block = js_src[trace_copy_start:trace_copy_end]

    esm_script = f"""
import assert from "node:assert/strict";

class FakeClassList {{
  constructor(node) {{ this.node = node; this.set = new Set(); }}
  add(...cs) {{ for (const c of cs) if (c) this.set.add(c); this._sync(); }}
  remove(...cs) {{ for (const c of cs) this.set.delete(c); this._sync(); }}
  contains(c) {{ return this.set.has(c); }}
  toggle(c, force) {{
    const on = force === undefined ? !this.set.has(c) : Boolean(force);
    if (on) this.set.add(c); else this.set.delete(c);
    this._sync();
  }}
  _sync() {{ this.node._className = [...this.set].join(" "); }}
}}

class FakeEl {{
  constructor(tag) {{
    this.tagName = tag.toUpperCase();
    this._className = "";
    this.classList = new FakeClassList(this);
    this.children = [];
    this.dataset = {{}};
    this.attrs = {{}};
    this.listeners = {{}};
    this.style = {{}};
    this.open = false;
    this._text = "";
    this.title = "";
    this.type = "";
  }}
  get className() {{ return this._className; }}
  set className(v) {{
    this.classList.set = new Set(String(v || "").split(/\\s+/).filter(Boolean));
    this.classList._sync();
  }}
  get textContent() {{
    if (!this.children.length) return this._text;
    return this.children.map((c) => c.textContent).join("");
  }}
  set textContent(v) {{ this._text = String(v ?? ""); this.children = []; }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  appendChild(c) {{ this.children.push(c); return c; }}
  append(...items) {{ for (const it of items) this.children.push(it); }}
  addEventListener(ev, fn) {{ (this.listeners[ev] ||= []).push(fn); }}
  click(ev) {{
    const e = ev || {{
      stopped: false,
      defaultPrevented: false,
      stopPropagation() {{ this.stopped = true; }},
      preventDefault() {{ this.defaultPrevented = true; }},
    }};
    for (const fn of this.listeners.click || []) fn(e);
    return e;
  }}
}}

const copiedTexts = [];
const toasts = [];
globalThis.document = {{
  createElement: (tag) => new FakeEl(tag),
  body: new FakeEl("body"),
}};
Object.defineProperty(globalThis, "navigator", {{
  value: {{
    clipboard: {{
      async writeText(str) {{ copiedTexts.push(str); }},
    }},
  }},
  configurable: true,
}});

function showToast(msg, type) {{ toasts.push({{ msg, type }}); }}
function mkMcEl(tag, cls, text) {{
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = String(text);
  return el;
}}
function formatMessageContentText(c) {{
  return typeof c === "string" ? c : JSON.stringify(c ?? "");
}}
function formatModelCallStatus() {{ return {{ isError: false, label: "OK" }}; }}
function makeCopyFeedbackBtn(label) {{ return mkMcEl("button", "btn", label); }}
function makeChatBadge(text, cls) {{
  return mkMcEl("span", "chat-badge " + (cls || ""), text);
}}
function formatLatencyShort() {{ return "10ms"; }}
function formatTimeShort() {{ return "12:00"; }}
function tryPrettyJsonString() {{ return null; }}
function extractModelCallOutputParts() {{
  return {{ reasoning: "", text: "", toolCalls: [] }};
}}
function createTraceJsonViewer(title) {{
  return mkMcEl("div", "trace-json-viewer", title);
}}
function createTraceKvGrid() {{ return mkMcEl("div", "trace-kv-grid"); }}

{copy_fn}
{mc_inspector_fn}

// --- Test A: Chat message UUID copy button + stopPropagation ---
const meta = document.createElement("div");
const msg = {{ msg_uuid: "msg_8f3a2c91b4e0" }};
{uuid_btn_block}
assert.equal(meta.children.length, 1);
const uuidBtn = meta.children[0];
assert.equal(uuidBtn.dataset.msgUuid, "msg_8f3a2c91b4e0");
assert.ok(uuidBtn.classList.contains("chat-msg-uuid-btn"));
assert.ok(uuidBtn.title.includes("msg_8f3a2c91b4e0"));
const clickEv = uuidBtn.click();
assert.equal(
  clickEv.stopped,
  true,
  "UUID button must stopPropagation to prevent opening Trace"
);
await new Promise((r) => setTimeout(r, 10));
assert.equal(copiedTexts.at(-1), "msg_8f3a2c91b4e0");
assert.ok(uuidBtn.classList.contains("is-copied"));
assert.equal(uuidBtn.textContent, "已复制");
if (uuidBtn._copyTimer) clearTimeout(uuidBtn._copyTimer);

// --- Test B: Trace drawer Copy Trace ID button ---
const els = {{ btnChatCopyTraceId: document.createElement("button") }};
const state = {{ chatSelectedTraceId: "trace_abc123" }};
els.btnChatCopyTraceId.dataset.traceId = "trace_abc123";
{trace_copy_block}
els.btnChatCopyTraceId.click();
await new Promise((r) => setTimeout(r, 10));
assert.equal(copiedTexts.at(-1), "trace_abc123");
assert.ok(els.btnChatCopyTraceId.classList.contains("is-copied"));
if (els.btnChatCopyTraceId._copyTimer) clearTimeout(els.btnChatCopyTraceId._copyTimer);

// --- Test C: Model Call inspector collapses begin_dialogs[1..4] ---
const inspector = renderModelCallInspector({{
  begin_dialogs_count: 4,
  request: {{
    messages: [
      {{ role: "system", content: "sys prompt" }},
      {{ role: "user", content: "demo u1" }},
      {{ role: "assistant", content: "demo a1" }},
      {{ role: "user", content: "demo u2" }},
      {{ role: "assistant", content: "demo a2" }},
      {{ role: "user", content: "real user message" }},
    ],
  }},
  response: {{ choices: [] }},
}});
const inPane = inspector.children[0];
const msgList = inPane.children.find((c) => c.className === "mc-msg-list");
assert.ok(msgList, "mc-msg-list should exist");
// Children: [systemCard, beginDialogsGroup, realUserCard]
assert.equal(msgList.children.length, 3);
assert.ok(msgList.children[0].classList.contains("mc-msg-card"));
const bdGroup = msgList.children[1];
assert.equal(bdGroup.tagName, "DETAILS");
assert.ok(bdGroup.classList.contains("mc-begin-dialogs-group"));
assert.equal(bdGroup.open, false, "begin_dialogs group must be collapsed by default");
assert.ok(
  bdGroup.children[0].textContent.includes(
    "人设开场示范 (begin_dialogs · 2 组 / 4 条)"
  ),
  "summary text mismatch: " + bdGroup.children[0].textContent
);
const bdBody = bdGroup.children[1];
assert.equal(bdBody.children.length, 4);
assert.ok(bdBody.children[0].textContent.includes("人设示范"));
assert.ok(msgList.children[2].textContent.includes("real user message"));

// --- Test D: Model Call inspector with begin_dialogs_count = 0 does not collapse ---
const inspectorPlain = renderModelCallInspector({{
  begin_dialogs_count: 0,
  request: {{
    messages: [
      {{ role: "system", content: "sys" }},
      {{ role: "user", content: "hello" }},
    ],
  }},
  response: {{ choices: [] }},
}});
const plainList = inspectorPlain.children[0].children.find(
  (c) => c.className === "mc-msg-list"
);
assert.equal(plainList.children.length, 2);
assert.ok(
  plainList.children.every((c) => !c.classList.contains("mc-begin-dialogs-group"))
);

// --- Test E: Trace drawer pipeline llm_input_messages collapses begin_dialogs ---
const body = document.createElement("div");
const ctx = {{ begin_dialogs_count: 2 }};
const llmMsgs = [
  {{ role: "system", content: "sys" }},
  {{ role: "user", content: "demo u" }},
  {{ role: "assistant", content: "demo a" }},
  {{ role: "user", content: "real msg" }},
];
{trace_llm_block}
const traceList = body.children[1];
assert.equal(traceList.children.length, 3);
const traceBdGroup = traceList.children[1];
assert.equal(traceBdGroup.tagName, "DETAILS");
assert.equal(traceBdGroup.open, false);
assert.ok(
  traceBdGroup.children[0].textContent.includes(
    "人设开场示范 (begin_dialogs · 1 组 / 2 条)"
  )
);
assert.equal(traceBdGroup.children[1].children.length, 2);
assert.ok(traceList.children[2].textContent.includes("real msg"));
"""

    run_proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", esm_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, (
        f"Node ESM runtime test failed:\nSTDOUT:\n{run_proc.stdout}\n"
        f"STDERR:\n{run_proc.stderr}"
    )
