"""Tests for PR #60: WebUI model calls waterfall, inspector modal & ledger page."""

from __future__ import annotations

import re
import time
from pathlib import Path

from spectra.config import AppConfig, WebUIConfig, save_config
from spectra.db import Database
from spectra.messages import MessageStore
from spectra.model_calls import ModelCallStore
from spectra.model_transport import ModelCallEvent, TokenUsage
from spectra.sessions import SessionStore
from spectra.trace import TracePayloadStore
from spectra.webui import create_webui_app

_REPO_ROOT = Path(__file__).resolve().parent.parent
_HTML_PATH = _REPO_ROOT / "spectra" / "static" / "webui.html"
_JS_PATH = _REPO_ROOT / "spectra" / "static" / "webui.js"
_CSS_PATH = _REPO_ROOT / "spectra" / "static" / "webui.css"


def test_webui_strict_csp_and_dom_hygiene() -> None:
    """Ensure zero innerHTML, res.json(, inline <script>, and on*= handlers."""
    html_text = _HTML_PATH.read_text(encoding="utf-8")
    js_text = _JS_PATH.read_text(encoding="utf-8")

    assert "innerHTML" not in html_text
    assert "innerHTML" not in js_text
    assert "res.json(" not in js_text

    # Every <script ...> tag in webui.html must be external with empty body.
    scripts = re.findall(
        r"<script\b([^>]*)>(.*?)</script>", html_text, flags=re.S | re.I
    )
    assert scripts, "Expected external module script tag in webui.html"
    for attrs, body in scripts:
        assert 'src="/static/webui.js"' in attrs
        assert body.strip() == ""

    # No inline on*= event handler attributes in HTML.
    inline_handlers = re.findall(r"\bon[a-z]+\s*=", html_text, flags=re.I)
    assert inline_handlers == []


def test_webui_html_pr60_structure() -> None:
    html_text = _HTML_PATH.read_text(encoding="utf-8")
    for needle in (
        'id="mode-model-calls"',
        'data-page="model-calls"',
        'id="page-model-calls"',
        'id="mc-scope-tabs"',
        'data-mc-scope="all"',
        'data-mc-scope="bg"',
        'data-mc-scope="errors"',
        'id="mc-scene-filter"',
        'id="mc-session-filter"',
        'id="mc-table-wrap"',
        'id="btn-mc-load-more"',
        'id="chat-subview-tabs"',
        'data-chat-subview="stream"',
        'data-chat-subview="bg"',
        'id="chat-bg-calls-pane"',
        'id="chat-bg-calls-list"',
        'id="chat-call-filter-chips"',
        'data-chat-call-filter="all"',
        'data-chat-call-filter="has_calls"',
        'data-chat-call-filter="errors"',
        'id="btn-chat-trace-expand"',
        'id="chat-drawer-tabs"',
        'id="chat-drawer-tab-calls"',
        'id="chat-drawer-tab-pipeline"',
        'id="mc-modal"',
        'id="mc-modal-list"',
        'id="mc-modal-detail"',
        'id="mc-modal-close"',
    ):
        assert needle in html_text, f"Missing HTML marker: {needle}"


def test_webui_js_and_css_pr60_contracts() -> None:
    js_text = _JS_PATH.read_text(encoding="utf-8")
    css_text = _CSS_PATH.read_text(encoding="utf-8")

    # Core PR #60 JS functions & integrations
    for needle in (
        "function renderModelCallInspector(",
        "function renderModelCallWaterfall(",
        "function openTraceExpandModal(",
        "async function openModelCallDetailModal(",
        "function closeMcModal(",
        "function switchChatSubview(",
        "async function loadChatBgCalls(",
        "function stepChatTraceByKey(",
        "async function loadModelCallsPage(",
        "function renderModelCallsPage(",
        "function syncMsgCallBadgesFromMap(",
        "call_badges_by_trace_id",
        "chatCallFilter",
        "ArrowUp",
        "ArrowDown",
        "background_only",
        "errors_only",
        "before_id",
        "continuity_debug",
        "<system-reminder>",
        "text.length > 400",
        "复制 Request JSON",
        "复制 Response JSON",
        "切换到业务流水线",
        "/api/traces/${encodeURIComponent(traceId)}",
        "/api/model-calls/${encodeURIComponent(callId)}",
    ):
        assert needle in js_text, f"Missing JS marker: {needle}"

    # Verify chatCallFilter is integrated inside getFilteredChatMessages()
    m = re.search(
        r"function getFilteredChatMessages\(\)\s*\{(.*?)\n\}",
        js_text,
        flags=re.S,
    )
    assert m is not None
    filter_body = m.group(1)
    assert 'state.chatCallFilter === "has_calls"' in filter_body
    assert 'state.chatCallFilter === "errors"' in filter_body
    assert "msg.call_badges" in filter_body

    # Verify incremental poll syncs call_badges_by_trace_id without bumping unread count
    poll_m = re.search(
        r"async function pollChatIncremental\(\)\s*\{(.*?)\n\}",
        js_text,
        flags=re.S,
    )
    assert poll_m is not None
    poll_body = poll_m.group(1)
    assert "call_badges_by_trace_id" in poll_body
    assert "syncMsgCallBadgesFromMap" in poll_body
    assert "badgesChanged" in poll_body

    # Core PR #60 CSS selectors
    for selector in (
        ".chat-call-badges",
        ".chat-call-badge",
        ".mc-waterfall-list",
        ".mc-wf-bar",
        ".mc-inspector-wide-grid",
        ".mc-error-banner",
        ".mc-modal-card",
        ".mc-table",
        ".chat-bg-calls-pane",
    ):
        assert selector in css_text, f"Missing CSS selector: {selector}"


async def test_webui_pr60_api_and_static_csp_contract(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.db.path = tmp_path / "pr60.db"
    cfg.trace.path = tmp_path / "traces.jsonl"
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)

    db = Database(cfg.db.path)
    await db.connect()
    mc_store = ModelCallStore(cfg.db.path)
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        sess_store = SessionStore(db, msg_store, cfg.session)
        await sess_store.init()
        tp_store = TracePayloadStore(db)
        await tp_store.init()

        now = time.time()
        call_trace_id = mc_store.record(
            ModelCallEvent(
                trace_id="tr-pr60-1",
                session_key="group:9001",
                scene="director",
                role_label="director",
                protocol="openai_chat",
                provider_host="api.example.com",
                endpoint_path="/v1/chat/completions",
                model="gpt-5-mini",
                status="ok",
                http_status=200,
                started_at=now - 2.0,
                latency_ms=420.5,
                usage=TokenUsage(input_tokens=500, cached_tokens=200, output_tokens=80),
                request_payload={"messages": [{"role": "user", "content": "hi"}]},
                response_payload={
                    "choices": [{"message": {"content": '{"action":"reply"}'}}]
                },
                reasoning_content="",
                output_text='{"action":"reply"}',
                error_code="",
                error_body="",
            )
        )
        call_bg_err_id = mc_store.record(
            ModelCallEvent(
                trace_id=None,
                session_key="group:9001",
                scene="profile_synthesis",
                role_label="profile_synthesis",
                protocol="openai_chat",
                provider_host="api.example.com",
                endpoint_path="/v1/chat/completions",
                model="gpt-5",
                status="http_error",
                http_status=400,
                started_at=now - 1.0,
                latency_ms=310.0,
                usage=TokenUsage(),
                request_payload={
                    "messages": [{"role": "system", "content": "x" * 500}]
                },
                response_payload=None,
                reasoning_content="",
                output_text="",
                error_code="HTTP 400",
                error_body='{"error":"bad_request"}',
            )
        )
        assert call_trace_id is not None and call_bg_err_id is not None

        app = create_webui_app(
            WebUIConfig(auth_token=""),
            config_path=cfg_path,
            message_store=msg_store,
            session_store=sess_store,
            trace_payload_store=tp_store,
            model_call_store=mc_store,
        )
        client = app.test_client()

        # Root page served with strict CSP and PR #60 markup
        idx = await client.get("/")
        assert idx.status_code == 200
        assert "script-src 'self'" in idx.headers.get("Content-Security-Policy", "")
        assert 'id="page-model-calls"' in await idx.get_data(as_text=True)

        # Trace endpoint returns model_calls for Waterfall
        tr_resp = await client.get("/api/traces/tr-pr60-1")
        assert tr_resp.status_code == 200
        tr_data = await tr_resp.get_json()
        assert len(tr_data["model_calls"]) == 1
        assert tr_data["model_calls"][0]["id"] == call_trace_id

        # Background + error filters & detail endpoint for Modal / Global page
        bg_resp = await client.get(
            "/api/model-calls?session_key=group:9001&background_only=1&errors_only=1"
        )
        assert bg_resp.status_code == 200
        bg_data = await bg_resp.get_json()
        assert [c["id"] for c in bg_data["calls"]] == [call_bg_err_id]

        det_resp = await client.get(f"/api/model-calls/{call_bg_err_id}")
        assert det_resp.status_code == 200
        det = await det_resp.get_json()
        assert det["http_status"] == 400
        assert "bad_request" in det["error_body"]
    finally:
        mc_store.close()
        await db.close()
