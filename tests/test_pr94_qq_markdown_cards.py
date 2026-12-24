"""Unit tests for PR #94: QQ official-bot markdown cards & WebUI pure-DOM rendering."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from spectra.config import AppConfig
from spectra.db import Database
from spectra.eval_replay import _derive_event_flags
from spectra.messages import MessageStore
from spectra.napcat import (
    NapCatAdapter,
    _dedup_markdown_fallback_segments,
    _format_json_card,
    _format_qq_markdown,
    _summarize_segments,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WEBUI_JS = REPO_ROOT / "spectra" / "static" / "webui.js"
WEBUI_CSS = REPO_ROOT / "spectra" / "static" / "webui.css"


class _SpyCaptioner:
    """Captioner stub that records any unexpected Vision calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def caption(self, source: str) -> str | None:
        self.calls.append(source)
        return "unexpected-caption"

    async def analyze_inbound_image(self, source: str) -> Any:
        self.calls.append(source)
        return None


@pytest.fixture
async def store() -> MessageStore:
    db = Database(":memory:")
    await db.connect()
    msg_store = MessageStore(db)
    await msg_store.init()
    try:
        yield msg_store
    finally:
        await db.close()


def _make_adapter(
    store: MessageStore,
    *,
    captioner: Any = None,
) -> NapCatAdapter:
    async def fake_sleep(_sec: float) -> None:
        return None

    return NapCatAdapter(
        config=AppConfig(),
        message_store=store,
        captioner=captioner,
        sleep_fn=fake_sleep,
    )


def _group_event(
    segments: list[dict[str, Any]],
    *,
    self_id: str = "10001",
    group_id: str = "90001",
    user_id: str = "20002",
    message_id: str = "50001",
) -> dict[str, Any]:
    return {
        "post_type": "message",
        "message_type": "group",
        "self_id": int(self_id),
        "group_id": int(group_id),
        "user_id": int(user_id),
        "message_id": int(message_id),
        "time": 1730000000,
        "sender": {"card": "官方小助手", "nickname": "官方小助手"},
        "message": segments,
    }


def test_format_qq_markdown_meta_anchor_mentions_and_single_image() -> None:
    raw = (
        "[](%7B%22version%22%3A2%7D)"
        "### 每日播报\n"
        "[@小助手](mqqapi://markdown/mention?at_type=1&at_tinyid=10001) "
        "[@甲同学](mqqapi://markdown/mention?at_type=1&at_tinyid=30003) "
        "[@全体成员](mqqapi://markdown/mention?at_type=all&at_tinyid=all) "
        "[@匿名用户](mqqapi://markdown/mention?at_type=1&at_tinyid=0)\n"
        "![图片 #128px #128px](https://qqbot.ugcimg.cn/sample/card1.png)\n"
        "[查看详情](mqqapi://aio/jump?foo=1) [](mqqapi://aio/empty?bar=2)"
    )
    cleaned, mentions, plain = _format_qq_markdown(raw, self_id="10001")

    assert "%7B" not in cleaned
    assert "mqqapi://" not in cleaned
    assert "qqbot.ugcimg.cn" not in cleaned
    assert not cleaned.startswith("###")
    assert "＠小助手" in cleaned
    assert "@Bot" not in cleaned
    assert "＠甲同学(30003)" in cleaned
    assert "@甲同学(30003)" not in cleaned
    assert "＠全体成员" in cleaned
    assert "＠匿名用户" in cleaned
    assert "[卡片图片]" in cleaned
    assert "查看详情" in cleaned
    assert mentions == {"10001", "30003", "all", "0"}
    assert "每日播报" in plain
    assert "[卡片图片]" not in plain


async def test_ten_consecutive_images_fold_and_never_call_vision(
    store: MessageStore,
) -> None:
    captioner = _SpyCaptioner()
    adapter = _make_adapter(store, captioner=captioner)

    imgs = "\n".join(
        f"![图片 #96px #96px](https://qqbot.ugcimg.cn/long-token-{i}/"
        + ("a" * 120)
        + ".png)"
        for i in range(10)
    )
    raw_md = (
        "[](%7B%22version%22%3A2%7D)"
        "### 今日推荐\n"
        f"{imgs}\n"
        "[签到](mqqapi://aio/inlinecmd?command=%E7%AD%BE%E5%88%B0&enter=true) "
        "[运势之书](mqqapi://aio/inlinecmd?command=%E8%BF%90%E5%8A%BF)"
    )
    inbound = await adapter.handle_event(
        _group_event([{"type": "markdown", "data": {"content": raw_md}}])
    )
    assert inbound is not None
    assert captioner.calls == []
    assert inbound.content.startswith("[卡片消息]\n")
    assert "[卡片图片×10]" in inbound.content
    assert "[签到]" in inbound.content
    assert "[运势之书]" in inbound.content
    assert "qqbot.ugcimg.cn" not in inbound.content
    assert "mqqapi://" not in inbound.content
    assert len(inbound.content) < 120


async def test_welcome_card_dedups_fallback_at_and_text_and_never_mentions_bot(
    store: MessageStore,
) -> None:
    adapter = _make_adapter(store)
    raw_md = (
        "[](%7B%22version%22%3A2%7D)"
        "[@小助手](mqqapi://markdown/mention?at_type=1&at_tinyid=10001) "
        "欢迎来到测试群，请先阅读群公告！\n"
        "![欢迎图](https://qqbot.ugcimg.cn/welcome/banner.png)\n"
        "[签到](mqqapi://aio/inlinecmd?command=checkin)"
    )
    segments = [
        {"type": "markdown", "data": {"content": raw_md}},
        {"type": "at", "data": {"qq": "10001"}},
        {"type": "text", "data": {"text": " 欢迎来到测试群，请先阅读群公告！"}},
    ]
    inbound = await adapter.handle_event(_group_event(segments, self_id="10001"))

    assert inbound is not None
    assert inbound.is_mentioned_bot is False
    assert inbound.starts_with_at_other is False
    assert inbound.content.startswith("[卡片消息]\n")
    assert "＠Spectra" in inbound.content
    assert "@Spectra" not in inbound.content
    assert "@Bot" not in inbound.content
    assert inbound.content.count("欢迎来到测试群，请先阅读群公告！") == 1

    # Verify eval_replay._derive_event_flags treats full-width ＠Bot as non-mention.
    is_m, starts_other, pure_stk = _derive_event_flags(
        content=inbound.content,
        reply_to_message_id=inbound.reply_to_message_id,
        media_json="[]",
        bot_user_ids=frozenset({"10001"}),
        assistant_platform_ids=frozenset(),
    )
    assert is_m is False
    assert starts_other is False
    assert pure_stk is False


def test_headless_markdown_with_multiple_inlinecmds_and_truncation() -> None:
    raw = (
        "今日运势：大吉\n"
        "[签到](mqqapi://aio/inlinecmd?command=1) "
        "[抽签](mqqapi://aio/inlinecmd?command=2) "
        "[运势之书](mqqapi://aio/inlinecmd?command=3)"
    )
    cleaned, mentions, plain = _format_qq_markdown(raw, self_id="10001")
    assert cleaned == "今日运势：大吉\n[签到] [抽签] [运势之书]"
    assert mentions == set()
    assert plain == "今日运势：大吉"

    long_md = "测" * 1200
    long_cleaned, _, _ = _format_qq_markdown(long_md)
    assert len(long_cleaned) == 803
    assert long_cleaned.endswith("...")


async def test_independent_segments_preserved_and_real_at_bot_still_mentions(
    store: MessageStore,
) -> None:
    adapter = _make_adapter(store)
    raw_md = (
        "[](%7B%22version%22%3A2%7D)"
        "今日运势：上上签\n"
        "[签到](mqqapi://aio/inlinecmd?command=1)"
    )
    segments = [
        {"type": "reply", "data": {"id": "49999"}},
        {"type": "markdown", "data": {"content": raw_md}},
        {"type": "at", "data": {"qq": "10001"}},
        {"type": "text", "data": {"text": " 帮我看看这个签文"}},
    ]
    inbound = await adapter.handle_event(
        _group_event(segments, self_id="10001"),
        resolve_reply=False,
    )
    assert inbound is not None
    assert inbound.reply_to_message_id == "49999"
    assert inbound.is_mentioned_bot is True
    assert "[回复]" in inbound.content
    assert "[卡片消息]\n今日运势：上上签\n[签到]" in inbound.content
    assert "@Spectra" in inbound.content
    assert "@Bot" not in inbound.content
    assert "帮我看看这个签文" in inbound.content

    # Placeholder at("0") with exact matching fallback text IS deduped,
    # whereas mismatched target at("88888") is preserved.
    md_with_mention = (
        "[@甲同学](mqqapi://markdown/mention?at_type=1&at_tinyid=30003) 欢迎加入！"
    )
    deduped_zero = _dedup_markdown_fallback_segments(
        [
            {"type": "markdown", "data": {"content": md_with_mention}},
            {"type": "at", "data": {"qq": "0"}},
            {"type": "text", "data": {"text": " 欢迎加入！"}},
        ],
        self_id="10001",
    )
    assert len(deduped_zero) == 1
    assert deduped_zero[0]["type"] == "markdown"

    kept_other = _dedup_markdown_fallback_segments(
        [
            {"type": "markdown", "data": {"content": md_with_mention}},
            {"type": "at", "data": {"qq": "88888"}},
            {"type": "text", "data": {"text": " 欢迎加入！"}},
        ],
        self_id="10001",
    )
    assert len(kept_other) == 3


async def test_summarize_segments_and_cache_and_json_card_prompt_fallback(
    store: MessageStore,
) -> None:
    captioner = _SpyCaptioner()
    adapter = _make_adapter(store, captioner=captioner)
    raw_md = (
        "[](%7B%22version%22%3A2%7D)"
        "[@小助手](mqqapi://markdown/mention?at_type=1&at_tinyid=10001) 欢迎入群！\n"
        "![图1](https://qqbot.ugcimg.cn/1.png)\n"
        "![图2](https://qqbot.ugcimg.cn/2.png)\n"
        "[签到](mqqapi://aio/inlinecmd?command=1)"
    )
    segs = [
        {"type": "markdown", "data": {"content": raw_md}},
        {"type": "at", "data": {"qq": "10001"}},
        {"type": "text", "data": {"text": " 欢迎入群！"}},
    ]

    s1 = _summarize_segments(segs, max_len=200, self_id="10001")
    s2 = await adapter._summarize_segments_with_cache(
        segs, max_len=200, self_id="10001"
    )
    assert s1.startswith("[卡片消息: ")
    assert "＠小助手 欢迎入群！" in s1
    assert s2.startswith("[卡片消息: ")
    assert "＠Spectra 欢迎入群！" in s2
    for summary in (s1, s2):
        assert "@Bot" not in summary
        assert "[卡片图片×2]" in summary
        assert "[签到]" in summary
        assert summary.count("欢迎入群！") == 1
        assert "mqqapi://" not in summary
        assert "qqbot.ugcimg.cn" not in summary
    assert captioner.calls == []

    # _format_json_card top-level prompt fallback
    assert (
        _format_json_card({"data": json.dumps({"prompt": "[QQ红包]恭喜发财"})})
        == "[分享卡片: [QQ红包]恭喜发财]"
    )
    # Existing detail_1 still takes precedence over prompt
    assert (
        _format_json_card(
            {
                "data": json.dumps(
                    {
                        "prompt": "fallback prompt",
                        "meta": {"detail_1": {"title": "主标题", "desc": "简介内容"}},
                    }
                )
            }
        )
        == "[分享卡片: 标题: 主标题; 简介: 简介内容]"
    )
    # Empty/missing prompt stays [分享卡片]
    assert _format_json_card({"data": json.dumps({"meta": {}})}) == "[分享卡片]"


def test_webui_static_validation_pure_dom_and_card_renderer() -> None:
    js_src = WEBUI_JS.read_text(encoding="utf-8")
    css_src = WEBUI_CSS.read_text(encoding="utf-8")

    # 1. Node syntax check
    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required for JS syntax check"
    proc = subprocess.run(
        [node_bin, "--check", str(WEBUI_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node --check failed: {proc.stderr}"

    # 2. Zero innerHTML anywhere in webui.js
    assert "innerHTML" not in js_src

    # 3. Card rendering & legacy fallback & reply-quote preservation present
    assert "function extractLeadingReplyQuote" in js_src
    assert "function isLegacyRawQqMarkdown" in js_src
    assert "function formatLegacyQqMarkdown" in js_src
    assert "function renderBotCard" in js_src
    assert "chat-quote-strip" in js_src
    assert "chat-bot-card" in js_src
    assert "chat-card-cmd" in js_src

    # 4. CSS classes defined
    assert ".chat-bot-card" in css_src
    assert ".chat-bot-card-badge" in css_src
    assert ".chat-card-cmd" in css_src

    # 5. Runtime verification of pure-DOM card rendering & legacy raw fallback
    start_marker = "function extractLeadingReplyQuote(text) {"
    end_marker = "\nfunction getMediaKindLabel(item) {"
    snippet = js_src[js_src.index(start_marker) : js_src.index(end_marker)]
    harness = (
        snippet
        + """
class FakeNode {
  constructor(tag, text = "") {
    this.tag = tag;
    this.className = "";
    this.attrs = {};
    this.children = [];
    this._text = text;
    this.classList = {
      add: (c) => {
        this.className = (this.className ? this.className + " " : "") + c;
      }
    };
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() {
    if (!this.children.length) return this._text;
    return this.children.map((c) => c.textContent).join("");
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  appendChild(c) { this.children.push(c); return c; }
}
globalThis.document = {
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (txt) => new FakeNode("#text", txt),
};

const b1 = new FakeNode("div");
renderBubbleContent(
  b1,
  "[回复 甲同学: [卡片消息: 昨日播报]] [卡片消息]\\n" +
    "＠Bot 欢迎！\\n[卡片图片×10] [签到] [运势之书]"
);
if (b1.children.length !== 2) throw new Error("expected quote + card");
if (b1.children[0].className !== "chat-quote-strip") {
  throw new Error("missing quote strip");
}
if (b1.children[1].className !== "chat-bot-card") {
  throw new Error("missing bot card");
}
const cardText1 = b1.children[1].textContent;
if (
  !cardText1.includes("卡片消息") ||
  !cardText1.includes("[卡片图片×10]") ||
  !cardText1.includes("签到")
) {
  throw new Error("unexpected card1 text: " + cardText1);
}

const b2 = new FakeNode("div");
const legacyRaw =
  "[](%7B%22version%22%3A2%7D)" +
  "[@小助手](mqqapi://markdown/mention?at_type=1&at_tinyid=10001) 欢迎入群！\\n" +
  "![图1](https://qqbot.ugcimg.cn/a.png)\\n![图2](https://qqbot.ugcimg.cn/b.png)\\n" +
  "[签到](mqqapi://aio/inlinecmd?command=1) @Bot 欢迎入群！";
renderBubbleContent(b2, legacyRaw);
if (b2.children.length !== 1 || b2.children[0].className !== "chat-bot-card") {
  throw new Error("legacy raw should render as chat-bot-card");
}
const cardText2 = b2.children[0].textContent;
if (
  cardText2.includes("mqqapi://") ||
  cardText2.includes("qqbot.ugcimg.cn") ||
  cardText2.includes("%7B")
) {
  throw new Error("legacy raw leaked markup: " + cardText2);
}
const welcomeCount = cardText2.split("欢迎入群！").length - 1;
if (!cardText2.includes("[卡片图片×2]") || welcomeCount !== 1) {
  throw new Error("legacy raw did not fold images/tail: " + cardText2);
}
"""
    )
    run_proc = subprocess.run(
        [node_bin, "-e", harness],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, f"node runtime test failed: {run_proc.stderr}"
